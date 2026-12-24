"""Depth camera over box terrain, for the vision interface.

The terrain is a handful of boxes on a plane, so a depth image is a batch of
ray-box intersections in closed form: no renderer and no gradient. The camera
rides on a robot body, and its pose comes from forward kinematics, so the same
code images the simulator's state and a state the world model imagined. The
robot's own limbs can be in the image too, as capsules that follow the same
forward kinematics, and so can a real camera's noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_from_euler_xyz,
)

from supervisualmimic.terrain.body_shape import fit_body_capsules
from supervisualmimic.terrain.depth_noise import DepthNoise, DepthNoiseCfg, image_offset

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_NO_HIT = 1.0e3
"""Distance reported along a ray that meets nothing."""


@dataclass(frozen=True)
class DepthCameraCfg:
  """Pinhole depth camera. The defaults reproduce the view of PHP's student: a
  D435i model on the torso, rendered 60 x 106 at an 89.5 degree horizontal field
  of view, cropped to 58 x 98 and resized to 58 x 87. PHP's student also sees
  the robot's limbs, which ``sees_robot`` adds."""

  body: str = "torso_link"
  pos: tuple[float, float, float] = (0.01, 0.01, 0.44)
  """Camera position in the body frame."""
  pitch: float = math.radians(27.0)
  """Downward tilt of the optical axis from the body's forward axis."""
  height: int = 58
  width: int = 87
  focal: tuple[float, float] = (47.464, 53.465)
  """Focal lengths ``(fx, fy)`` in pixels of the final image."""
  center: tuple[float, float] = (43.5, 28.0)
  """Principal point ``(cx, cy)`` in pixels of the final image."""
  near: float = 0.3
  far: float = 3.0
  """Depths are clipped to ``[near, far]`` and scaled to ``[-0.5, 0.5]``."""
  sees_robot: bool = False
  """Whether the robot's own bodies are in the image, each as a capsule fitted
  to its visual meshes. The body the camera rides on is left out."""
  noise: DepthNoiseCfg = field(default_factory=DepthNoiseCfg)
  five_views: bool = False
  frame_offsets: tuple[int, ...] = (0,)
  """Control steps before the latest delayed observation, newest first."""

  def __post_init__(self):
    if (
      not self.frame_offsets
      or self.frame_offsets[0] != 0
      or tuple(sorted(set(self.frame_offsets))) != self.frame_offsets
    ):
      raise ValueError("Frame offsets must start at zero and increase strictly")

  @classmethod
  def five_view(cls) -> DepthCameraCfg:
    """Four horizontal views (100 x 110 degrees) and an upward 100 x 100 view."""
    return cls(
      five_views=True,
      frame_offsets=(0, 2, 4),
      height=32,
      width=48,
      focal=(24 / math.tan(math.radians(50)), 16 / math.tan(math.radians(55))),
      center=(24.0, 16.0),
      pitch=0.0,
      near=0.1,
      far=6.0,
      sees_robot=True,
      noise=DepthNoiseCfg(enabled=True),
    )

  @property
  def views(self) -> tuple[str, ...]:
    return ("front", "back", "left", "right", "up") if self.five_views else ("front",)

  @property
  def num_pixels(self) -> int:
    return self.width * self.height * len(self.views) * len(self.frame_offsets)

  def projections(self) -> list[tuple[float, float, float, float]]:
    """Yaw left, pitch down (radians), fx and fy for each ordered view."""
    if not self.five_views:
      return [(0.0, self.pitch, *self.focal)]
    return [
      (yaw, self.pitch, *self.focal)
      for yaw in (0.0, math.pi, math.pi / 2, -math.pi / 2)
    ] + [(0.0, -math.pi / 2, self.focal[0], self.focal[0] * self.height / self.width)]


def camera_rays(cfg: DepthCameraCfg) -> tuple[torch.Tensor, torch.Tensor]:
  """Unit rays in torso coordinates and each pixel's optical-axis cosine."""
  cx, cy = cfg.center
  v, u = torch.meshgrid(
    torch.arange(cfg.height) + 0.5, torch.arange(cfg.width) + 0.5, indexing="ij"
  )
  directions, cosines = [], []
  for yaw, pitch, fx, fy in cfg.projections():
    rays = torch.stack(
      [torch.ones_like(u), -(u - cx) / fx, -(v - cy) / fy], dim=-1
    ).reshape(-1, 3)
    cosine = 1.0 / rays.norm(dim=-1)
    c, s = math.cos(pitch), math.sin(pitch)
    a, b = math.cos(yaw), math.sin(yaw)
    mount = torch.tensor([[a * c, -b, a * s], [b * c, a, b * s], [-s, 0.0, c]])
    directions.append((rays * cosine[:, None]) @ mount.T)
    cosines.append(cosine)
  return torch.cat(directions), torch.cat(cosines)


def cast_rays(
  origin: torch.Tensor,
  directions: torch.Tensor,
  boxes: torch.Tensor,
  *,
  ground_plane: bool = True,
) -> torch.Tensor:
  """Distance (B, R) along each ray to the nearest of ``boxes`` (B, K, 10) or to
  the ground plane, ``_NO_HIT`` where it meets neither. The rays of batch entry
  ``b`` leave ``origin[b]`` (B, 3) along unit ``directions[b]`` (B, R, 3)."""
  w, z = boxes[..., 3], boxes[..., 6]
  cos, sin = (w * w - z * z)[:, None], (2.0 * w * z)[:, None]
  # Ray origins and directions in each box's frame: (B, 1, K) and (B, R, K).
  rel = origin[:, None] - boxes[..., 0:3]
  origin_x = (cos[:, 0] * rel[..., 0] + sin[:, 0] * rel[..., 1])[:, None]
  origin_y = (-sin[:, 0] * rel[..., 0] + cos[:, 0] * rel[..., 1])[:, None]
  origin_z = rel[..., 2][:, None]
  dir_x = cos * directions[..., 0:1] + sin * directions[..., 1:2]
  dir_y = -sin * directions[..., 0:1] + cos * directions[..., 1:2]
  dir_z = directions[..., 2:3]
  half = 0.5 * boxes[..., 7:10]

  def slab(o: torch.Tensor, d: torch.Tensor, h: torch.Tensor):
    """Where the ray enters and leaves the pair of faces across one axis."""
    inv = 1.0 / torch.where(d.abs() < 1e-9, 1e-9, d)
    t1, t2 = (-h - o) * inv, (h - o) * inv
    return torch.minimum(t1, t2), torch.maximum(t1, t2)

  enter_x, leave_x = slab(origin_x, dir_x, half[..., 0][:, None])
  enter_y, leave_y = slab(origin_y, dir_y, half[..., 1][:, None])
  enter_z, leave_z = slab(origin_z, dir_z, half[..., 2][:, None])
  enter = torch.maximum(torch.maximum(enter_x, enter_y), enter_z).clamp(min=0.0)
  leave = torch.minimum(torch.minimum(leave_x, leave_y), leave_z)
  to_box = torch.where(leave >= enter, enter, _NO_HIT).amin(dim=-1)
  if not ground_plane:
    return to_box

  down = directions[..., 2]
  to_ground = torch.where(
    down < -1e-6, (-origin[:, None, 2] / down.clamp(max=-1e-6)).clamp(min=0.0), _NO_HIT
  )
  return torch.minimum(to_box, to_ground)


def cast_rays_at_capsules(
  origin: torch.Tensor,
  directions: torch.Tensor,
  start: torch.Tensor,
  end: torch.Tensor,
  radius: torch.Tensor,
) -> torch.Tensor:
  """Distance (B, R) along each ray to the nearest capsule, ``_NO_HIT`` where it
  meets none. Capsule ``c`` of batch entry ``b`` has its end centres at
  ``start[b, c]`` and ``end[b, c]`` (B, C, 3) and the radius ``radius[c]``; with
  both ends at one point it is a sphere. Rays are as in ``cast_rays``."""
  # Per component, so that every step is elementwise over (B, R, C).
  ax, ay, az = [(end[..., i] - start[..., i])[:, None] for i in range(3)]
  ox, oy, oz = [(origin[:, None, i] - start[..., i])[:, None] for i in range(3)]
  dx, dy, dz = [directions[..., i : i + 1] for i in range(3)]
  radius_sq = (radius * radius)[None, None]
  axis_sq = ax * ax + ay * ay + az * az
  axis_origin = ax * ox + ay * oy + az * oz
  origin_sq = ox * ox + oy * oy + oz * oz
  axis_dir = ax * dx + ay * dy + az * dz
  origin_dir = ox * dx + oy * dy + oz * dz

  # The cylinder between the two ends. A ray along the axis only meets the ends.
  a = axis_sq - axis_dir * axis_dir
  b = axis_sq * origin_dir - axis_origin * axis_dir
  c = axis_sq * origin_sq - axis_origin * axis_origin - radius_sq * axis_sq
  h = b * b - a * c
  t = (-b - h.clamp(min=0.0).sqrt()) / a.clamp(min=1e-12)
  along = axis_origin + t * axis_dir
  on_side = (
    (h >= 0.0) & (a > 1e-6 * axis_sq) & (t > 0.0) & (along > 0.0) & (along < axis_sq)
  )
  nearest = torch.where(on_side, t, _NO_HIT)

  # The spheres that close it, around the start and around the end. A ray that
  # starts inside one meets it at once.
  end_dir = origin_dir - axis_dir
  end_sq = origin_sq - 2.0 * axis_origin + axis_sq
  for b, c in ((origin_dir, origin_sq - radius_sq), (end_dir, end_sq - radius_sq)):
    h = b * b - c
    root = h.clamp(min=0.0).sqrt()
    meets = (h >= 0.0) & (root >= b)
    nearest = torch.minimum(
      nearest, torch.where(meets, (-b - root).clamp(min=0.0), _NO_HIT)
    )
  return nearest.amin(dim=-1)


# Compiled on the GPU, where fusing the elementwise steps of a cast into one
# kernel is about a hundred times faster.
_compiled_cast_rays = torch.compile(cast_rays)
_compiled_cast_rays_at_capsules = torch.compile(cast_rays_at_capsules)


def _cast(
  origin: torch.Tensor,
  directions: torch.Tensor,
  boxes: torch.Tensor,
  ground_plane: bool = True,
) -> torch.Tensor:
  """``cast_rays``, compiled on the GPU."""
  if origin.is_cuda:
    return _compiled_cast_rays(origin, directions, boxes, ground_plane=ground_plane)
  return cast_rays(origin, directions, boxes, ground_plane=ground_plane)


def _cast_at_capsules(
  origin: torch.Tensor,
  directions: torch.Tensor,
  start: torch.Tensor,
  end: torch.Tensor,
  radius: torch.Tensor,
) -> torch.Tensor:
  """``cast_rays_at_capsules``, compiled on the GPU."""
  if origin.is_cuda:
    return _compiled_cast_rays_at_capsules(origin, directions, start, end, radius)
  return cast_rays_at_capsules(origin, directions, start, end, radius)


class DepthCamera(nn.Module):
  """Depth flattened from (batch, view, time, height, width). Each pixel is the distance along the
  optical axis, clipped to the camera's range and scaled to ``[-0.5, 0.5]``.

  With ``cfg.sees_robot`` the robot's other bodies are in the image as capsules;
  without it the image shows the terrain alone. With ``cfg.noise.enabled`` the
  camera sits off its mount by the episode's noise and the image is a real
  camera's.
  """

  table: torch.Tensor
  _mount_pos: torch.Tensor
  _mount_tilt: torch.Tensor
  _rays: torch.Tensor
  _ray_cos: torch.Tensor
  _capsule_start: torch.Tensor
  _capsule_end: torch.Tensor
  _capsule_radius: torch.Tensor

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    terrain_table: torch.Tensor,
    cfg: DepthCameraCfg | None = None,
    *,
    ground_plane: bool = True,
  ) -> None:
    super().__init__()
    self._ground_plane = ground_plane
    self.cfg = cfg = cfg or DepthCameraCfg()
    robot = env.scene["robot"]
    model = env.sim.mj_model
    body_ids = [int(b) for b in robot.indexing.body_ids]
    rows = [
      row
      for row, body in enumerate(body_ids)
      if model.body(body).name.split("/")[-1] == cfg.body
    ]
    if len(rows) != 1:
      raise ValueError(f"the robot has no single body named {cfg.body!r}")
    device = terrain_table.device
    # The camera's body comes first; the bodies it can see follow.
    capsules = None
    if cfg.sees_robot:
      others = [body for row, body in enumerate(body_ids) if row != rows[0]]
      capsules = fit_body_capsules(model, others)
      rows += [body_ids.index(body) for body in capsules.bodies]
    self._fk = ForwardKinematics(
      model,
      robot.indexing.body_ids,
      robot.indexing.joint_q_adr,
      torch.tensor(rows, dtype=torch.long, device=device),
      device=str(device),
    )
    self.num_pixels = cfg.num_pixels
    self._noise = None
    if cfg.noise.enabled:
      shape = (cfg.height, cfg.width)
      self._noise = DepthNoise(cfg.noise, cfg.far, shape).to(device)

    rays, ray_cos = camera_rays(cfg)

    def buffer(name: str, value: torch.Tensor) -> None:
      self.register_buffer(name, value.to(device), persistent=False)

    buffer("_rays", rays)
    buffer("_ray_cos", ray_cos)
    buffer("_mount_pos", torch.tensor(cfg.pos))
    buffer("_mount_tilt", torch.tensor(cfg.noise.mount_tilt))
    if capsules is not None:
      buffer("_capsule_start", torch.tensor(capsules.start, dtype=torch.float32))
      buffer("_capsule_end", torch.tensor(capsules.end, dtype=torch.float32))
      buffer("_capsule_radius", torch.tensor(capsules.radius, dtype=torch.float32))
    # The terrain of every clip and variant; it belongs to the dataset.
    buffer("table", terrain_table)

  @classmethod
  def classroom(
    cls, env: ManagerBasedRlEnv, cfg: DepthCameraCfg | None = None
  ) -> DepthCamera:
    """Use the static classroom in local coordinates, with terrain ID zero."""
    from supervisualmimic.terrain.classroom import depth_boxes

    table = torch.as_tensor(depth_boxes(), device=env.device).unsqueeze(0)
    return cls(env, table, cfg or DepthCameraCfg.five_view(), ground_plane=False)

  def _body_poses(
    self, aux_state: torch.Tensor, joint_pos: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """World positions (B, N, 3) and quaternions (B, N, 4) of the camera's body
    and then of the bodies it can see."""
    zeros3 = torch.zeros_like(aux_state[..., :3])
    body_pos, body_quat, _, _ = self._fk(
      aux_state[..., :3],
      aux_state[..., 3:7],
      joint_pos,
      zeros3,
      zeros3,
      torch.zeros_like(joint_pos),
    )
    return body_pos, body_quat

  def pose(
    self, aux_state: torch.Tensor, joint_pos: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """World position (B, 3) of the camera and rotation matrix (B, 3, 3) of the
    body it rides on, for root pose ``aux_state`` (B, 7) and ``joint_pos``."""
    body_pos, body_quat = self._body_poses(aux_state, joint_pos)
    rotation = matrix_from_quat(body_quat[:, 0])
    return body_pos[:, 0] + rotation @ self._mount_pos, rotation

  def _cast_at_robot(
    self,
    origin: torch.Tensor,
    directions: torch.Tensor,
    body_pos: torch.Tensor,
    body_quat: torch.Tensor,
    aux_state: torch.Tensor,
    joint_pos: torch.Tensor,
  ) -> torch.Tensor:
    """Distance (B, R) along each ray to the robot's own bodies: their capsules,
    posed at ``body_pos`` (B, C, 3) and ``body_quat`` (B, C, 4)."""
    start = body_pos + quat_apply(body_quat, self._capsule_start.expand_as(body_pos))
    end = body_pos + quat_apply(body_quat, self._capsule_end.expand_as(body_pos))
    return _cast_at_capsules(origin, directions, start, end, self._capsule_radius)

  @torch.no_grad()
  def forward(
    self,
    aux_state: torch.Tensor,
    joint_pos: torch.Tensor,
    terrain_ids: torch.Tensor,
    episode_noise: torch.Tensor | None = None,
    dynamic_boxes: torch.Tensor | None = None,
    *,
    noisy_rows: int | None = None,
  ) -> torch.Tensor:
    """The image for the robot at ``aux_state``/``joint_pos`` on the terrains
    ``terrain_ids`` (B,). It carries no gradient. A noisy camera needs
    ``episode_noise`` (B, EPISODE_NOISE_DIM), what stays fixed over an episode."""
    # Noisy rows are a contiguous prefix. A zero pose perturbation gives the
    # nominal camera for the suffix, whose pixels bypass DepthNoise below.
    if noisy_rows is None:
      noisy_rows = len(aux_state)
    elif not 0 <= noisy_rows <= len(aux_state):
      raise ValueError("noisy_rows must be within the camera batch")
    elif 0 < noisy_rows < len(aux_state) and episode_noise is not None:
      episode_noise = torch.nn.functional.pad(
        episode_noise[:noisy_rows], (0, 0, 0, len(aux_state) - noisy_rows)
      )
    if aux_state.ndim == 3:
      # Render one time slice at a time to bound ray/capsule working memory.
      if aux_state.shape[1] != len(self.cfg.frame_offsets):
        raise ValueError("Camera history length does not match frame offsets")
      frames = [
        self._render(
          aux_state[:, t],
          joint_pos[:, t],
          terrain_ids,
          episode_noise,
          None if dynamic_boxes is None else dynamic_boxes[:, t],
          noisy_rows=noisy_rows,
        ).view(len(aux_state), len(self.cfg.views), -1)
        for t in range(aux_state.shape[1])
      ]
      return torch.stack(frames, dim=2).flatten(1)
    return self._render(
      aux_state,
      joint_pos,
      terrain_ids,
      episode_noise,
      dynamic_boxes,
      noisy_rows=noisy_rows,
    )

  def _render(
    self,
    aux_state: torch.Tensor,
    joint_pos: torch.Tensor,
    terrain_ids: torch.Tensor,
    episode_noise: torch.Tensor | None,
    dynamic_boxes: torch.Tensor | None = None,
    *,
    noisy_rows: int,
  ) -> torch.Tensor:
    depth = self.raw_depth(
      aux_state,
      joint_pos,
      terrain_ids,
      episode_noise,
      dynamic_boxes,
      noisy_rows=noisy_rows,
    )
    return self.process_depth(depth, episode_noise, noisy_rows)

  def raw_depth(
    self,
    aux_state,
    joint_pos,
    terrain_ids,
    episode_noise,
    dynamic_boxes,
    *,
    noisy_rows,
    body_poses=None,
  ):
    """Clipped metres with the episode's camera pose, before image noise."""
    fk = self._body_poses if body_poses is None else body_poses
    body_pos, body_quat = fk(aux_state, joint_pos)
    rotation = matrix_from_quat(body_quat[:, 0])
    mount_pos, rays = self._mount_pos, self._rays
    if noisy_rows and self._noise is not None:
      if episode_noise is None:
        raise ValueError("a noisy camera needs the episode's noise")
      # The camera sits a little off its mount, and looks a little off its axis.
      mount_pos = mount_pos + episode_noise[:, 0:3] * self.cfg.noise.mount_shift
      tilt = (episode_noise[:, 3:6] * self._mount_tilt).unbind(-1)
      rays = rays @ matrix_from_quat(quat_from_euler_xyz(*tilt)).transpose(1, 2)
    origin = body_pos[:, 0] + (rotation @ mount_pos.unsqueeze(-1)).squeeze(-1)
    directions = rays @ rotation.transpose(1, 2)
    boxes = self.table[terrain_ids]
    if dynamic_boxes is not None:
      boxes = torch.cat((boxes, dynamic_boxes), dim=1)
    distance = _cast(origin, directions, boxes, self._ground_plane)
    if self.cfg.sees_robot:
      to_robot = self._cast_at_robot(
        origin, directions, body_pos[:, 1:], body_quat[:, 1:], aux_state, joint_pos
      )
      distance = torch.minimum(distance, to_robot)
    return (distance * self._ray_cos).clamp(self.cfg.near, self.cfg.far)

  def process_depth(self, depth, episode_noise, noisy_rows):
    """Draw fresh pixel noise at every read, even for a cached frame."""
    if noisy_rows and self._noise is not None and episode_noise is not None:
      image = depth[:noisy_rows].view(-1, self.cfg.height, self.cfg.width)
      offset = image_offset(episode_noise[:noisy_rows]).repeat_interleave(
        len(self.cfg.views)
      )
      noisy = self._noise(image, offset).reshape(noisy_rows, -1)
      depth = (
        noisy if noisy_rows == len(depth) else torch.cat((noisy, depth[noisy_rows:]))
      )
    return (depth - self.cfg.near) / (self.cfg.far - self.cfg.near) - 0.5
