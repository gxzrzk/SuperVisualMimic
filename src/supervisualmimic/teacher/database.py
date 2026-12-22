"""50 Hz G1 clips and a searchable index of full-length motion windows."""

from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.utils.forward_kinematics import ForwardKinematics
from torch import Tensor

from supervisualmimic import paths
from supervisualmimic.terrain.command import heading_of
from supervisualmimic.terrain.obstacles import parkour_g1_robot_cfg

DT = 0.02
HORIZON = 60
SAMPLES = (15, 30, 45, 60)
# The ankle pair must come first. Radii are conservative approximations in metres.
LANDMARKS = {
  "ankle_roll": 0.12,
  "knee": 0.09,
  "hip_roll": 0.10,
  "elbow": 0.085,
  "wrist_yaw": 0.13,
  "shoulder_roll": 0.09,
}


def rotate(xy: Tensor, angle: Tensor) -> Tensor:
  x, y = xy.unbind(-1)
  c, s = angle.cos(), angle.sin()
  return torch.stack((c * x - s * y, s * x + c * y), -1)


def features(q, dq, velocity, feet, support, trajectory):
  """Squared Euclidean distances implement the weighted matching cost."""
  return torch.cat(
    (
      q * 0.33,
      dq * 0.022,
      velocity * 0.46,
      feet.flatten(1) * 1.25,
      support.float() * 0.36,
      trajectory.flatten(1),
    ),
    dim=-1,
  )


def _load(path, joints, model, bodies, smooth_legs=False):
  with np.load(path, allow_pickle=False) as clip:
    if not np.isclose(clip["fps"].item(), 1 / DT):
      raise ValueError(f"{path}: expected 50 Hz")
    names = clip["joint_names"].astype(str).tolist()
    if sorted(names) != sorted(joints):
      raise ValueError(f"{path}: incompatible G1 joint names")
    order = [names.index(name) for name in joints]
    pose = np.concatenate(
      [clip["root_pos_w"], clip["root_quat_w"], clip["joint_pos"][:, order]], axis=1
    )
    dq = clip["joint_vel"][:, order]
  if len(pose) <= HORIZON or not np.isfinite(pose).all() or not np.isfinite(dq).all():
    raise ValueError(f"{path}: need more than {HORIZON} finite frames")
  norm = np.linalg.norm(pose[:, 3:7], axis=1, keepdims=True)
  if np.any(norm < 1e-6):
    raise ValueError(f"{path}: invalid quaternion")
  pose[:, 3:7] /= norm
  if smooth_legs and not path.stem.startswith("jump__"):
    # Symmetric 7-tap binomial filter. Do this per clip before computing
    # foot support, FK, velocity and the search index, without phase lag.
    legs = [
      i
      for i, n in enumerate(joints)
      if any(k in n for k in ("_hip_", "_knee_", "_ankle_"))
    ]
    q = pose[:, 7:]
    padded = np.pad(q[:, legs], ((3, 3), (0, 0)), mode="edge")
    q[:, legs] = np.lib.stride_tricks.sliding_window_view(padded, 7, axis=0) @ (
      np.array([1, 6, 15, 20, 15, 6, 1]) / 64
    )
    dq[:, legs] = np.gradient(q[:, legs], DT, axis=0)
  data = mujoco.MjData(model)
  points = np.empty((len(pose), len(bodies), 3), dtype=np.float32)
  for i, frame in enumerate(pose):
    data.qpos[:] = frame
    mujoco.mj_kinematics(model, data)
    points[i] = data.xpos[bodies]
  speed = np.linalg.norm(np.gradient(points[:, :2], DT, axis=0), axis=-1)
  support = (points[:, :2, 2] < 0.115) & (speed < 0.42)
  return pose, dq, points, support


class MotionDatabase:
  def __init__(
    self,
    directory: Path | None = None,
    device="cpu",
    *,
    pad_jumps=False,
    smooth_legs=False,
  ):
    directory = (
      Path(directory) if directory else paths.data_dir() / "dodge_new/train/walk"
    )
    files = sorted(directory.rglob("*.npz"))
    if not files:
      raise FileNotFoundError(f"No motion NPZs in {directory}")
    model = parkour_g1_robot_cfg().spec_fn().compile()
    self.joints = [model.joint(i).name for i in range(1, model.njnt)]
    bodies = [
      model.body(f"{side}_{name}_link").id
      for name in LANDMARKS
      for side in ("left", "right")
    ]
    self.ankles = ForwardKinematics(
      model,
      torch.arange(1, model.nbody),
      torch.arange(7, model.nq),
      torch.tensor(bodies[:2]) - 1,
      device=str(device),
    )
    self.files = files
    self.names = [p.stem for p in files]
    clips = [_load(p, self.joints, model, bodies, smooth_legs) for p in files]
    if pad_jumps:
      for j, name in enumerate(self.names):
        if name.startswith("jump__"):
          pose, dq, points, support = clips[j]

          def hold(x):
            return np.concatenate((x, x[-1:].repeat(HORIZON, axis=0)))

          clips[j] = (
            hold(pose),
            np.concatenate((dq, np.zeros_like(dq[:HORIZON]))),
            hold(points),
            hold(support),
          )
    self.pose, self.dq, self.points, self.support = [
      torch.as_tensor(np.concatenate(parts), device=device, dtype=dtype)
      for parts, dtype in zip(
        zip(*clips, strict=True),
        (torch.float32, torch.float32, torch.float32, torch.bool),
        strict=True,
      )
    ]
    self.device = self.pose.device
    self.radii = self.pose.new_tensor(list(LANDMARKS.values())).repeat_interleave(2)
    sizes = torch.tensor([len(c[0]) for c in clips], device=device)
    self.starts = sizes.cumsum(0) - sizes
    frames = torch.arange(len(self.pose), device=device)
    self.clip = torch.searchsorted(self.starts, frames, right=True) - 1
    self.ends = (self.starts + sizes - 1)[self.clip]
    self.yaw = heading_of(self.pose[:, 3:7])
    self.sampling = torch.tensor(SAMPLES, device=device)
    # Derivatives and future targets never span a clip boundary.
    lo = (frames - 2).maximum(self.starts[self.clip])
    hi = (frames + 2).minimum(self.ends)
    self.velocity = rotate(self.pose[hi, :2] - self.pose[lo, :2], -self.yaw) / (
      (hi - lo)[:, None] * DT
    )
    self.feet = rotate(
      self.points[:, :2, :2] - self.pose[:, None, :2], -self.yaw[:, None]
    )
    self.valid = frames[frames + HORIZON <= self.ends]
    i = self.valid
    future = i[:, None] + self.sampling
    xy = rotate(self.pose[future, :2] - self.pose[i, None, :2], -self.yaw[i, None])
    self.trajectory = trajectory_features(xy, self.yaw[future] - self.yaw[i, None])
    self.index = features(
      self.pose[i, 7:],
      self.dq[i],
      self.velocity[i],
      self.feet[i],
      self.support[i],
      self.trajectory,
    )
    self.norm = self.index.square().sum(-1)
    # Reset from a nearly stationary double-support pose.
    cost = (
      self.velocity.square().sum(-1)
      + 0.01 * self.dq.square().sum(-1)
      + ~self.support.all(-1)
    )
    self.idle = int(i[cost[i].argmin()])
    # Include low-displacement options regardless of the desired forward speed.
    self.braking = (xy.norm(dim=-1).amax(-1) < 0.18).nonzero().flatten()

  def foot_xy(self, pose):
    zero = torch.zeros_like(pose[..., :3])
    joints = pose[..., 7:]
    return self.ankles(
      pose[..., :3], pose[..., 3:7], joints, zero, zero, torch.zeros_like(joints)
    )[0][..., :2]


def trajectory_features(xy, yaw):
  return torch.cat([xy * 1.45, 0.8 * torch.stack((yaw.cos(), yaw.sin()), -1)], -1)
