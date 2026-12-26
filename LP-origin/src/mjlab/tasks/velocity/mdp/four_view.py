"""Torso pinholes in front/back/left/right order. One scan per control step."""

import math
from dataclasses import dataclass

import torch
import warp as wp

from mjlab.sensor import ObjRef, PinholeCameraPatternCfg, RayCastSensorCfg
from mjlab.sensor.raycast_sensor import RayCastSensor

VIEWS = {
  "depth_front": 0.0,
  "depth_back": math.pi,
  "depth_left": math.pi / 2,
  "depth_right": -math.pi / 2,
}
HEIGHT, WIDTH = 32, 48
NEAR, FAR = 0.1, 6.0
MOUNT = (0.01, 0.01, 0.44)


@dataclass
class TorsoPattern(PinholeCameraPatternCfg):
  width: int = WIDTH
  height: int = HEIGHT
  fovy: float = 110.0
  fovx: float = 100.0
  yaw: float = 0.0

  def camera_axes(self):
    """Forward, left and up in torso coordinates, pitched down before yaw."""
    c, s = math.cos(self.yaw), math.sin(self.yaw)
    pitch = math.radians(15.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return (cp * c, cp * s, -sp), (-s, c, 0.0), (sp * c, sp * s, cp)

  def generate_rays(self, mj_model, device):
    v, u = torch.meshgrid(
      torch.arange(self.height, device=device) + 0.5,
      torch.arange(self.width, device=device) + 0.5,
      indexing="ij",
    )
    y = (1 - 2 * u / self.width) * math.tan(math.radians(self.fovx / 2))
    z = (1 - 2 * v / self.height) * math.tan(math.radians(self.fovy / 2))
    local = torch.stack((torch.ones_like(y), y, z), -1).reshape(-1, 3)
    rays = local @ local.new_tensor(self.camera_axes())
    return rays.new_tensor(MOUNT).expand_as(rays), torch.nn.functional.normalize(
      rays, dim=-1
    )


class DepthSensor(RayCastSensor):
  def initialize(self, mj_model, *args, **kwargs):
    super().initialize(mj_model, *args, **kwargs)
    rays = self._local_directions
    forward, _, _ = self.cfg.pattern.camera_axes()
    self.cosine = rays @ rays.new_tensor(forward)
    # Only raised terrain obstacles contribute to braking. Robot limbs and floor
    # remain visible to the policy. Warp marks misses with geom ID -1.
    self.obstacles = torch.tensor(
      [
        mj_model.geom(i).name.startswith("terrain_")
        and mj_model.geom_pos[i, 2] + mj_model.geom_size[i, 2] > 0.05
        for i in range(mj_model.ngeom)
      ]
      + [False],
      device=rays.device,
    )

  def clearance(self, robot_xy, heading):
    points = self.data.hit_pos_w[..., :2] - robot_xy[:, None]
    angle = heading + self.cfg.pattern.yaw
    c, s = angle.cos()[:, None], angle.sin()[:, None]
    x, y = points.unbind(-1)
    along = x * c + y * s
    lateral = y * c - x * s
    # Project valid hits into a body-aligned corridor of robot radius 25 cm.
    valid = self.obstacles[wp.to_torch(self._ray_geomid)]
    valid &= (along > 0) & (lateral.abs() <= 0.25)
    # At torso height the nearest edge can disappear below the last row.
    # A horizontal tabletop filling that row provides no lower bound on
    # clearance. Treat it as blocked instead of using the more distant top.
    bottom = slice(-WIDTH, None)
    hidden_edge = valid[:, bottom] & (self.data.normals_w[:, bottom, 2] > 0.95)
    nearest = along.masked_fill(~valid, FAR).amin(-1).clamp_max(FAR)
    return nearest.masked_fill(hidden_edge.any(-1), 0.0)


@dataclass
class DepthSensorCfg(RayCastSensorCfg):
  def build(self):
    return DepthSensor(self)


def cameras():
  return tuple(
    DepthSensorCfg(
      name=name,
      frame=ObjRef(type="body", name="torso_link", entity="robot"),
      pattern=TorsoPattern(yaw=yaw),
      include_geom_groups=(0, 3),
      # Radial range must reach the far *plane* even at image corners.
      max_distance=13.0,
    )
    for name, yaw in VIEWS.items()
  )


def depth_image(env, sensor_name):
  sensor = env.scene[sensor_name]
  depth = sensor.data.distances * sensor.cosine
  return (depth.clamp(NEAR, FAR) - NEAR) / (FAR - NEAR) - 0.5
