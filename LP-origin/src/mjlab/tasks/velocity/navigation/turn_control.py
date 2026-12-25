"""Continuous heading and speed commands for the classroom teacher."""

import torch
from torch import Tensor

from .config import NavigationCfg


def turn_profile(delta_yaw: Tensor, maximum: float = 1.3) -> tuple[Tensor, Tensor]:
  """Speed ceiling and signed velocity reward multiplier."""
  angle = delta_yaw.abs().rad2deg()

  def smooth(start, end):
    t = ((angle - start) / (end - start)).clamp(0, 1)
    return t.square() * (3 - 2 * t)

  first = smooth(20, 45)
  second = smooth(45, 75)
  stop = smooth(75, 90)
  speed = (maximum - 0.4) * (1 - first) + 0.2 * (1 - second) + 0.2 * (1 - stop)
  return speed, 0.2 + 0.5 * (1 - first) + 0.3 * (1 - second)


def navigation_command(
  cfg: NavigationCfg,
  xy: Tensor,
  yaw: Tensor,
  waypoint: Tensor,
  start: Tensor,
  goal: Tensor,
  valid: Tensor,
) -> tuple[Tensor, Tensor]:
  delta = waypoint - xy
  # atan2 has undefined derivatives at a coincident waypoint, including
  # invalid routes masked out after the heading calculation.
  dx, dy = delta.unbind(-1)
  coincident = (dx == 0) & (dy == 0)
  error = torch.atan2(dy, torch.where(coincident, 1.0, dx)) - yaw
  heading = torch.atan2(error.sin(), error.cos()).clamp(-cfg.max_yaw, cfg.max_yaw)
  cap, scale = turn_profile(heading, cfg.max_speed)
  ramp = torch.minimum((xy - start).norm(dim=-1), (xy - goal).norm(dim=-1)).clamp_max(1)
  speed = torch.minimum(cap, cfg.min_speed + (cfg.max_speed - cfg.min_speed) * ramp)
  command = torch.stack((heading, speed), dim=-1)
  return command.masked_fill(~valid[:, None], 0), scale
