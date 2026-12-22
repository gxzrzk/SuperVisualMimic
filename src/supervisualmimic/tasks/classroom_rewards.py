"""Batched classroom terms shared by simulation and imagined rollouts.

All positions and velocities use a common world frame. Time scaling is applied
by the caller exactly once. The root is link zero.
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor

from supervisualmimic.terrain.boxes import box_signed_distance


class Ball(NamedTuple):
  position: Tensor  # (B, 3)
  velocity: Tensor
  radius: Tensor  # (B,)
  active: Tensor  # (B,) bool


class Patrol(NamedTuple):
  # Surface distances from the root to moving hulls only, never furniture.
  surface_distance: Tensor  # (B, P)
  dodging: Tensor  # (B, P) bool


class ClassroomStep(NamedTuple):
  boxes: Tensor  # (B, K, 10) static furniture, excluding the floor
  radii: Tensor  # (L,) link sample radii
  speed: Tensor  # (B,) commanded speed
  heading: Tensor  # (B,) target yaw, held fixed across the step
  previous_yaw: Tensor
  was_turning: Tensor
  ball: Ball | None = None
  patrol: Patrol | None = None
  collision: Tensor | None = None  # authoritative substep contact mask if available


class Rewards(NamedTuple):
  track_goal_velocity: Tensor
  track_ang_vel_cmd: Tensor
  wall_cbf: Tensor
  ball_cbf: Tensor
  root_distance: Tensor
  collision: Tensor
  turning: Tensor

  def total(self, extra_failure: Tensor | None = None) -> Tensor:
    """Charge once even when a collision and another failure coincide."""
    failure = self.collision if extra_failure is None else self.collision | extra_failure
    return (
      1.5 * (self.track_goal_velocity + self.track_ang_vel_cmd)
      - self.wall_cbf
      - self.ball_cbf
      + 0.8 * self.root_distance
      - 200.0 * failure
    )


def root_distance(root: Tensor, patrol: Patrol | None, ball: Ball | None) -> Tensor:
  """LP-NavOA v7: nearest patrol during a dodge plus active ball centre."""
  value = root.new_zeros(root.shape[0])
  if patrol is not None and patrol.surface_distance.shape[-1]:
    distance = patrol.surface_distance.amin(-1).clamp(0, 1.5)
    distance = torch.where(patrol.dodging.any(-1), distance, 0.0)
    value = -torch.expm1(-0.3 * distance)
  if ball is not None:
    delta = torch.where(ball.active[:, None], ball.position - root, 0.0)
    value = value - torch.expm1(-0.3 * delta.norm(dim=-1))
  return value


def wall_cbf(points: Tensor, velocity: Tensor, radii: Tensor, boxes: Tensor):
  """Link barrier cost, tracking risk and predicted physical contact."""
  if not boxes.shape[1]:
    zero = points.new_zeros(points.shape[0])
    return zero, zero, zero.bool()
  distance, normal = box_signed_distance(points[:, :, None], boxes[:, None])
  gap = distance - radii[None, :, None]
  h = gap - 0.05
  vn = (normal * velocity[:, :, None]).sum(-1)
  violation = (-(vn + 1.5 * h)).clamp(0, 3)
  costs = torch.where(distance < 4, violation.square(), 0.0).flatten(1)
  cost = costs.topk(min(4, costs.shape[1])).values.mean(-1)
  nearest = gap.flatten(1).amin(-1)
  cost = cost + 2 * (1 - nearest / 0.20).clamp(0, 1)
  risk = ((0.50 - nearest) / 0.45).clamp(0, 1)
  return cost, risk, nearest <= 0


def ball_cbf(points: Tensor, velocity: Tensor, radii: Tensor, ball: Ball | None):
  if ball is None:
    zero = points.new_zeros(points.shape[0])
    return zero, zero.bool()
  active = ball.active[:, None]
  pos = torch.where(active, ball.position, 0.0)
  vel = torch.where(active, ball.velocity, 0.0)
  radius = torch.where(ball.active, ball.radius, 0.0)
  rel = pos[:, None] - points
  distance = rel.norm(dim=-1)
  gap = distance - radii - radius[:, None]
  rate = (rel * (vel[:, None] - velocity)).sum(-1) / distance.clamp_min(1e-6)
  violation = (-(rate + 0.75 * (gap - 0.1))).clamp(0, 15)
  threat = ball.active & (pos[:, 2] > radius + 0.05) & (vel[:, :2].norm(dim=-1) > 0.5)
  return torch.where(threat, violation.amax(-1), 0.0), ball.active & (gap <= 0).any(-1)


def _wrap(angle: Tensor) -> Tensor:
  return torch.atan2(angle.sin(), angle.cos())


def tracking(
  step: ClassroomStep,
  velocity: Tensor,
  yaw: Tensor,
  omega: Tensor,
  risk: Tensor,
  dt: float,
):
  before = _wrap(step.heading - step.previous_yaw)
  after = _wrap(step.heading - yaw)
  turning = (before.abs() > math.radians(35)) | (
    step.was_turning & (before.abs() > math.radians(24))
  )
  start = (before.abs() - 0.1).clamp_min(0)
  end = (after.abs() - 0.1).clamp_min(0)
  cmd = (0.5 * start * before.sign()).clamp(-1, 1)
  crossed = (before * after < 0) & (before.abs() + after.abs() < math.pi)
  hold = 0.05 * (before.abs() <= 0.1) * (1 - after.abs() / 0.1).clamp(0, 1).square()
  angular = (
    0.5 * (start - end - end * crossed) / dt
    - 0.1 * (omega - cmd).square()
    + hold * (1 - (omega / 0.1).square()).clamp(0, 1)
  )
  progress = velocity[:, 0] * step.heading.cos() + velocity[:, 1] * step.heading.sin()
  scale = (1 - 0.7 * risk).clamp(0.5, 1)
  span = (step.speed - 0.05).clamp_min(1e-6)
  forward = ((progress - 0.05) / (span * scale)).clamp(0, 1)
  forward = forward * torch.exp(-4 * (progress - step.speed).clamp_min(0).square())
  penalty = -0.2 * scale - 0.8 * ((-progress - 0.05) / span).clamp(0, 1)
  stop = torch.exp(-4 * velocity[:, :2].square().sum(-1))
  linear = torch.where(
    step.speed <= 0.05, stop, torch.where(progress > 0.05, forward, penalty)
  )
  return (
    linear * torch.where(turning, 0.5, 1.0),
    angular * torch.where(turning, 1.5, 1.0),
    turning,
  )


def classroom_rewards(
  step: ClassroomStep,
  positions: Tensor,
  rotations: Tensor,
  velocities: Tensor,
  angular_velocities: Tensor,
  dt: float,
) -> Rewards:
  """Score post-step bodies (B,L,3), with rotation matrices (B,L,3,3)."""
  wall, risk, hit = wall_cbf(positions, velocities, step.radii, step.boxes)
  ball, ball_hit = ball_cbf(positions, velocities, step.radii, step.ball)
  yaw = torch.atan2(rotations[:, 0, 1, 0], rotations[:, 0, 0, 0])
  linear, angular, turning = tracking(
    step, velocities[:, 0], yaw, angular_velocities[:, 0, 2], risk, dt
  )
  distance = root_distance(positions[:, 0], step.patrol, step.ball)
  collision = hit | ball_hit if step.collision is None else step.collision
  return Rewards(linear, angular, wall, ball, distance, collision, turning)


def simulation_reward(env, inputs, imagined_inputs):
  """mjlab applies dt. Use the same substep contacts as the termination manager."""
  from mjlab.utils.lab_api.math import matrix_from_quat

  motion = env.command_manager.get_term("motion")
  positions = motion.robot_body_pos_w - env.scene.env_origins[:, None]
  step = inputs(env, positions)._replace(
    collision=env.termination_manager.get_term("classroom_collision")
  )
  return classroom_rewards(
    step,
    positions,
    matrix_from_quat(motion.robot_body_quat_w),
    motion.robot_body_lin_vel_w,
    motion.robot_body_ang_vel_w,
    env.step_dt,
  ).total()


def configure_classroom_rewards(cfg, *, inputs, imagined_inputs, contacts):
  """Opt into shared rewards without changing other motion tasks.

  Both input providers take (environment, local body positions) and return
  ClassroomStep for that batch. Each must use its own command and dynamic
  obstacle state. contacts(env) returns per-world obstacle contacts over all
  control substeps, excluding ground and self contacts.
  """
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.managers.termination_manager import TerminationTermCfg

  cfg.terminations["classroom_collision"] = TerminationTermCfg(func=contacts)
  cfg.rewards["classroom"] = RewardTermCfg(
    func=simulation_reward,
    weight=1.0,
    params={"inputs": inputs, "imagined_inputs": imagined_inputs},
  )
