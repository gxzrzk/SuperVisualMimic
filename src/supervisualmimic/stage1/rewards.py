"""Navigation reward per second for physics and imagined trajectories."""

import torch

from supervisualmimic.tasks.classroom_rewards import ClassroomStep, classroom_rewards
from supervisualmimic.terrain.command import heading_of


class NavigationReward:
  def __init__(self, cmd, dt):
    self.dt = dt
    self.window = round(0.3 / dt)
    self.boxes = cmd.terrain_table
    self.limits = cmd.robot.data.soft_joint_pos_limits[0].clone()
    names = cmd.cfg.body_names
    self.feet = [i for i, n in enumerate(names) if "ankle_roll" in n]
    assert len(self.feet) == 2, names
    self.feet = torch.tensor(self.feet, device=self.boxes.device)
    self.radii = self.boxes.new_tensor(
      [0.13 if n in ("pelvis", "torso_link") else 0.065 for n in names]
    )
    self.knots = self.boxes.new_tensor(
      [-0.25, -0.10, -0.02, 0.02, 0.05, 0.25, 1.0, 1.6]
    )
    self.scores = self.boxes.new_tensor([-1.0, -0.7, -0.3, -0.3, -0.05, 0.0, 1.0, 0.0])

  def velocity(self, history, delta, heading, speed):
    advance = (delta * torch.stack([heading.cos(), heading.sin()], -1)).sum(-1)
    moving = speed > 0.05
    entry = torch.stack([advance, self.dt * speed], -1) * moving[:, None]
    history = torch.cat([history[:, 1:], entry[:, None]], 1)
    progress, target = history.sum(1).unbind(-1)
    ratio = (progress / target.clamp_min(1e-8)).clamp(-0.25, 1.6)
    hi = torch.searchsorted(self.knots, ratio).clamp(1, 7)
    lo = hi - 1
    t = (ratio - self.knots[lo]) / (self.knots[hi] - self.knots[lo])
    stop = torch.exp(-delta.square().sum(-1) / (0.5 * self.dt) ** 2)
    return history, torch.where(
      moving, torch.lerp(self.scores[lo], self.scores[hi], t), stop
    )

  def __call__(
    self,
    previous,
    current,
    bodies,
    joints,
    action,
    prior,
    command,
    scale,
    history,
    turning,
    *,
    extra_failure,
    contact=None,
  ):
    yaw = heading_of(previous[:, 3:7])
    heading = yaw + command[:, 0]
    speed = command[:, 1]
    step = ClassroomStep(
      self.boxes.expand(len(speed), -1, -1),
      self.radii,
      speed,
      heading,
      yaw,
      turning,
      collision=contact,
    )
    terms = classroom_rewards(step, *bodies, self.dt)
    history, linear = self.velocity(
      history, current[:, :2] - previous[:, :2], heading, speed
    )
    terms = terms._replace(track_goal_velocity=linear * scale)
    pos, _, vel, omega = bodies
    clearance = (
      (pos[:, self.feet, 2] - 0.12).square() * vel[:, self.feet, :2].norm(dim=-1)
    ).sum(-1)
    limit = (joints - joints.clamp(self.limits[:, 0], self.limits[:, 1])).abs().sum(-1)
    score = (
      terms.total(extra_failure)
      - 0.01 * (action - prior).square().sum(-1)
      - 0.05 * omega[:, 0, :2].square().sum(-1)
      - clearance
      - 2 * limit
    )
    return score, terms, history
