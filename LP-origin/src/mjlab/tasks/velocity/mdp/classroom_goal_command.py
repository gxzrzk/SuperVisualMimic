"""Static navigation followed by LP's original command-side safety envelope."""

from dataclasses import dataclass

import torch

from ..navigation import NavigationCfg, TeacherGoalCommand
from .circular_goal_command import (
  CircularGoalTrackingCommand,
  CircularGoalTrackingCommandCfg,
)


@dataclass(kw_only=True)
class ClassroomGoalCfg(CircularGoalTrackingCommandCfg):
  furnished: bool

  def build(self, env):
    return ClassroomGoal(self, env)


class ClassroomGoal(CircularGoalTrackingCommand):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    nav_cfg = NavigationCfg(
      furnished=cfg.furnished,
      seed=env.cfg.seed if env.cfg.seed is not None else 42,
      episode_seconds=env.cfg.episode_length_s,
    )
    self.nav = TeacherGoalCommand(
      env.num_envs, nav_cfg, device=env.device, dt=env.step_dt
    )
    self.raw_command = self.nav.state.command
    self.fresh = torch.zeros_like(self.delta_yaw, dtype=torch.bool)

  def _resample_command(self, env_ids):
    # The LP reset event already supplied height and velocities. FK is not
    # refreshed yet, so read the root free joint directly from qpos.
    xy, yaw = self.nav.reset(env_ids)
    pose = self._env.sim.data.qpos[env_ids, :7].clone()
    pose[:, :2] = xy + self._env.scene.env_origins[env_ids, :2]
    pose[:, 3:] = 0
    pose[:, 3] = (yaw / 2).cos()
    pose[:, 6] = (yaw / 2).sin()
    self.robot.write_root_link_pose_to_sim(pose, env_ids)
    self.fresh[env_ids] = True

  def _update_command(self):
    xy = self.robot.data.root_link_pos_w[:, :2] - self._env.scene.env_origins[:, :2]
    self.nav.step(xy, self.robot.data.heading_w, self.nav.ids[~self.fresh])

  def _get_raycast_clearance(self, sensor_name):
    sensor = self._env.scene[sensor_name]
    distance = sensor.clearance(
      self.robot.data.root_link_pos_w[:, :2], self.robot.data.heading_w
    )
    self.metrics[sensor_name + "_clearance"] = distance
    return distance

  def after_sense(self):
    self.fresh.zero_()
    self._base_target_velocity_cmd.copy_(self.raw_command[:, 1])
    self.delta_yaw, speed = self._apply_safety_velocity_envelope(self.raw_command[:, 0])
    self._command[:, 0] = self.delta_yaw
    self._command[:, 1] = speed
    self.goal_angle_w = self.robot.data.heading_w + self.delta_yaw
    self.goal_pos_w[:, :2] = (
      self.nav.state.final_goal + self._env.scene.env_origins[:, :2]
    )
    self.goal_pos_w[:, 2] = self.robot.data.root_link_pos_w[:, 2]
    self.metrics["heading_error"] = self.delta_yaw.abs()
    self.metrics["goals_reached"] = self.nav.state.goals_reached.float().clone()
    self.metrics["raw_heading"] = self.raw_command[:, 0].clone()
    self.metrics["filtered_heading"] = self.delta_yaw.clone()
    self.metrics["speed_filtered"] = (speed != self.raw_command[:, 1]).float()
    self.metrics["raw_speed"] = self.raw_command[:, 1].clone()
    self.metrics["filtered_speed"] = speed.clone()
    self.metrics["heading_filtered"] = (
      self.delta_yaw != self.raw_command[:, 0]
    ).float()
