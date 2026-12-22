"""Teacher-guided classroom tracking for both policy encoders."""

from dataclasses import fields

import torch
from mjlab.managers import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.utils.lab_api.math import matrix_from_quat

from supervisualmimic.navigation import NavigationCfg
from supervisualmimic.teacher import ClassroomTeacher
from supervisualmimic.terrain.classroom import FURNITURE, add_classroom, terrain_boxes
from supervisualmimic.terrain.command import (
  TerrainMotionCommand,
  TerrainMotionCommandCfg,
)
from supervisualmimic.utils.tracking_reward import tracking_reward

from .contacts import FurnitureContactCfg, wall_hit
from .reference import GOAL_DIM, reference_window, targets


class ClassroomCommand(TerrainMotionCommand):
  teacher_cls = ClassroomTeacher
  classroom = True
  motion_goal_dim = GOAL_DIM

  def __init__(self, cfg, env):
    MotionCommand.__init__(self, cfg, env)
    self.terrain_table = torch.as_tensor(
      terrain_boxes()[:, 0], device=self.device
    ).unsqueeze(0)
    self.terrain_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.boxes = self.terrain_table.expand(self.num_envs, -1, -1)
    if self.num_envs % 2 or abs(env.step_dt - 0.02) > 1e-6:
      raise ValueError("Joint training requires equal halves and 50 Hz control")
    self.ids = torch.arange(self.num_envs, device=self.device)
    self.teacher = self.teacher_cls(
      self.num_envs, device=self.device, seed=env.cfg.seed
    )
    self.direction = self.teacher.command
    self.finished = self.terrain_ids.clone()
    self.metrics.clear()
    # Observation shape inference runs before the first environment reset.
    self.window = reference_window(self.teacher)
    self.window[..., 3] = 1

  # The original tracking terminations read the pelvis target for this action.
  @property
  def anchor_pos_w(self):
    return self.window[:, -1, :3]

  @property
  def anchor_quat_w(self):
    return self.window[:, -1, 3:7]

  def _refresh(self):
    self.time_steps.copy_(self.teacher.frame)
    self.window = reference_window(self.teacher)

  def _resample_command(self, env_ids):
    pose = self.teacher.reset(env_ids)
    zero = torch.zeros_like(pose[:, :3])
    self._write_reference_state_to_sim(
      env_ids,
      pose[:, :3],
      pose[:, 3:7],
      zero,
      zero,
      pose[:, 7:],
      self.teacher.dq[env_ids, 0],
    )
    self._refresh()

  def _update_metrics(self):
    pass

  def _update_command(self, env_ids=None):
    ids = self.ids if env_ids is None else env_ids
    ids = ids[self._env.episode_length_buf[ids] > 0]
    self.finished.zero_()
    if len(ids):
      reached = self.teacher.nav.state.goals_reached
      before = reached[ids]
      self.teacher.step(
        self._env.sim.data.qpos[:, :36],
        joint_velocity=self.robot_joint_vel,
        velocity_xy=self.robot_body_lin_vel_w[:, 0, :2],
        ids=ids,
      )
      self.finished[ids] = reached[ids] - before
    self._refresh()


class ClassroomCfg(TerrainMotionCommandCfg):
  def build(self, env):
    return ClassroomCommand(self, env)


def outside(env):
  return env.scene["robot"].data.root_link_pos_w[:, :2].abs().amax(-1) > 5


def score(env):
  c = env.command_manager.get_term("motion")
  a = env.action_manager
  bodies = (
    c.robot_body_pos_w,
    matrix_from_quat(c.robot_body_quat_w),
    c.robot_body_lin_vel_w,
    c.robot_body_ang_vel_w,
  )
  # MuJoCo's reward manager applies dt once after this call.
  dt = env.step_dt
  c.score = (
    tracking_reward(
      env.sim.data.qpos[:, :7],
      *bodies,
      torch.cat((c.robot_joint_pos, c.robot_joint_vel), -1),
      a.action,
      a.prev_action,
      *targets(c.motion.fk, c.window, dt),
      c.robot.data.soft_joint_pos_limits[0],
      dt,
    )
    / dt
  )
  return c.score


def goal_command(env):
  return env.command_manager.get_term("motion").direction


def configure(env, cfg, *, terrain_probes=False):
  env.observations["goal"].terms = {
    "teacher_command": ObservationTermCfg(func=goal_command)
  }
  cfg.slot_mix = (
    {"motion": 0.5, "vision": 0.5} if cfg.tasks.vision.enabled else {"motion": 1.0}
  )
  cfg.enable_terrain_probes = terrain_probes
  cfg.wm_terrain_features = cfg.enable_terrain_probes
  cfg.sampling_mode = "uniform"
  env.scene.terrain = None
  env.scene.entities = {"robot": env.scene.entities["robot"]}
  env.scene.spec_fn = lambda spec: add_classroom(spec.worldbody)
  del env.events["box_fields"]
  env.scene.sensors += (
    FurnitureContactCfg(
      name="furniture_contact",
      primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
      fields=("found", "dist"),
      reduce="mindist",
      num_slots=1,
      control_substeps=env.decimation,
      furniture_geoms=tuple("classroom_" + b.name for b in FURNITURE),
    ),
  )
  old = env.commands["motion"]
  old.sampling_mode = "uniform"
  old.resampling_time_range = (1e9, 1e9)
  env.commands["motion"] = ClassroomCfg(
    **{f.name: getattr(old, f.name) for f in fields(old)}
  )
  env.episode_length_s = NavigationCfg().episode_seconds
  env.rewards = {"tracking": RewardTermCfg(func=score, weight=1.0)}
  env.terminations = {
    **{
      key: env.terminations[key]
      for key in ("time_out", "anchor_pos", "anchor_ori", "anchor_far")
    },
    "outside": TerminationTermCfg(func=outside),
    "classroom_collision": TerminationTermCfg(func=wall_hit),
  }
