"""Static classroom with walk-pose initialization and waypoint commands."""

from dataclasses import fields

import torch
from mjlab.managers import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_from_euler_xyz,
  quat_mul,
)

from supervisualmimic.navigation import NavigationCfg, TeacherGoalCommand
from supervisualmimic.terrain.classroom import FURNITURE, add_classroom, terrain_boxes
from supervisualmimic.terrain.command import (
  TerrainMotionCommand,
  TerrainMotionCommandCfg,
  heading_of,
)

from .contacts import FurnitureContactCfg, wall_hit
from .rewards import NavigationReward


class ClassroomCommand(TerrainMotionCommand):
  classroom = True

  def __init__(self, cfg, env):
    MotionCommand.__init__(self, cfg, env)
    self.terrain_table = torch.as_tensor(
      terrain_boxes()[:, 0], device=self.device
    ).unsqueeze(0)
    self.terrain_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.boxes = self.terrain_table.expand(self.num_envs, -1, -1)
    self.teacher = TeacherGoalCommand(
      self.num_envs,
      NavigationCfg(seed=env.cfg.seed),
      device=self.device,
      dt=env.step_dt,
    )
    self.direction = self.teacher.state.command
    self.reward = NavigationReward(self, env.step_dt)
    self.previous = env.sim.data.qpos[:, :7].clone()
    self.history = self.direction.new_zeros(self.num_envs, self.reward.window, 2)
    self.turning = self.terrain_ids.bool()
    self.finished = self.terrain_ids.clone()
    self.metrics.clear()

  def _resample_command(self, env_ids):
    ids = env_ids
    self.set_time_steps(
      ids, torch.randint(self.motion.time_step_total, (len(ids),), device=self.device)
    )
    xy, yaw = self.teacher.reset(ids)
    pos = self.body_pos_w[ids, 0]
    pos[:, :2] = xy
    q = self.body_quat_w[ids, 0]
    zero = torch.zeros_like(yaw)
    rotation = quat_from_euler_xyz(zero, zero, yaw - heading_of(q))
    self._write_reference_state_to_sim(
      ids,
      pos,
      quat_mul(rotation, q),
      quat_apply(rotation, self.body_lin_vel_w[ids, 0]),
      quat_apply(rotation, self.body_ang_vel_w[ids, 0]),
      self.joint_pos[ids],
      self.joint_vel[ids],
    )
    self.previous[ids] = self._env.sim.data.qpos[ids, :7]
    self.history[ids] = 0
    self.turning[ids] = False

  def _update_metrics(self):
    pass

  def _update_command(self, env_ids=None):
    t = self.teacher
    ids = t.ids if env_ids is None else env_ids
    ids = ids[self._env.episode_length_buf[ids] > 0]
    self.finished.zero_()
    if len(ids):
      before = t.state.goals_reached[ids]
      t.state.steps[ids] += 1
      t._update(
        ids,
        self.robot_body_pos_w[ids, 0, :2],
        heading_of(self.robot_body_quat_w[ids, 0]),
      )
      self.finished[ids] = t.state.goals_reached[ids] - before


class ClassroomCfg(TerrainMotionCommandCfg):
  def build(self, env):
    return ClassroomCommand(self, env)


def low(env, threshold):
  return env.scene["robot"].data.root_link_pos_w[:, 2] < threshold


def tilt(env, threshold):
  return -env.scene["robot"].data.projected_gravity_b[:, 2] < threshold


def outside(env):
  return env.scene["robot"].data.root_link_pos_w[:, :2].abs().amax(-1) > 5


def score(env):
  c = env.command_manager.get_term("motion")
  s = c.teacher.state
  a = env.action_manager
  bodies = (
    c.robot_body_pos_w,
    matrix_from_quat(c.robot_body_quat_w),
    c.robot_body_lin_vel_w,
    c.robot_body_ang_vel_w,
  )
  current = env.sim.data.qpos[:, :7]
  result, c.terms, c.history = c.reward(
    c.previous,
    current,
    bodies,
    c.robot_joint_pos,
    a.action,
    a.prev_action,
    s.command,
    s.velocity_reward_scale,
    c.history,
    c.turning,
    wall_hit(env),
  )
  c.previous.copy_(current)
  c.turning = c.terms.turning
  return result


def goal_command(env):
  return env.command_manager.get_term("motion").direction


def configure(env, cfg, args):
  env.observations["goal"].terms = {"navigation": ObservationTermCfg(func=goal_command)}
  cfg.init_from = str(args.checkpoint)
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
  env.rewards = {"navigation": RewardTermCfg(func=score, weight=1.0)}
  env.terminations = {
    "time_out": env.terminations["time_out"],
    "anchor_pos": TerminationTermCfg(func=low, params={"threshold": 0.45}),
    "anchor_ori": TerminationTermCfg(func=tilt, params={"threshold": 0.65}),
    "outside": TerminationTermCfg(func=outside),
    "classroom_collision": TerminationTermCfg(func=wall_hit),
  }
