"""Stage 2 uses the Stage 1 tracking task, with kinematic scene updates."""

from dataclasses import fields, replace
from functools import wraps

import torch
from mjlab.managers.termination_manager import TerminationTermCfg

from supervisualmimic import paths
from supervisualmimic.safe import config as safety
from supervisualmimic.stage1 import environment as base
from supervisualmimic.tasks.action_delay import (
  DelayedJointPositionAction,
  DelayedJointPositionActionCfg,
)

from .patrol import HULLS
from .scene import add_scene
from .teacher import DodgeTeacher


class TrackingDeviation:
  """Detect sustained departures from the pre-action plan at 50 Hz."""

  def __init__(self, num_envs, device):
    self.history = torch.zeros(15, num_envs, dtype=torch.bool, device=device)
    self.active = torch.zeros(num_envs, dtype=torch.bool, device=device)
    self.index = 0

  def update(self, window, previous_xy, qpos, elapsed, done):
    # The final window entry is the next control frame, not the last
    # strided motion goal. G1's first twelve joints are the two legs.
    target = window[:, -1]
    leg_mse = (qpos[:, 7:19] - target[:, 7:19]).square().mean(-1)
    actual = (qpos[:, :2] - previous_xy) / 0.02
    reference = (target[:, :2] - window[:, 0, :2]) / 0.02
    speed_sq = reference.square().sum(-1)
    slow = (speed_sq > 0.5**2) & ((actual * reference).sum(-1) < 0.25 * speed_sq)
    bad = (leg_mse > 0.30**2) | ((actual - reference).square().sum(-1) > 0.8**2) | slow
    # Reset rows may already contain a restored pose and a nonzero timer.
    self.history.masked_fill_(done[None], False)
    self.history[self.index] = bad & (elapsed > 25) & ~done
    self.index = (self.index + 1) % len(self.history)
    sustained = self.history.sum(0) >= 12
    event = sustained & ~self.active
    self.active = sustained
    return event


class PatrolCommand(base.ClassroomCommand):
  teacher_cls = DodgeTeacher

  def _refresh(self):
    # Map padded jump windows to the original, unpadded mjlab frame numbers.
    db = self.teacher.db
    frame = self.teacher.frame
    clip = db.clip[frame]
    ends = self.motion.motion_ends
    starts = torch.cat((ends.new_zeros(1), ends[:-1]))
    self.time_steps.copy_(
      (starts[clip] + frame - db.starts[clip]).minimum(ends[clip] - 1)
    )
    self.window = base.reference_window(self.teacher)

  @property
  def joint_pos(self):
    return self.window[:, 0, 7:36]

  @property
  def joint_vel(self):
    return self.window[:, 0, 36:]

  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    self.write_patrol(0, env_ids)

  def write_patrol(self, offset, rows=slice(None)):
    data = self._env.sim.data
    boxes = self.teacher.patrol.boxes(offset)[rows]
    data.mocap_pos[rows] = boxes[..., :3]
    data.mocap_quat[rows] = boxes[..., 3:7]


class PatrolCommandCfg(base.ClassroomCfg):
  def build(self, env):
    return PatrolCommand(self, env)


class PatrolAction(DelayedJointPositionAction):
  def apply_actions(self):
    super().apply_actions()
    self._env.command_manager.get_term("motion").write_patrol(
      self._substep / self._env.cfg.decimation
    )


class PatrolActionCfg(DelayedJointPositionActionCfg):
  def build(self, env):
    return PatrolAction(self, env)


def noise_rows(size, joint, device):
  """Each task's first half is noisy, second half is nominal."""
  tasks = 2 if joint else 1
  if size % (2 * tasks):
    raise ValueError("Each task needs equal noisy and clean rows")
  width = size // tasks
  return torch.arange(size, device=device) % width < width // 2


def noisy_startup(func, joint):
  # Preserve mjlab's model_fields and recompute metadata for per-world physics.
  @wraps(func)
  def apply(env, env_ids, **kwargs):
    mask = noise_rows(env.num_envs, joint, env.device)
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    func(env, ids[mask[ids]], **kwargs)

  return apply


def configure(env, cfg, *, terrain_probes=False, joint=True):
  cfg.future_patrol_weight = (
    safety.vision_future_patrol_weight
    if joint and safety.vision_future_patrol_enabled
    else 0.0
  )
  cfg.imagination_replan = True
  cfg.accelerate_imagination = True
  for name in ("base_com", "foot_friction", "encoder_bias"):
    event = env.events[name]
    event.func = noisy_startup(event.func, joint)
  if joint:
    vision = cfg.tasks.vision
    camera = replace(vision.camera, frame_offsets=(0, 5, 10))
    cfg.tasks = replace(
      cfg.tasks,
      vision=replace(vision, camera=camera, spatiotemporal=True, feature_dim=256),
    )
    cfg.latent_bc_weight = 0.35
    cfg.latent_bc_sigma = 0.4
    cfg.action_bc_weight = 0.25
  else:
    cfg.tasks = replace(cfg.tasks, vision=replace(cfg.tasks.vision, enabled=False))
    cfg.latent_bc_weight = 0.0
  base.configure(env, cfg, terrain_probes=terrain_probes)
  env.commands["motion"].motion_file = [
    str(p) for p in sorted((paths.data_dir() / "dodge_v2/train").rglob("*.npz"))
  ]
  env.scene.spec_fn = add_scene
  env.scene.sensors += (
    replace(env.scene.sensors[-1], name="patrol_contact", furniture_geoms=HULLS),
  )
  env.terminations["patrol_collision"] = TerminationTermCfg(
    func=base.wall_hit, params={"sensor_name": "patrol_contact"}
  )
  for terms, key, cls in [
    (env.commands, "motion", PatrolCommandCfg),
    (env.actions, "joint_pos", PatrolActionCfg),
  ]:
    old = terms[key]
    terms[key] = cls(**{f.name: getattr(old, f.name) for f in fields(old)})
