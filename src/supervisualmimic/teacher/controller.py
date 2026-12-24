"""Batched classroom motion selection, independent of the learned policy."""

from dataclasses import dataclass

import torch
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from supervisualmimic.navigation import NavigationCfg, TeacherGoalCommand
from supervisualmimic.navigation.turn_control import navigation_command
from supervisualmimic.representations import (
  GOAL_FRAME_STRIDE,
  NUM_GOAL_FRAMES,
  assemble_anchor_window,
)
from supervisualmimic.terrain.classroom import FURNITURE, STATIONS
from supervisualmimic.terrain.command import heading_of

from .database import (
  DT,
  HORIZON,
  SAMPLES,
  MotionDatabase,
  features,
  rotate,
  trajectory_features,
)


@dataclass(frozen=True)
class MatchCfg:
  interval: int = 10
  blend: int = 8
  candidates: int = 12
  switch_cost: float = 0.48
  chunk: int = 128

  def __post_init__(self):
    if (
      not 1
      <= self.blend
      <= self.interval
      <= HORIZON - (NUM_GOAL_FRAMES - 1) * GOAL_FRAME_STRIDE
    ):
      raise ValueError("Need 1 <= blend <= interval and a complete future goal window")
    if min(self.chunk, self.candidates) < 1 or self.switch_cost < 0:
      raise ValueError("Invalid motion search parameters")


def desired_path(nav, ids, xy, yaw):
  """Project four 300 ms segments, querying the planner again after a corner."""
  s, p = nav.state, nav.planner
  waypoint, goal = s.waypoint[ids], s.final_goal[ids]
  valid = s.route_valid[ids] & ~s.timed_out[ids]
  command = s.command[ids]
  origin, initial = xy, yaw
  path = []
  dt = SAMPLES[0] * DT
  for j in range(len(SAMPLES)):
    if j:
      close = (
        ((xy - waypoint).norm(dim=-1) < nav.cfg.lookahead / 2)
        & valid
        & ((goal - waypoint).norm(dim=-1) > 1e-4)
      )
      if close.any():
        waypoint[close], valid[close] = p.waypoints(xy[close], s.goal_node[ids[close]])
      command, _ = navigation_command(
        nav.cfg, xy, yaw, waypoint, s.segment_start[ids], goal, valid
      )
      command = p.limit_speed(xy, yaw, command)
    delta = waypoint - xy
    dist = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    xy = xy + delta * (command[:, 1:] * dt / dist).clamp_max(1)
    yaw = yaw + command[:, 0].clamp(-1.7 * dt, 1.7 * dt)
    path.append(
      torch.cat((rotate(xy - origin, -initial), (yaw - initial)[:, None]), -1)
    )
  return torch.stack(path, 1)


def align(db, ids, root):
  """Apply a single rigid XY/yaw transform to each candidate window."""
  idx = ids[:, None] + torch.arange(HORIZON + 1, device=ids.device)
  pose = db.pose[idx]
  angle = heading_of(root[:, 3:7]) - db.yaw[ids]
  pose[:, :, :2] = root[:, None, :2] + rotate(
    pose[:, :, :2] - pose[:, 0:1, :2], angle[:, None]
  )
  zero = torch.zeros_like(angle)
  rotation = quat_from_euler_xyz(zero, zero, angle)
  pose[:, :, 3:7] = quat_mul(
    rotation[:, None].expand(-1, HORIZON + 1, -1), pose[:, :, 3:7]
  )
  return pose


class Matcher:
  def __init__(self, db, planner, cfg):
    self.db, self.planner, self.cfg = db, planner, cfg
    self.spacing = STATIONS[1] - STATIONS[0]
    self.checks = torch.arange(0, HORIZON + 1, 5, device=db.device)

  def clearance(self, xy, yaw, ids):
    """Signed margins in metres, one per candidate. Check swept root and limbs."""
    db, p = self.db, self.planner
    idx = ids[..., None] + self.checks
    theta = yaw[:, None] - db.yaw[ids]
    shift = xy[:, None] - rotate(db.pose[ids, :2], theta)
    root = rotate(db.pose[idx, :2], theta[..., None]) + shift[:, :, None]
    margin = p.clearance(root[:, :, :-1], root[:, :, 1:]).amin(-1) - p.cfg.robot_radius
    points = db.points[idx]
    body = rotate(points[..., :2], theta[..., None, None]) + shift[:, :, None, None]
    # Each limb sphere vs the nearest upright furniture box in L-infinity.
    # Restrict memory use to the nearest desk/chair station in the regular grid.
    for box in FURNITURE[:2]:
      # Desks and chairs form two uniform grids with different Y offsets.
      x, y = body.unbind(-1)

      def axis_gap(x, first, size):
        node = ((x - first) / self.spacing).round().clamp(0, len(STATIONS) - 1)
        return (x - first - node * self.spacing).abs() - size / 2

      gap = torch.maximum(
        axis_gap(x, box.center[0], box.size[0]), axis_gap(y, box.center[1], box.size[1])
      )
      gap = (
        torch.maximum(gap, (points[..., 2] - box.center[2]).abs() - box.size[2] / 2)
        - db.radii
      )
      margin = margin.minimum(gap.amin((-1, -2)))
    return margin

  def choose(self, pose, dq, velocity, feet, support, path, current, *, rows=None):
    db, cfg = self.db, self.cfg
    yaw = heading_of(pose[:, 3:7])
    desired = trajectory_features(path[:, :, :2], path[:, :, 2])
    query = features(pose[:, 7:], dq, rotate(velocity, -yaw), feet, support, desired)
    cost = db.norm[None] - 2 * (query @ db.index.T)
    # A valid continuation competes even when outside the shortlist.
    ok = current + HORIZON <= db.ends[current]
    same = db.valid[None] == current[:, None]
    cost -= cfg.switch_cost * same
    values, cols = cost.topk(min(cfg.candidates, len(db.valid)), largest=False)
    if len(db.braking):
      slow, ix = cost[:, db.braking].topk(min(3, len(db.braking)), largest=False)
      values = torch.cat([values, slow], 1)
      cols = torch.cat([cols, db.braking[ix]], 1)
    keep = torch.searchsorted(db.valid, current).clamp_max(len(db.valid) - 1)
    values = torch.cat(
      (values, cost.gather(1, keep[:, None]).masked_fill(~ok[:, None], torch.inf)), 1
    )
    ids = db.valid[torch.cat((cols, keep[:, None]), 1)]
    margin = self.clearance(pose[:, :2], yaw, ids)
    # Prefer a clear motion even if that means braking or turning in place.
    risk = 80 * (0.09 - margin).clamp_min(0).square() + 1000 * (margin < 0)
    best = (values + risk).argmin(-1, keepdim=True)
    return ids.gather(1, best).squeeze(1), margin.gather(1, best).squeeze(1)


class ClassroomTeacher:
  """reset() first. step() consumes measured [xyz,wxyz,q] or follows the reference."""

  def __init__(
    self,
    num_envs: int,
    *,
    device="cpu",
    seed=42,
    db: MotionDatabase | None = None,
    cfg: MatchCfg | None = None,
  ):
    cfg = cfg or MatchCfg()
    self.db = db = db if db is not None else MotionDatabase(device=device)
    self.nav = TeacherGoalCommand(
      num_envs, NavigationCfg(seed=seed), device=db.device, dt=DT
    )
    self.cfg = cfg
    self.matcher = Matcher(db, self.nav.planner, cfg)
    self.ids = self.nav.ids
    self.cursor = torch.zeros_like(self.ids)
    self.start = torch.full_like(self.ids, db.idle)
    self.plan = db.pose.new_zeros(num_envs, HORIZON + 1, 36)
    self.dq = db.pose.new_zeros(num_envs, HORIZON + 1, 29)
    self.margin = db.pose.new_zeros(num_envs)
    self.path = db.pose.new_zeros(num_envs, len(SAMPLES), 3)
    self.switches = torch.zeros_like(self.ids)
    self.last_pose = db.pose.new_zeros(num_envs, 36)
    self.offsets = torch.arange(NUM_GOAL_FRAMES, device=db.device) * GOAL_FRAME_STRIDE

  @property
  def pose(self):
    return self.plan[self.ids, self.cursor]

  @property
  def command(self):
    return self.nav.state.command

  @property
  def frame(self):
    return self.start + self.cursor

  def motion_goal(self, root=None):
    """Tracking layout: 10 x (q,dq), then relative XYZ and rotation-6D."""
    root = self.pose if root is None else root
    rows = self.ids[:, None]
    idx = self.cursor[:, None] + self.offsets
    window = self.plan[rows, idx]
    content = torch.cat([window[..., 7:], self.dq[rows, idx]], -1).flatten(1)
    pos, ori = assemble_anchor_window(
      root[:, :3], root[:, 3:7], window[:, :, :3], window[:, :, 3:7]
    )
    return torch.cat([content, pos, ori], -1)

  @torch.no_grad()
  def reset(self, ids=None):
    ids = self.ids if ids is None else ids.to(device=self.db.device, dtype=torch.long)
    if not len(ids):
      return self.pose[ids]
    xy, yaw = self.nav.reset(ids)
    self._reset_scene(ids, xy)
    self.start[ids] = self.db.idle
    self.cursor[ids] = 0
    self.switches[ids] = 0
    zero = torch.zeros_like(yaw)
    root = torch.cat([xy, zero[:, None], quat_from_euler_xyz(zero, zero, yaw)], 1)
    self.plan[ids] = align(self.db, self.start[ids], root)
    self.dq[ids] = self.db.dq[
      self.start[ids, None] + torch.arange(HORIZON + 1, device=ids.device)
    ]
    self._match(ids, self.pose[ids], self.dq[ids, 0], torch.zeros_like(xy), None)
    self.switches[ids] = 0
    self.last_pose[ids] = self.pose[ids]
    return self.pose[ids]

  def _reset_scene(self, ids, xy):
    pass

  def _match(self, ids, pose, dq, velocity, support):
    db = self.db
    path = desired_path(self.nav, ids, pose[:, :2], heading_of(pose[:, 3:7]))
    self.path[ids] = path
    current = self.frame[ids]
    contact = db.support[current] if support is None else support
    feet = rotate(
      db.foot_xy(pose) - pose[:, None, :2], -heading_of(pose[:, 3:7])[:, None]
    )
    choices = []
    for i in range(0, len(ids), self.cfg.chunk):
      sl = slice(i, i + self.cfg.chunk)
      choices.append(
        self.matcher.choose(
          pose[sl],
          dq[sl],
          velocity[sl],
          feet[sl],
          contact[sl],
          path[sl],
          current[sl],
          rows=ids[sl],
        )
      )
    start, margin = [torch.cat(t) for t in zip(*choices, strict=True)]
    self.margin[ids] = margin
    self._commit_plan(ids, pose, dq, contact, current, start)

  def _match_due(self, active, actual):
    return active & (self.cursor >= self.cfg.interval)

  def _limit_correction(self, ids, start, correction):
    return correction.clamp(-0.04, 0.04)

  def _commit_plan(self, ids, pose, dq, contact, current, start):
    db = self.db
    self.switches[ids] += (start != current).long()
    new = align(db, start, pose)
    # Cross-fade both advancing clips. Match quaternion signs before nlerp.
    length = self.cfg.blend
    t = torch.arange(length, device=ids.device)
    prev = self.plan[ids[:, None], self.cursor[ids, None] + t]
    incoming = new[:, :length]
    sign = (prev[:, :, 3:7] * incoming[:, :, 3:7]).sum(-1, keepdim=True) < 0
    incoming[:, :, 3:7] = torch.where(sign, -incoming[:, :, 3:7], incoming[:, :, 3:7])
    alpha = (t / length)[None, :, None]
    mixed = torch.lerp(prev, incoming, alpha.square() * (3 - 2 * alpha))
    mixed[:, :, 3:7] = torch.nn.functional.normalize(mixed[:, :, 3:7], dim=-1)
    new[:, :length] = mixed
    # Correct stance drift incrementally. A released support must not snap the
    # root back. Bound the accumulated displacement and decay it over 0.4 s.
    old_contact = db.support[current[:, None] + t]
    old_contact[:, 0] = contact
    shared = old_contact & db.support[start[:, None] + t]
    foot_delta = db.foot_xy(new[:, : length + 1]).diff(dim=1)
    drift = (foot_delta * shared[..., None]).sum(2) / shared.sum(
      2, keepdim=True
    ).clamp_min(1)
    correction = self._limit_correction(
      ids, start, (-drift.clamp(-0.012, 0.012)).cumsum(1)
    )
    new[:, 1 : length + 1, :2] += correction
    fade = (
      1 - torch.arange(1, HORIZON - length + 1, device=ids.device) / 20
    ).clamp_min(0)
    new[:, length + 1 :, :2] += correction[:, -1:] * fade[None, :, None]
    # q and -q are the same rotation. Keep adjacent samples in one hemisphere.
    dots = (new[:, 1:, 3:7] * new[:, :-1, 3:7]).sum(-1, keepdim=True)
    new[:, 1:, 3:7] *= torch.where(dots < 0, -1.0, 1.0).cumprod(1)
    self.plan[ids] = new
    self.dq[ids] = torch.gradient(new[:, :, 7:], spacing=DT, dim=1)[0]
    self.dq[ids, 0] = dq
    self.start[ids] = start
    self.cursor[ids] = 0

  @torch.no_grad()
  def step(
    self, pose=None, *, joint_velocity=None, velocity_xy=None, support=None, ids=None
  ):
    prior = self.last_pose
    active = ~self.nav.state.timed_out
    if ids is not None:
      selected = torch.zeros_like(active)
      selected[ids] = True
      active &= selected
    self.cursor += active.long()
    actual = self.pose if pose is None else pose
    self.nav.step(actual[:, :2], heading_of(actual[:, 3:7]), ids)
    # Hold the last pose after timeout until an explicit per-row reset.
    expired = self.ids[active & self.nav.state.timed_out]
    if len(expired):
      self.plan[expired] = actual[expired, None]
      self.dq[expired] = 0
      self.start[expired] = self.frame[expired]
      self.cursor[expired] = 0
    ids = self.ids[self._match_due(active, actual)]
    if len(ids):
      dq = (
        (actual[ids, 7:] - prior[ids, 7:]) / DT
        if joint_velocity is None
        else joint_velocity[ids]
      )
      v = (
        (actual[ids, :2] - prior[ids, :2]) / DT
        if velocity_xy is None
        else velocity_xy[ids]
      )
      self._match(ids, actual[ids], dq, v, None if support is None else support[ids])
    self.last_pose[active] = actual[active]
    return self.pose
