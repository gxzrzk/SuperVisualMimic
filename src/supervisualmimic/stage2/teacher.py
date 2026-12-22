"""Static goal commands, dynamic avoidance only in reference selection."""

from enum import IntEnum

import torch

from supervisualmimic import paths
from supervisualmimic.teacher.controller import ClassroomTeacher, Matcher
from supervisualmimic.teacher.database import (
  DT,
  HORIZON,
  MotionDatabase,
  features,
  rotate,
  trajectory_features,
)
from supervisualmimic.terrain.command import heading_of

from .patrol import STRIDE, Patrol


class State(IntEnum):
  NORMAL = 0
  PREPARE = 1
  AIRBORNE = 2
  RECOVERY = 3


SAFE_DISTANCE = 0.80
GAMMA = 0.32
CHECK_STRIDE = 2  # 40 ms between successive barrier constraints


def barrier(root, other):
  """Check both moving patrols separately, before taking the worst residual.

  root (..., time, xy), other (..., time, patrol, xy). Inside the safety
  radius, require convergence back to safety instead of rejecting all exits.
  """
  d2 = (root[..., None, :] - other).square().sum(-1)
  h = d2 - SAFE_DISTANCE**2
  residual = h[..., 1:, :] - (1 - GAMMA) * h[..., :-1, :]
  return residual.amin((-2, -1)), d2.amin((-2, -1)).sqrt() - SAFE_DISTANCE


def select_candidate(score, tier, allowed, margin, residual, gap):
  """Lexicographic safety, action class, continuity. Minimize violations if trapped."""
  safe = allowed & (margin >= 0) & (residual >= 0)
  level = tier.masked_fill(~safe, 4).amin(1, keepdim=True)
  preferred = safe & (tier == level)
  fallback = (
    1000 * (-margin).clamp_min(0)
    + 100 * (-residual).clamp_min(0)
    + 180 * (-gap).clamp_min(0)
    + score * 0.01
  )
  return torch.where(
    level < 4,
    score.masked_fill(~preferred, torch.inf),
    fallback.masked_fill(~allowed, torch.inf),
  ).argmin(1)


class DodgeMatcher(Matcher):
  def __init__(self, db, planner, cfg, patrol):
    super().__init__(db, planner, cfg)
    self.patrol = patrol
    self.kinds = torch.tensor(
      [
        2 if n.startswith("jump__") else 1 if n.startswith("sidestep__") else 0
        for n in db.names
      ],
      device=db.device,
    )
    clip = db.clip[db.valid]
    tiers = torch.tensor(
      [
        3
        if name.startswith("jump__")
        else 2
        if "backward" in name or name.startswith("sidestep__")
        else 1
        if "slow" in name or "stop" in name
        else 0
        for name in db.names
      ],
      device=db.device,
    )
    self.tiers = tiers[clip]
    self.tiers[db.braking] = 1
    self.tiers[self.kinds[clip] == 2] = 3
    self.tiers[self.kinds[clip] == 1] = 2
    self.walk = (self.tiers == 0).nonzero().flatten()
    self.slow = (self.tiers == 1).nonzero().flatten()
    self.back = ((self.tiers == 2) & (self.kinds[clip] == 0)).nonzero().flatten()
    self.stop = db.braking[self.tiers[db.braking] == 1]
    # Give the matcher real quiet, double-support windows. Near-zero
    # root displacement alone also includes large in-place pivot steps.
    idx = db.valid
    both = db.support.all(1).unfold(0, HORIZON + 1, 1).all(1)[idx]
    energy = db.dq[:, :12].square().sum(1).unfold(0, HORIZON + 1, 1).mean(1)[idx]
    rest = self.stop[both[self.stop]]
    if not len(rest):
      raise ValueError("Stage 2 requires a double-support rest window")
    self.rest = rest[energy[rest].argmin()].view(1)
    self.quiet = both & (energy < 0.12)
    self.waiting = torch.zeros_like(patrol.age, dtype=torch.bool)
    self.pivot = torch.tensor(
      [n.startswith(("turn__idle", "turn__turn_around")) for n in db.names],
      device=db.device,
    )
    angle = db.yaw[idx + HORIZON] - db.yaw[idx]
    self.turn = torch.atan2(angle.sin(), angle.cos())
    self.pivots = (self.pivot[clip] & (self.turn.abs() > 0.45)).nonzero().flatten()
    self.state = torch.zeros_like(db.clip)
    self.cooldown = torch.zeros_like(patrol.age)
    self.cancelled = torch.zeros_like(patrol.age)
    self.takeoffs = torch.zeros_like(patrol.age)
    self.tier = torch.zeros_like(patrol.age)
    self.vertical_speed = torch.zeros_like(patrol.origin[:, 0])
    self.residual = torch.zeros_like(self.vertical_speed)
    # Query distinct directions, not just adjacent frames of one clip.
    self.alternatives = []
    self.takeoff = torch.zeros_like(db.starts)
    self.preview = db.pose.new_zeros(len(patrol.age), cfg.blend, 2)
    for i, name in enumerate(db.names):
      if not int(self.kinds[i]):
        continue
      cols = (clip == i).nonzero().flatten()
      if name.startswith("jump__"):
        start = db.starts[i]
        end = db.ends[start] - HORIZON
        air = (~db.support[start:end].any(1)).nonzero().flatten() + start
        if not len(air):
          raise ValueError(f"Missing flight interval in {name}")
        takeoff = int(air[0])
        self.takeoff[i] = takeoff
        touch = int(air[-1]) + 1
        self.state[start:takeoff] = State.PREPARE
        self.state[takeoff:touch] = State.AIRBORNE
        self.state[touch : touch + 6] = State.RECOVERY
        cols = cols[(db.valid[cols] >= takeoff - 34) & (db.valid[cols] <= takeoff - 10)]
      if len(cols):
        self.alternatives.append(cols)
    self.options = torch.nn.utils.rnn.pad_sequence(
      self.alternatives, batch_first=True, padding_value=-1
    )
    self.late = self.options.gather(
      1, ((self.options >= 0).sum(1) - 1)[:, None]
    ).squeeze(1)
    self.forecast = torch.arange(0, 101, CHECK_STRIDE, device=db.device)
    self.times = self.forecast[: HORIZON // CHECK_STRIDE + 1]
    self.ttc = torch.full_like(patrol.age, 3.0, dtype=torch.float)
    self.unsafe = torch.zeros_like(patrol.age, dtype=torch.bool)
    self.dynamic_margin = torch.zeros_like(self.ttc)

  def choose(self, pose, dq, velocity, feet, support, path, current, *, rows):
    db, p = self.db, self.patrol
    yaw = heading_of(pose[:, 3:7])
    xy = pose[:, :2]
    desired = trajectory_features(path[:, :, :2], path[:, :, 2])
    query = features(pose[:, 7:], dq, rotate(velocity, -yaw), feet, support, desired)
    cost = db.norm[None] - 2 * (query @ db.index.T)
    cost -= self.cfg.switch_cost * (db.valid[None] == current[:, None])
    future = p.routes.pose(
      p.route[rows, None], p.phase[rows, None] + STRIDE * self.forecast[None, :, None]
    )[0]
    # The extrapolated path is for encounter telemetry only.
    samples = torch.cat((torch.zeros_like(path[:, :1, :2]), path[:, :, :2]), 1)
    k = (self.forecast // 15).clamp_max(3)
    projected = torch.lerp(
      samples[:, k], samples[:, k + 1], (self.forecast / 15 - k)[None, :, None]
    )
    world = xy[:, None] + rotate(projected, yaw[:, None])
    close = (world[:, :, None] - future).norm(dim=-1).amin(-1) < 0.97
    ttc = torch.where(close, self.forecast * 0.02, 3.0).amin(-1)
    self.ttc[rows] = ttc

    def shortlist(pool, count):
      return pool[cost[:, pool].topk(min(count, len(pool)), largest=False).indices]

    walk = shortlist(self.walk, self.cfg.candidates)
    pivots = shortlist(self.pivots, 5)
    rest = self.rest.expand(len(rows), 1)
    slow = shortlist(self.slow, 5)
    stop = shortlist(self.stop, 3)
    back = shortlist(self.back, 4)
    # Include alternatives with distinct displacement rather than many
    # nearly identical neighbouring frames at one speed.
    opt = self.options
    options = cost[:, opt].masked_fill(opt < 0, torch.inf)
    index = options.argmin(-1)
    extra = opt[torch.arange(len(opt), device=xy.device), index]
    # Look further into each side-step or jump as well, so a late hazard
    # has a candidate with less delay before the displacement starts.
    extra = torch.cat([extra, self.late.expand(len(rows), -1)], 1)
    keep = torch.searchsorted(db.valid, current).clamp_max(len(db.valid) - 1)
    cols = torch.cat((walk, slow, stop, back, extra, pivots, rest, keep[:, None]), 1)
    ids = db.valid[cols]
    score = cost.gather(1, cols)
    allowed = torch.ones_like(ids, dtype=torch.bool)
    allowed[:, -1] = ids[:, -1] == current
    tier = self.tiers[cols]
    continuing = ids == current[:, None]
    # A pivot with the requested turn direction is normal locomotion even
    # if it covers less than the braking distance. Preserve its swing phase.
    target = path[:, -1, 2]
    turning = (target.abs() > 0.55) & (path[:, 0, :2].norm(dim=-1) < 0.14)
    pivot = self.pivot[db.clip[ids]]
    aligned = pivot & (self.turn[cols] * target[:, None] > 0.15)
    tier.masked_fill_(turning[:, None] & aligned, 0)
    score -= 0.8 * (turning[:, None] & aligned)
    score -= 1.1 * (continuing & pivot & aligned)
    # Heading can wrap between +/-pi when the goal is directly behind.
    # Finish the safe pivot instead of switching feet on each sign flip.
    finishing = (
      continuing
      & pivot
      & (self.turn[cols].abs() > 0.35)
      & (target.abs()[:, None] > 1.5)
    )
    tier.masked_fill_(finishing, 0)
    score -= 5.0 * finishing
    # Prefer candidates entering on the same stance foot and near the
    # current leg pose. Never override collision filtering with continuity.
    focus = (turning | (ttc <= 1.2) | (velocity.norm(dim=-1) < 0.45))[:, None]
    score += focus * 0.45 * (db.support[ids] != support[:, None]).float().sum(-1)
    score += focus * 0.35 * (db.pose[ids, 7:19] - pose[:, None, 7:19]).square().sum(-1)
    score += focus * 0.004 * (db.dq[ids, :12] - dq[:, None, :12]).square().sum(-1)
    state = self.state[current]
    preparing = state == State.PREPARE
    locked = (state == State.AIRBORNE) | (state == State.RECOVERY)
    # If all patrols are leaving a stationary robot safely, do not initiate
    # a jump just because the robot is still inside the preferred buffer.
    wait, _ = barrier(xy[:, None, :], future[:, : len(self.times)])
    distances = (future[:, : len(self.times)] - xy[:, None, None]).norm(dim=-1)
    approaching = (
      (distances.amin(1) < distances[:, 0] - 0.03) & (distances.amin(1) < 0.96)
    ).any(1)
    urgent = distances[:, :13].amin((1, 2)) < SAFE_DISTANCE
    jump_ok = approaching & (wait < 0) & ((self.cooldown[rows] == 0) | urgent)
    allowed &= (tier != 3) | (jump_ok[:, None] & ~preparing[:, None]) | continuing
    # A finished jump cannot be selected as a new jump via its padded tail.
    allowed &= ~((tier == 3) & continuing & (state[:, None] == State.NORMAL))
    can_cancel = support.any(1) & (self.vertical_speed[rows] < 0.45)
    locked |= preparing & ~can_cancel
    allowed &= ~locked[:, None] | continuing
    margin = self.clearance(xy, yaw, ids)
    idx = ids[..., None] + self.times
    theta = yaw[:, None] - db.yaw[ids]
    root = xy[:, None, None] + rotate(
      db.pose[idx, :2] - db.pose[ids, :2][:, :, None], theta[..., None]
    )
    # Test the same smooth blend used when switching clips.
    blend = self.cfg.blend
    early = self.times[: (blend + CHECK_STRIDE - 1) // CHECK_STRIDE]
    alpha = (early / blend)[None, None, :, None]
    first = root[:, :, : len(early)]
    first.copy_(
      torch.lerp(
        self.preview[rows, None, ::CHECK_STRIDE],
        first,
        alpha.square() * (3 - 2 * alpha),
      )
    )
    root[:, :, 0] = xy[:, None]
    residual, dynamic = barrier(root, future[:, None, : len(self.times)])
    # While the patrol closes in, cancel only for a feasible replacement.
    # Once it leaves, discard the jump if grounded and allow the usual
    # least-violation fallback if no ground motion satisfies all constraints.
    replacement = (tier < 3) & allowed & (margin >= 0) & (residual >= 0)
    allowed &= ~(preparing & approaching & ~replacement.any(1))[:, None] | continuing
    allowed &= ~(preparing & ~approaching & can_cancel)[:, None] | ~continuing
    score += (
      80 * (0.09 - margin).clamp_min(0).square()
      + 30 * (0.14 - dynamic).clamp_min(0).square()
    )
    # When the patrol blocks travel, let a settled stance finish before
    # stepping again. A newly unsafe hold always loses to a safe exit.
    quiet = self.quiet[cols]
    blocked = (ttc <= 1.2) & (wait >= 0)
    settled = (velocity.norm(dim=-1) < 0.35) & support.all(1)
    resting = blocked & (settled | self.waiting[rows])
    hold = quiet & resting[:, None]
    tier.masked_fill_(hold, 0)
    score -= (8.0 + 4.0 * continuing) * hold
    score += 2.0 * (quiet & ~resting[:, None] & (target.abs()[:, None] > 0.45))
    # Do not replay the beginning of a step on each 200 ms lookup.
    # Keep rewinds available only when all other motions would be unsafe.
    rewind = (
      (ids < current[:, None])
      & (ids > current[:, None] - 32)
      & (db.clip[ids] == db.clip[current, None])
    )
    rewind &= ~quiet & (tier < 3)
    feasible = allowed & (margin >= 0) & (residual >= 0)
    allowed &= ~rewind | ~(feasible & ~rewind & (tier < 3)).any(1, keepdim=True)
    best = select_candidate(score, tier, allowed, margin, residual, dynamic)
    pair = (torch.arange(len(best), device=xy.device), best)
    self.waiting[rows] = hold[pair]
    self.tier[rows] = tier[pair]
    self.residual[rows] = residual[pair]
    self.dynamic_margin[rows] = dynamic[pair]
    self.unsafe[rows] = (margin[pair] < 0) | (residual[pair] < 0) | (dynamic[pair] < 0)
    return ids[pair], margin[pair]


class DodgeTeacher(ClassroomTeacher):
  def __init__(self, num_envs, *, device="cpu", seed=42, cfg=None):
    db = MotionDatabase(
      paths.data_dir() / "dodge_new/train", device, pad_jumps=True, smooth_legs=True
    )
    walk = db.valid[
      torch.tensor([p.parent.name == "walk" for p in db.files], device=device)[
        db.clip[db.valid]
      ]
    ]
    cost = (
      db.velocity.square().sum(-1) + 0.01 * db.dq.square().sum(-1) + ~db.support.all(-1)
    )
    db.idle = int(walk[cost[walk].argmin()])
    super().__init__(num_envs, db=db, seed=seed, cfg=cfg)
    self.patrol = Patrol(num_envs, device, seed)
    self.matcher = DodgeMatcher(db, self.nav.planner, self.cfg, self.patrol)

  def _reset_scene(self, ids, xy):
    self.patrol.reset(ids, xy)
    m = self.matcher
    m.waiting[ids] = False
    m.cooldown[ids] = 0
    m.cancelled[ids] = 0
    m.takeoffs[ids] = 0
    m.vertical_speed[ids] = 0

  @property
  def state(self):
    return self.matcher.state[self.frame]

  def _match_due(self, active, actual):
    m = self.matcher
    state = self.state
    m.vertical_speed[active] = (actual[active, 2] - self.last_pose[active, 2]) / DT
    before = m.state[(self.frame - 1).clamp_min(0)]
    m.takeoffs += (
      active & (state == State.AIRBORNE) & (before == State.PREPARE)
    ).long()
    recovered = (state == State.NORMAL) & (before == State.RECOVERY)
    m.cooldown[active] = (m.cooldown[active] - 1).clamp_min(0)
    m.cooldown[active & recovered] = 25
    # Evaluate the actual blended plan every tick. Match at 10 Hz on a
    # conflict, 50 Hz during preparation, and 5 Hz in normal conditions.
    times = m.times[: (HORIZON - self.cfg.interval) // CHECK_STRIDE + 1]
    root = self.plan[self.ids[:, None], self.cursor[:, None] + times, :2]
    root[:, 0] = actual[:, :2]
    p = self.patrol
    other = p.routes.pose(
      p.route[:, None], p.phase[:, None] + STRIDE * times[None, :, None]
    )[0]
    risk, _ = barrier(root, other)
    early = (state == State.NORMAL) & (risk < 0) & (self.cursor >= 5)
    return active & (
      (self.cursor >= self.cfg.interval) | early | recovered | (state == State.PREPARE)
    )

  def _match(self, ids, pose, dq, velocity, support):
    offsets = torch.arange(self.cfg.blend, device=ids.device)
    self.matcher.preview[ids] = self.plan[
      ids[:, None], self.cursor[ids, None] + offsets, :2
    ]
    super()._match(ids, pose, dq, velocity, support)

  def _commit_plan(self, ids, pose, dq, contact, current, start):
    m = self.matcher
    cancel = (m.state[current] == State.PREPARE) & (start != current)
    m.cancelled[ids] += cancel.long()
    # Rechecking a continuing jump must not restart its cross-fade.
    update = (
      (self.cursor[ids] == 0)
      | (self.cursor[ids] >= self.cfg.interval)
      | (current != start)
    )
    if update.any():
      super()._commit_plan(
        ids[update],
        pose[update],
        dq[update],
        contact[update],
        current[update],
        start[update],
      )

  @property
  def kind(self):
    return self.matcher.kinds[self.db.clip[self.frame]]

  def step(self, pose=None, *, ids=None, **kwargs):
    rows = self.ids if ids is None else ids
    self.patrol.age[rows] += (~self.nav.state.timed_out[rows]).long()
    return super().step(pose, ids=ids, **kwargs)
