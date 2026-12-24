"""Static goal commands, dynamic avoidance only in reference selection."""

from enum import IntEnum

import torch

from supervisualmimic import paths
from supervisualmimic.teacher.controller import ClassroomTeacher, MatchCfg, Matcher
from supervisualmimic.teacher.database import (
  DT,
  HORIZON,
  MotionDatabase,
  features,
  rotate,
  trajectory_features,
)
from supervisualmimic.terrain.command import heading_of

from .clearance import BUFFER, BodyClearance
from .patrol import SPEED, Patrol


class State(IntEnum):
  NORMAL = 0
  PREPARE = 1
  AIRBORNE = 2
  RECOVERY = 3


SAFE_DISTANCE = 0.80
COMFORT_DISTANCE = 1.20
COMFORT_RELEASE = 1.35
MIN_NUDGE_DISTANCE = 0.18
MAX_NUDGE_DISTANCE = 0.36
NUDGE_STEPS = 20
# Raw clip travel excludes the entry, mid-step and stop blends. Allow up
# to 4 cm of support correction per blend when shortlisting these clips.
NUDGE_BLEND_ALLOWANCE = 3 * 0.04
GAMMA = 0.32
CHECK_STRIDE = 2  # 40 ms between successive barrier constraints


def barrier(root, other):
  """Check moving patrols separately, before taking the worst residual.

  root (..., time, xy), other (..., time, patrol, xy). Inside the safety
  radius, require convergence back to safety instead of rejecting all exits.
  """
  d2 = (root[..., None, :] - other).square().sum(-1)
  h = d2 - SAFE_DISTANCE**2
  residual = h[..., 1:, :] - (1 - GAMMA) * h[..., :-1, :]
  return residual.amin((-2, -1)), d2.amin((-2, -1)).sqrt() - SAFE_DISTANCE


def turn_priority(gap, overlap, urgent):
  """Risk of continuing the nominal motion. Gap already excludes BUFFER."""
  depth = (-gap - BUFFER).relu()
  medium = (depth > 0.03) | (overlap > 0.15)
  severe = (depth > 0.10) | (overlap > 0.40) | (urgent & medium)
  return torch.where(severe, 3, torch.where(medium, 2, 1))


def select_candidate(score, tier, allowed, margin, residual, gap, overlap=None):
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
  if overlap is not None:
    fallback += 20 * overlap
  return torch.where(
    level < 4,
    score.masked_fill(~preferred, torch.inf),
    fallback.masked_fill(~allowed, torch.inf),
  ).argmin(1)


def nudge_windows(db, kinds, turns):
  """Reserve short steps in eight directions ending on two planted feet."""
  idx = db.valid
  end = idx + NUDGE_STEPS
  offset = rotate(db.pose[end, :2] - db.pose[idx, :2], -db.yaw[idx])
  angle = db.yaw[end] - db.yaw[idx]
  length = offset.norm(dim=-1)
  minimum = MIN_NUDGE_DISTANCE + 0.003
  eligible = (
    (kinds[db.clip[idx]] != 2)
    & ~turns[db.clip[idx]]
    # Leave room for the supporting foot to pull the root back during blending.
    & (length >= minimum)
    & (length <= MAX_NUDGE_DISTANCE - NUDGE_BLEND_ALLOWANCE)
    & db.support[end].all(1)
    & db.support[idx].any(1)
    & (angle.cos() > 0.97)
    & (end + HORIZON <= db.ends[idx])
  )
  directions = torch.arange(8, device=db.device) * (torch.pi / 4)
  unit = torch.stack((directions.cos(), directions.sin()), 1)
  lengths = offset.new_tensor([minimum, MAX_NUDGE_DISTANCE - NUDGE_BLEND_ALLOWANCE])
  targets = (unit[:, None] * lengths[:, None]).flatten(0, 1)
  cost = (offset[:, None] - targets).norm(dim=-1)
  cost += 0.015 * db.velocity[end].norm(dim=-1, keepdim=True)
  return cost.masked_fill(~eligible[:, None], torch.inf).argmin(0).unique()


def comfort_choice(
  best,
  root,
  patrol,
  distances,
  safe,
  quiet,
  continuing,
  slots,
  current,
  end,
  can_start,
  score,
):
  """Take one short step, then wait until all patrols clear the release radius.

  end is a database frame during the step, zero while holding, -1 when inactive.
  Only override an already feasible selection with another safe candidate.
  """
  nearest = distances.amin((1, 2))
  closing = (
    (distances.amin(1) < distances[:, 0] - 0.03)
    & (distances.amin(1) < COMFORT_DISTANCE)
  ).any(1)
  enter = (end < 0) & can_start & closing
  # Release once the nearby patrols are clear and moving away. A second
  # pass farther in the future must not keep a settled robot waiting forever.
  clear = (distances[:, 0].amin(1) >= COMFORT_RELEASE) & (
    distances[:, 1:6].amin((1, 2)) >= distances[:, 0].amin(1)
  )
  active = (end >= 0) & ~clear & (nearest < COMFORT_RELEASE)
  # Stop at the selected double-support frame. Evaluate that position for
  # the remainder of the horizon, including any second patrol.
  n = NUDGE_STEPS // CHECK_STRIDE
  motion = root[:, slots, : n + 1]
  gap = (motion[..., None, :] - patrol[:, None, : n + 1]).norm(dim=-1).amin((2, 3))
  later = (motion[:, :, -1:, None, :] - patrol[:, None, n:]).norm(dim=-1).amin((2, 3))
  gain = torch.minimum(gap, later) - nearest[:, None]
  shift = motion - motion[:, :, :1]
  travel = shift.norm(dim=-1).amax(-1)
  target = (COMFORT_DISTANCE - nearest).clamp(MIN_NUDGE_DISTANCE, MAX_NUDGE_DISTANCE)[
    :, None
  ]
  # Leave room for stance correction and forward motion during the stop blend.
  # Distance gain rewards motion away from the passing lane. Cap the benefit
  # at the comfort radius and penalize excess or tangential displacement.
  cost = 3 * (target - gain).relu() + (travel - target).abs() + 0.01 * score[:, slots]
  valid = (
    safe[:, slots]
    & (gain > 0.01)
    & (travel <= MAX_NUDGE_DISTANCE - NUDGE_BLEND_ALLOWANCE)
  )
  valid &= shift[:, :, -1].norm(dim=-1) >= MIN_NUDGE_DISTANCE
  start = enter & valid.any(1)
  pick = cost.masked_fill(~valid, torch.inf).argmin(1) + slots.start
  # Complete a safe step even if the forecast crosses a distance threshold.
  keep = (current < end) & (safe & continuing).any(1)
  rest = safe & quiet
  hold = (
    active
    & ~keep
    & rest.any(1)
    & ((nearest >= SAFE_DISTANCE) | quiet.gather(1, best[:, None]).squeeze(1))
  )
  best = torch.where(start, pick, best)
  best = torch.where(keep, (safe & continuing).long().argmax(1), best)
  best = torch.where(hold, score.masked_fill(~rest, torch.inf).argmin(1), best)
  return best, start, keep, hold


class DodgeMatcher(Matcher):
  def __init__(self, db, planner, cfg, patrol, *, body=None):
    super().__init__(db, planner, cfg)
    self.patrol = patrol
    self.body = BodyClearance(db) if body is None else body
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
    # Keep normal navigation on its original candidate set. New clips enter
    # through the short-step search and the post-step stance only.
    legacy = torch.tensor(["_v2_" not in n for n in db.names], device=db.device)[clip]
    self.walk = (legacy & (self.tiers == 0)).nonzero().flatten()
    self.slow = (legacy & (self.tiers == 1)).nonzero().flatten()
    self.back = ((self.tiers == 2) & (self.kinds[clip] == 0)).nonzero().flatten()
    self.stop = db.braking[legacy[db.braking] & (self.tiers[db.braking] == 1)]
    # Give the matcher real quiet, double-support windows. Near-zero
    # root displacement alone also includes large in-place pivot steps.
    idx = db.valid
    both = db.support.all(1).unfold(0, HORIZON + 1, 1).all(1)[idx]
    energy = db.dq[:, :12].square().sum(1).unfold(0, HORIZON + 1, 1).mean(1)[idx]
    rest = self.stop[both[self.stop]]
    if not len(rest):
      raise ValueError("Stage 2 requires a double-support rest window")
    self.rest = rest[energy[rest].argmin()].view(1)
    idle_clip = torch.tensor(
      [n.startswith("walk__idle_v2_") for n in db.names], device=db.device
    )
    self.idle = (idle_clip[clip] & both & (energy < 0.12)).nonzero().flatten()[:1]
    if not len(self.idle):
      self.idle = self.rest
    self.quiet = both & (energy < 0.12)
    self.waiting = torch.zeros_like(patrol.age, dtype=torch.bool)
    self.pivot = torch.tensor(
      [n.startswith(("turn__idle", "turn__turn_around")) for n in db.names],
      device=db.device,
    )
    angle = db.yaw[idx + HORIZON] - db.yaw[idx]
    self.turn = torch.atan2(angle.sin(), angle.cos())
    self.pivots = (
      (legacy & self.pivot[clip] & (self.turn.abs() > 0.45)).nonzero().flatten()
    )
    self.state = torch.zeros_like(db.clip)
    # Ground turns share AIRBORNE for reporting, not the jump flight lock.
    self.turn_clip = torch.tensor(
      [n.startswith(("turn__", "sidestep__turn")) for n in db.names], device=db.device
    )
    self.steps = nudge_windows(db, self.kinds, self.turn_clip)
    self.nudge_end = torch.full_like(patrol.age, -1)
    self.state[self.turn_clip[db.clip]] = State.AIRBORNE
    # Rest windows can come from the still tail of a turn-around clip.
    self.state[idx[self.quiet]] = State.NORMAL
    # Reserve entries in both directions independently of requested heading.
    # Sample short and large pivots and keep the moving arc clips available.
    distance = (db.pose[idx + HORIZON, :2] - db.pose[idx, :2]).norm(dim=-1)
    turns = []
    for i, name in enumerate(db.names):
      if "_v2_" in name or not name.startswith("turn__"):
        continue
      pool = (clip == i).nonzero().flatten()
      if not len(pool):
        continue
      angles = self.turn[pool].abs()
      if name.startswith(("turn__idle", "turn__turn_around")):
        for angle_target in (0.65, 1.57):
          turns.append(pool[((angles - angle_target).abs() + distance[pool]).argmin()])
      else:
        turns.append(pool[angles.argmax()])
    self.dodge_turns = torch.stack(turns)
    self.holds = rest[energy[rest].argsort()[1:3]]
    self.cooldown = torch.zeros_like(patrol.age)
    self.cancelled = torch.zeros_like(patrol.age)
    self.takeoffs = torch.zeros_like(patrol.age)
    self.tier = torch.zeros_like(patrol.age)
    self.vertical_speed = torch.zeros_like(patrol.origin[:, 0])
    self.residual = torch.zeros_like(self.vertical_speed)
    # Query distinct directions, not just adjacent frames of one clip.
    self.alternatives = []
    self.takeoff = torch.zeros_like(db.starts)
    self.preview = db.pose.new_zeros(len(patrol.age), cfg.blend, 36)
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
    future, patrol_yaw = p.routes.pose(
      p.route[rows, None], p.phase[rows, None] + p.stride * self.forecast[None, :, None]
    )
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
    rest = torch.where(self.nudge_end[rows, None] >= 0, self.idle, self.rest)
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
    turns = self.dodge_turns.expand(len(rows), -1)
    holds = self.holds.expand(len(rows), -1)
    steps = self.steps.expand(len(rows), -1)
    cols = torch.cat(
      (walk, slow, stop, back, extra, pivots, steps, turns, holds, rest, keep[:, None]),
      1,
    )
    step = torch.zeros_like(cols, dtype=torch.bool)
    offset = turns.size(1) + holds.size(1) + 2
    slots = slice(cols.size(1) - offset - steps.size(1), cols.size(1) - offset)
    step[:, slots] = True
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
    # Compare the advancing legs halfway through the cross-fade. Two
    # similar starting poses may lead into opposite swing phases.
    mid = self.cfg.blend // 2
    incoming = db.pose[ids + mid, 7:19]
    outgoing = self.preview[rows, None, mid, 7:19]
    phase = db.support[ids + mid] != db.support[current[:, None] + mid]
    score += 0.6 * (incoming - outgoing).square().sum(-1)
    score += 0.45 * phase.float().sum(-1)
    state = self.state[current]
    preparing = state == State.PREPARE
    in_turn = (state == State.AIRBORNE) & self.turn_clip[db.clip[current]]
    jump = self.kinds[db.clip[ids]] == 2
    locked = ((state == State.AIRBORNE) & ~in_turn) | (state == State.RECOVERY)
    # If all patrols are leaving a stationary robot safely, do not initiate
    # a jump just because the robot is still inside the preferred buffer.
    distances = (future[:, : len(self.times)] - xy[:, None, None]).norm(dim=-1)
    approaching = (
      (distances.amin(1) < distances[:, 0] - 0.03) & (distances.amin(1) < 0.96)
    ).any(1)
    urgent = distances[:, :13].amin((1, 2)) < SAFE_DISTANCE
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
        self.preview[rows, None, ::CHECK_STRIDE, :2],
        first,
        alpha.square() * (3 - 2 * alpha),
      )
    )
    root[:, :, 0] = xy[:, None]
    preview = self.preview[rows, ::CHECK_STRIDE].clone()
    preview[:, 0] = pose
    old = self.body.probes(preview.flatten(0, 1)).unflatten(0, preview.shape[:2])
    residual, dynamic, overlap, first_hit = self.body.evaluate(
      root,
      idx,
      theta,
      old,
      (alpha.square() * (3 - 2 * alpha)).flatten(),
      future[:, : len(self.times)],
      patrol_yaw[:, : len(self.times)],
      GAMMA,
    )
    # The penultimate candidate is an actual quiet double-support window.
    wait = residual[:, -2]
    jump_ok = approaching & (wait < 0) & ((self.cooldown[rows] == 0) | urgent)
    allowed &= ~jump | (jump_ok[:, None] & ~preparing[:, None]) | continuing
    allowed &= ~(jump & continuing & (state[:, None] == State.NORMAL))

    # Compare continuing along the desired path with stopping. If both are
    # threatened, let the safer one determine how invasive the escape must be.
    walk_gap = dynamic[:, 0]
    threatened = (ttc <= 1.2) | approaching | (residual[:, 0] < 0)
    danger = turn_priority(
      torch.maximum(walk_gap, dynamic[:, -2]),
      torch.minimum(overlap[:, 0], overlap[:, -2]),
      (first_hit[:, 0].maximum(first_hit[:, -2]) * CHECK_STRIDE * DT <= 0.48),
    )
    angle = self.turn[cols].abs()
    turn = self.turn_clip[db.clip[ids]] & ~self.quiet[cols]
    dodge = turn & threatened[:, None] & ~(turning[:, None] & aligned)
    # A sweeping turn needs the same space as a side step. Never let a
    # reclassified tier-3 turn acquire jump entry or cancellation restrictions.
    travel = (root[:, :, -1] - xy[:, None]).norm(dim=-1)
    moving = (travel > 0.20) | (self.kinds[db.clip[ids]] == 1)
    turn_tier = torch.maximum(danger[:, None], 1 + moving.long())
    tier = torch.where(dodge, turn_tier, tier)
    # The extra entries are for avoidance only. Ordinary navigation retains
    # its own pivot pool and normal matching when there is no encounter.
    allowed[:, -(turns.size(1) + holds.size(1) + 2) : -2] &= threatened[:, None]
    # Prefer the smallest effective rotation. Maintain a safe ongoing turn
    # while the patrol closes, but permit any safer replacement at recheck.
    goal = xy + rotate(path[:, -1, :2], yaw)
    progress = (root[:, :, -1] - goal[:, None]).norm(dim=-1)
    score += dodge * (0.65 * angle + 0.5 * travel + 0.35 * progress)
    score -= 5.0 * (dodge & continuing & in_turn[:, None] & (angle > 0.2))
    score -= 3.0 * (dodge & ~moving & (danger[:, None] == 1) & (wait[:, None] < 0))
    score += 2.0 * (dodge & (danger[:, None] == 3))

    # While the patrol closes in, cancel only for a feasible replacement.
    # Once it leaves, discard the jump if grounded and allow the usual
    # least-violation fallback if no ground motion satisfies all constraints.
    replacement = ~jump & ~step & allowed & (margin >= 0) & (residual >= 0)
    allowed &= ~(preparing & approaching & ~replacement.any(1))[:, None] | continuing
    allowed &= ~(preparing & ~approaching & can_cancel)[:, None] | ~continuing
    score += (
      80 * (0.09 - margin).clamp_min(0).square()
      + 30 * (0.14 - dynamic).clamp_min(0).square()
    )
    # When the patrol blocks travel, let a settled stance finish before
    # stepping again. A newly unsafe hold always loses to a safe exit.
    quiet = self.quiet[cols]
    # After a ground turn, preserve facing until all lanes have cleared.
    # Hysteresis uses the existing waiting flag, no extra controller state.
    nearby = distances[:, 0].amin(1) < 0.96
    hold_side = (in_turn | self.waiting[rows]) & (nearby | approaching)
    # TTC can remain zero after passing. Release a held pose once both
    # patrols are clear and receding (or distant). The entire exit motion
    # must still pass the same body and furniture tests.
    opening = (distances[:, 1:].amin(1) > distances[:, 0]) | (distances.amin(1) > 1.2)
    passed = self.waiting[rows] & opening.all(1) & (distances[:, 0].amin(1) > 0.72)
    blocked = ((ttc <= 1.2) | hold_side) & (wait >= 0) & ~passed
    settled = (velocity.norm(dim=-1) < 0.35) & support.all(1)
    resting = blocked & (settled | self.waiting[rows] | (in_turn & nearby))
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
    rewind &= ~quiet & ~jump
    feasible = allowed & (margin >= 0) & (residual >= 0)
    allowed &= ~rewind | ~(feasible & ~rewind & ~jump & ~step).any(1, keepdim=True)
    best = select_candidate(
      score, tier, allowed & ~step, margin, residual, dynamic, overlap
    )
    safe = allowed & feasible & (dynamic >= 0)
    can_start = settled | self.waiting[rows] | quiet.gather(1, best[:, None]).squeeze(1)
    can_start &= ~locked & ~preparing & safe[:, -2]
    best, start, keep_step, after = comfort_choice(
      best,
      root,
      future[:, : len(self.times)],
      distances,
      safe,
      quiet & ~step,
      continuing & ~step,
      slots,
      current,
      self.nudge_end[rows],
      can_start,
      score,
    )
    pair = (torch.arange(len(best), device=xy.device), best)
    self.nudge_end[rows] = torch.where(
      start,
      ids[pair] + NUDGE_STEPS,
      torch.where(keep_step, self.nudge_end[rows], torch.where(after, 0, -1)),
    )
    self.waiting[rows] = (hold[pair] | after) & ~(start | keep_step)
    self.tier[rows] = tier[pair]
    self.residual[rows] = residual[pair]
    self.dynamic_margin[rows] = dynamic[pair]
    self.unsafe[rows] = (margin[pair] < 0) | (residual[pair] < 0) | (dynamic[pair] < 0)
    return ids[pair], margin[pair]


class DodgeTeacher(ClassroomTeacher):
  def __init__(
    self,
    num_envs,
    *,
    device="cpu",
    seed=42,
    cfg=None,
    source=None,
    patrol_count=None,
    patrol_speed=SPEED,
  ):
    if source is not None:
      # Reuse only immutable motion data and FK tables. The matcher, plans,
      # navigator and patrol clocks must be private to the imagined batch.
      super().__init__(num_envs, db=source.db, seed=seed, cfg=source.cfg)
      self.patrol = Patrol(
        num_envs,
        source.db.device,
        seed,
        count=source.patrol.route.shape[1],
        speed=source.patrol.routes.speed,
      )
      self.matcher = DodgeMatcher(
        self.db, self.nav.planner, self.cfg, self.patrol, body=source.matcher.body
      )
      return
    db = MotionDatabase(
      paths.data_dir() / "dodge_v2/train", device, pad_jumps=True, smooth_legs=True
    )
    # Preserve the original reset pose across library expansions.
    walk = db.valid[
      torch.tensor(
        [p.parent.name == "walk" and "_v2_" not in p.stem for p in db.files],
        device=device,
      )[db.clip[db.valid]]
    ]
    cost = (
      db.velocity.square().sum(-1) + 0.01 * db.dq.square().sum(-1) + ~db.support.all(-1)
    )
    db.idle = int(walk[cost[walk].argmin()])
    # Amortize the sparse body check across environments on the GPU.
    if cfg is None:
      cfg = MatchCfg(
        blend=10, switch_cost=0.9, chunk=512 if db.device.type == "cuda" else 128
      )
    super().__init__(num_envs, db=db, seed=seed, cfg=cfg)
    self.patrol = Patrol(num_envs, device, seed, count=patrol_count, speed=patrol_speed)
    self.matcher = DodgeMatcher(db, self.nav.planner, self.cfg, self.patrol)

  def _reset_scene(self, ids, xy):
    self.patrol.reset(ids, xy)
    m = self.matcher
    m.waiting[ids] = False
    m.nudge_end[ids] = -1
    m.cooldown[ids] = 0
    m.cancelled[ids] = 0
    m.takeoffs[ids] = 0
    m.vertical_speed[ids] = 0

  @property
  def state(self):
    # A quiet window may advance into a turn clip's padded tail.
    return self.matcher.state[self.frame].masked_fill(
      self.matcher.waiting, State.NORMAL
    )

  def _match_due(self, active, actual):
    m = self.matcher
    state = self.state
    m.vertical_speed[active] = (actual[active, 2] - self.last_pose[active, 2]) / DT
    before = m.state[(self.frame - 1).clamp_min(0)]
    m.takeoffs += (
      active & (self.kind == 2) & (state == State.AIRBORNE) & (before == State.PREPARE)
    ).long()
    recovered = (self.kind == 2) & (state == State.NORMAL) & (before == State.RECOVERY)
    m.cooldown[active] = (m.cooldown[active] - 1).clamp_min(0)
    m.cooldown[active & recovered] = 25
    # Evaluate the actual blended plan every tick. Match at 10 Hz on a
    # conflict, 50 Hz during preparation, and 5 Hz in normal conditions.
    times = m.times[: (HORIZON - self.cfg.interval) // CHECK_STRIDE + 1]
    root = self.plan[self.ids[:, None], self.cursor[:, None] + times, :2]
    root[:, 0] = actual[:, :2]
    p = self.patrol
    other = p.routes.pose(
      p.route[:, None], p.phase[:, None] + p.stride * times[None, :, None]
    )[0]
    risk, _ = barrier(root, other)
    ground = (state == State.NORMAL) | m.turn_clip[self.db.clip[self.frame]]
    early = ground & (risk < 0) & (self.cursor >= 5)
    landed = (m.nudge_end > 0) & (self.frame >= m.nudge_end)
    return active & (
      (self.cursor >= self.cfg.interval)
      | early
      | recovered
      | landed
      | (state == State.PREPARE)
    )

  def _match(self, ids, pose, dq, velocity, support):
    offsets = torch.arange(self.cfg.blend, device=ids.device)
    self.matcher.preview[ids] = self.plan[
      ids[:, None], self.cursor[ids, None] + offsets
    ]
    super()._match(ids, pose, dq, velocity, support)

  def _limit_correction(self, ids, start, correction):
    # Spend at most half the remaining stride margin on each of the two
    # blends. Bound the vector norm so the limit is independent of heading.
    end = self.matcher.nudge_end[ids]
    origin = (end - NUDGE_STEPS).clamp_min(0)
    stride = (self.db.pose[end.clamp_min(0), :2] - self.db.pose[origin, :2]).norm(
      dim=-1
    )
    budget = ((stride - MIN_NUDGE_DISTANCE).relu() / 2)[:, None, None]
    correction = super()._limit_correction(ids, start, correction)
    scale = (budget / correction.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_max(
      1
    )
    return torch.where((end > start)[:, None, None], correction * scale, correction)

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
