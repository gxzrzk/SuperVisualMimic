"""Failure-directed imagination starts from ordinary simulator trajectories."""

from fractions import Fraction

import torch


def failure_kind(env):
  """Terminal events only. Stage 2 reserves key 2 for replay-only deviations."""
  m = env.termination_manager
  kind = torch.ones_like(m.terminated, dtype=torch.long)
  if "patrol_collision" in env.cfg.terminations:
    # Stage 2 excludes outside-only resets from priority sampling.
    kind.zero_()
    for name in ("anchor_pos", "anchor_ori", "anchor_far"):
      if name in env.cfg.terminations:
        kind.masked_fill_(m.get_term(name), 1)
  elif "outside" in env.cfg.terminations:
    kind.masked_fill_(m.get_term("outside"), 2)
  for i, name in enumerate(("classroom_collision", "patrol_collision"), 3):
    if name in env.cfg.terminations:
      kind.masked_fill_(m.get_term(name), i)
  return kind * (m.terminated & ~m.time_outs)


class FailureReplay:
  """One recent event per simulator row. Absolute indices expire on overwrite.

  Keep a second, group-stratified reservoir of complete starts independent of
  the ring. Only policy batches visit this sampler, never dynamics minibatches.
  """

  def __init__(self, replay, groups, horizon, iterations, version=3, capacity=4096):
    self.replay, self.groups, self.h = replay, groups, horizon
    self.iterations, self.version = iterations, version
    self.device = replay.device
    self.width = replay.num_envs // groups
    self.step = 0
    self.rows = torch.arange(replay.num_envs, device=self.device)
    self.group = self.rows // self.width
    self.event = torch.full_like(self.rows, -1)
    self.begin = torch.zeros_like(self.rows)
    self.first = self.begin.clone()
    self.zone = self.group * 25
    self.event_key = self.zone * 5
    # Estimate survival per 2 m approach cell, pooling event types.
    self.wins = torch.zeros(groups * 25, device=self.device)
    self.trials = torch.zeros_like(self.wins)
    self.capacity = capacity // groups if version >= 2 else 0
    self.archive = None
    self.seen = torch.zeros(groups, dtype=torch.long, device=self.device)
    self.stats = {}
    self.recent_dynamic_max_ratio = None

  @property
  def ramp(self):
    return min(1.0, max(0.0, (self.step / self.iterations - 0.05) / 0.15))

  def approach(self, xy):
    # Freeze the approach location for one horizon, including the failing step.
    cell = ((xy + 5) / 2).floor().long().clamp(0, 4)
    zone = self.group * 25 + cell[:, 0] * 5 + cell[:, 1]
    self.zone.copy_(
      torch.where((self.step - self.begin) % self.h == 0, zone, self.zone)
    )

  def record(self, kind, done, deviation=None):
    # Physical outcomes and replay-only events have different semantics.
    failed = kind > 0
    if deviation is not None:
      kind = kind.masked_fill(deviation & ~done, 2)
    event = kind > 0
    self.event.masked_fill_(event, self.step)
    self.first.copy_(torch.where(event, self.begin, self.first))
    self.event_key.copy_(torch.where(event, self.zone * 5 + kind, self.event_key))
    if self.version >= 3:
      crossed = ((self.step - self.begin + 1) % self.h == 0) & ~done
      self.outcome(self.zone, failed | crossed, crossed)
      self.trials.mul_(0.9995)
      self.wins.mul_(0.9995)
    self.step += 1
    self.begin.masked_fill_(done, self.step)

  def outcome(self, key, complete, passed):
    self.trials.scatter_add_(0, key, complete.float())
    self.wins.scatter_add_(0, key, (complete & passed).float())

  def mastery(self, key):
    zone = key // 5
    return (self.wins[zone] + 1) / (self.trials[zone] + 2)

  def distance(self, key):
    # A mixed curriculum keeps both recovery and anticipation examples.
    # Passing a target promotes longer approaches, with continuous exploration.
    p = self.mastery(key) if self.version >= 3 else 0.5
    draw = torch.rand(key.shape, device=self.device)
    short = draw < 0.55 - 0.5 * p
    long = draw >= 0.95 - 0.5 * p
    low = torch.where(short, 0.15, torch.where(long, 0.7, 0.35))
    high = torch.where(short, 0.35, torch.where(long, 1.0, 0.7))
    return (
      ((low + (high - low) * torch.rand_like(low)) * self.h).round().long().clamp_min(1)
    )

  def _cap_dynamic(self, src, recent, group, weights, draw):
    """Limit patrol hits across the batch, replacing only within each group."""
    ratio = self.recent_dynamic_max_ratio
    if ratio == 1:
      return src, recent
    patrol = self.event_key % 5 == 4
    alternatives = weights.masked_fill(patrol.view_as(weights), 0)
    empty = alternatives.sum(1) == 0
    dynamic = recent & patrol[src]
    fixed = recent & empty[group]

    # Keep dynamic-only groups first to minimize uniform fallback. If F slots
    # have alternatives, at most F*r/(1-r) fixed slots can survive fallback.
    # Bound integer products for long CLI decimals, rounding the cap down.
    q = 10**9
    p = int(Fraction(str(ratio)) * q)
    flexible = (recent & ~fixed).sum()
    limit = torch.minimum(recent.sum() * p // q, flexible * p // (q - p))
    # Within each priority tier the original uniform draw gives a random rank.
    priority = draw + (~fixed).float() + (~dynamic).float()
    excess = dynamic & (priority.argsort().argsort() >= limit)
    probs = torch.cat((alternatives, empty[:, None].float()), 1)
    pick = torch.multinomial(probs, len(src) // self.groups, replacement=True)
    replacement = group * self.width + pick.flatten()
    src = torch.where(excess & ~fixed, replacement, src)
    return src, recent & ~(excess & fixed)

  def starts(self, rows, age, history, gather):
    if not self.ramp:
      return gather(rows, age)
    n = len(rows)
    group = self.group[rows]
    base = self.step - self.replay.num_transitions
    # Keep the complete causal prefix unless the episode itself was shorter.
    earliest = torch.where(self.first >= base, self.first, base + history - 1)
    # JointReplay clamps at an actual reset, never at a deviation. In a live
    # episode wait for enough recorded targets even for the latest start.
    latest = self.event - 1
    ended = self.begin > self.event
    valid = (latest >= earliest) & (ended | (latest + self.h < self.step))
    key = self.event_key
    weight = torch.exp((self.event - self.step).float() / self.replay.buffer_size)
    if self.version >= 3:
      weight *= 1.25 - self.mastery(key)
    weights = (valid * weight).view(self.groups, self.width)
    # A dummy column lets empty groups fall back to their own uniform draws.
    probs = torch.cat((weights, (weights.sum(1, keepdim=True) == 0).float()), 1)
    pick = torch.multinomial(probs, n // self.groups, replacement=True).flatten()
    src = group * self.width + pick.clamp_max(self.width - 1)
    if self.recent_dynamic_max_ratio is not None:
      draw = torch.rand(n, device=self.device)
      requested = draw < 0.35 * self.ramp
      recent = requested & (pick < self.width)
      src, recent = self._cap_dynamic(src, recent, group, weights, draw)
    start = (
      (self.event[src] - self.distance(key[src]))
      .maximum(earliest[src])
      .minimum(latest[src])
    )
    if self.recent_dynamic_max_ratio is None:
      draw = torch.rand(n, device=self.device)
      recent = (draw < 0.35 * self.ramp) & (pick < self.width)
    batch = gather(
      torch.where(recent, src, rows), torch.where(recent, start - base, age)
    )
    old = torch.zeros_like(recent)
    if self.capacity:
      old = self._memory(batch, recent, group, key[src], draw)
    self.stats = {
      "recent": recent.float().mean(),
      "historical": old.float().mean(),
      "uniform": (~(old | recent)).float().mean(),
      "events": valid.sum(),
      "memory": self.seen.clamp_max(self.capacity).sum(),
      "lookback": ((self.event[src] - start) * recent).sum()
      / recent.sum().clamp_min(1),
    }
    if self.recent_dynamic_max_ratio is not None:
      count = recent.sum().clamp_min(1)
      kinds = key[src] % 5
      for i, name in enumerate(("fall", "deviation", "static", "dynamic"), 1):
        self.stats[f"recent_{name}_ratio"] = (recent & (kinds == i)).sum() / count
      self.stats["recent_fallback_ratio"] = (
        requested & ~recent
      ).sum() / requested.sum().clamp_min(1)
    return batch

  def _memory(self, batch, recent, group, key, draw):
    # Reservoir sampling: at most one admission per group/update. Store
    # detached copies before returning, including masks and future references.
    size = self.groups * self.capacity
    if self.archive is None:
      self.archive = batch[:1].expand(size).clone()
      self.keys = torch.zeros(size, dtype=torch.long, device=self.device)
    count = self.seen.clamp_max(self.capacity)
    old = (draw >= 0.35 * self.ramp) & (draw < 0.5 * self.ramp) & (count[group] > 0)
    weights = (torch.arange(self.capacity, device=self.device) < count[:, None]).float()
    if self.version >= 3:
      weights *= (1.25 - self.mastery(self.keys)).view_as(weights)
    weights[:, 0] += (count == 0).float()
    index = torch.multinomial(
      weights, len(group) // self.groups, replacement=True
    ).flatten()
    read = group * self.capacity + index
    slot = torch.arange(self.groups, device=self.device)
    mask = recent.view(self.groups, -1)
    candidate = (
      torch.rand(mask.shape, device=self.device).masked_fill(~mask, -1).argmax(1)
    )
    candidate += slot * mask.shape[1]
    put = torch.where(
      self.seen < self.capacity,
      self.seen,
      (torch.rand(self.groups, device=self.device) * (self.seen + 1)).long(),
    )
    active = mask.any(1)
    self.seen += active.long()
    keep = active & (put < self.capacity)
    dst = (slot * self.capacity + put)[keep]
    src = candidate[keep]
    # Read before replacing a slot, even on the first reservoir wrap.
    old_rows = old.nonzero().flatten()
    batch[old_rows] = self.archive[read[old_rows]]
    self.archive[dst] = batch[src]
    self.keys[dst] = key[src]
    return old
