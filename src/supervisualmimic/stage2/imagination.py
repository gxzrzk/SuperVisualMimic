"""Sparse, rollout-local Teacher corrections for Stage 2 policy imagination."""

from dataclasses import dataclass
from math import radians

import torch
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from supervisualmimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES
from supervisualmimic.stage1.reference import FRAME_DIM, targets
from supervisualmimic.teacher.database import DT, HORIZON, rotate
from supervisualmimic.terrain.command import heading_of

from .teacher import DodgeTeacher, State


@dataclass(frozen=True)
class ReplanCfg:
  position: float = 0.30
  yaw_deg: float = 35.0
  severe_position: float = 0.50
  severe_yaw_deg: float = 60.0
  confirm_steps: int = 3
  cooldown: int = 10
  max_count: int = 2
  min_remaining: int = 5


# One packed field per transition. Frame = start + cursor. The stored
# reference window already contains the blended pose and the exact next pose.
CONTEXT_SIZE = 14


def teacher_context(teacher):
  s = teacher.nav.state
  m = teacher.matcher
  return torch.cat(
    (
      torch.stack((teacher.frame, m.waiting, m.cooldown, s.goal_node), 1),
      s.final_goal,
      s.waypoint,
      s.segment_start,
      torch.stack((s.route_valid, s.steps, s.last_plan_step, m.nudge_end), 1),
    ),
    1,
  )


class DeviationGate:
  def __init__(self, last, horizon, cfg):
    self.cfg = cfg
    self.end = (last + 1).clamp_max(horizon)
    self.streak = torch.zeros_like(last)
    self.count = torch.zeros_like(last)
    self.changed_at = torch.full_like(last, -cfg.cooldown)
    self.alive = torch.ones_like(last, dtype=torch.bool)

  def check(self, step, pose, ref, locked):
    cfg = self.cfg
    distance = (pose[:, :2] - ref[:, :2]).norm(dim=-1)
    delta = heading_of(pose[:, 3:7]) - heading_of(ref[:, 3:7])
    yaw = torch.atan2(delta.sin(), delta.cos()).abs()
    large = (distance > cfg.position) | (yaw > radians(cfg.yaw_deg))
    severe = (distance > cfg.severe_position) | (yaw > radians(cfg.severe_yaw_deg))
    self.streak = torch.where(large & self.alive, self.streak + 1, 0)
    return (
      self.alive
      & ~locked
      & (severe | (self.streak >= cfg.confirm_steps))
      & (self.end - step >= cfg.min_remaining)
      & (step - self.changed_at >= cfg.cooldown)
      & (self.count < cfg.max_count)
    )

  def commit(self, rows, step):
    self.streak[rows] = 0
    self.count[rows] += 1
    self.changed_at[rows] = step


def _align_preview(plan, pose):
  """Rebase an incoming clip at the predicted root, without snapping back."""
  angle = heading_of(pose[:, 3:7]) - heading_of(plan[:, 0, 3:7])
  zero = torch.zeros_like(angle)
  rot = quat_from_euler_xyz(zero, zero, angle)
  plan[..., :2] = pose[:, None, :2] + rotate(
    plan[..., :2] - plan[:, :1, :2], angle[:, None]
  )
  q = plan[..., 3:7]
  q.copy_(quat_mul(rot[:, None].expand_as(q), q))
  return plan


def _incoming(window, length):
  """Interpolate the recorded 0,1,5,10,... samples for the short cross-fade."""
  frames = window[:, :-1, :36]
  step = torch.arange(length, device=window.device)
  lo = step // GOAL_FRAME_STRIDE
  weight = (step % GOAL_FRAME_STRIDE) / GOAL_FRAME_STRIDE
  a, b = frames[:, lo], frames[:, lo + 1]
  # The exact next frame is stored separately from the strided goal.
  early = (step > 0) & (step < GOAL_FRAME_STRIDE)
  a = torch.where(early[None, :, None], window[:, -1:, :36], a)
  weight = torch.where(early, (step - 1) / (GOAL_FRAME_STRIDE - 1), weight)
  dot = (a[..., 3:7] * b[..., 3:7]).sum(-1, keepdim=True)
  b[..., 3:7] *= torch.where(dot < 0, -1.0, 1.0)
  result = torch.lerp(a, b, weight[None, :, None])
  result[..., 3:7] = torch.nn.functional.normalize(result[..., 3:7], dim=-1)
  return result


class ImaginedTeacher:
  """Never step or reset the real teacher, and never replace a replay entry."""

  def __init__(self, source, size, cfg=None):
    self.teacher = DodgeTeacher(size, source=source)
    self.cfg = cfg or ReplanCfg()
    t = self.teacher
    self.indices = torch.cat((t.offsets, t.offsets.new_ones(1)))
    # Up to 48 executed steps plus 45 steps of Motion lookahead. Only
    # lookahead can extend past the matched 60-step plan.
    self.tail = torch.arange(
      1 + (NUM_GOAL_FRAMES - 1) * GOAL_FRAME_STRIDE, device=t.ids.device
    )
    self.windows = t.plan.new_zeros(size, HORIZON + len(self.tail), FRAME_DIM)

  def reset(self, batch, root):
    t = self.teacher
    self.context = batch["teacher_context"]
    horizon = self.context.size(1) - 1
    if (
      horizon > HORIZON or horizon - self.cfg.min_remaining + t.cfg.blend > HORIZON + 1
    ):
      raise ValueError("Imagination and transition blend must fit the Teacher plan")
    self.gate = DeviationGate(batch["last"], horizon, self.cfg)
    self.previous = root.detach()
    self.age = batch["patrol_age"]
    t.patrol.route.copy_(batch["patrol_route"])
    t.patrol.origin.copy_(batch["patrol_origin"])
    t.cursor.zero_()
    t.start.fill_(t.db.idle)
    t.matcher.waiting.zero_()
    t.matcher.nudge_end.fill_(-1)
    t.matcher.cooldown.zero_()
    t.nav.state.timed_out.zero_()

  def _restore(self, rows, context):
    t, s = self.teacher, self.teacher.nav.state
    c = context[rows]
    t.matcher.waiting[rows] = c[:, 1].bool()
    t.matcher.cooldown[rows] = c[:, 2].long()
    t.matcher.nudge_end[rows] = c[:, 13].long()
    s.goal_node[rows] = c[:, 3].long()
    s.final_goal[rows] = c[:, 4:6]
    s.waypoint[rows] = c[:, 6:8]
    s.segment_start[rows] = c[:, 8:10]
    s.route_valid[rows] = c[:, 10].bool()
    s.steps[rows] = c[:, 11].long()
    s.last_plan_step[rows] = c[:, 12].long()

  def _store_plan(self, rows):
    t, db = self.teacher, self.teacher.db
    self.windows[rows, : HORIZON + 1] = torch.cat((t.plan[rows], t.dq[rows]), -1)
    # Continue the same source clip in the new world frame. At the end
    # hold the final pose with zero velocity, never read the adjacent clip.
    base = t.start[rows] + HORIZON
    future = base[:, None] + self.tail
    index = future.minimum(db.ends[base, None])
    pose = _align_preview(db.pose[index], t.plan[rows, -1])
    dq = db.dq[index].masked_fill((future > index)[..., None], 0.0)
    self.windows[rows, HORIZON + 1 :] = torch.cat((pose[:, 1:], dq[:, 1:]), -1)

  @torch.no_grad()
  def advance(self, step, root, joints, window, command, bodies, fk):
    t, gate = self.teacher, self.gate
    m, db = t.matcher, t.db
    context = self.context[:, step]
    owned = gate.count > 0
    t.cursor += owned.long()
    frame = torch.where(owned, t.frame, context[:, 0].long())
    state = m.state[frame]
    jump = m.kinds[db.clip[frame]] == 2
    recovered = (
      owned
      & jump
      & (state == State.NORMAL)
      & (m.state[(frame - 1).clamp_min(0)] == State.RECOVERY)
    )
    m.cooldown = torch.where(recovered, 25, (m.cooldown - 1).clamp_min(0))
    velocity = (root[:, :3] - self.previous[:, :3]) / DT
    self.previous = root.detach()
    can_cancel = db.support[frame].any(1) & (velocity[:, 2] < 0.45)
    locked = ((state == State.AIRBORNE) & jump) | (state == State.RECOVERY)
    locked |= (state == State.PREPARE) & ~can_cancel
    ref = torch.where(owned[:, None], t.pose[:, :7], window[:, 0, :7])
    request = gate.check(step, root, ref, locked)
    changed = (owned | request).nonzero().flatten()
    if not len(changed):
      return window, command, bodies
    rows = request.nonzero().flatten()
    if len(rows):
      self._restore(rows[~owned[rows]], context)

    s = t.nav.state
    s.steps += owned.long()
    # Navigation follows the imagined position but never redraws the goal.
    active = changed[gate.alive[changed]]
    if len(active):
      sxy = root[active, :2]
      t.nav._update(active, sxy, heading_of(root[active, 3:7]), fixed_goal=True)
    if len(rows):
      pose = torch.cat((root[rows, :7], joints[rows, :29]), 1)
      length = t.cfg.blend
      preview = _incoming(window[rows], length)
      offsets = t.cursor[rows, None] + torch.arange(length, device=rows.device)
      preview = torch.where(
        owned[rows, None, None], t.plan[rows[:, None], offsets], preview
      )
      t.plan[rows, :length] = _align_preview(preview, pose)
      t.start[rows] = frame[rows]
      t.cursor[rows] = 0
      m.vertical_speed[rows] = velocity[rows, 2]
      t.patrol.age[rows] = self.age[rows] + step
      t._match(rows, pose, joints[rows, 29:], velocity[rows, :2], None)
      self._store_plan(rows)
      gate.commit(rows, step)

    # Advanced indexing makes private tensors: later matches cannot overwrite
    # saved activations used for BPTT, including references at earlier steps.
    new = self.windows[changed[:, None], t.cursor[changed, None] + self.indices]
    updated = targets(fk, new, DT)
    bodies = tuple(
      old.index_copy(0, changed, value)
      for old, value in zip(bodies, updated, strict=True)
    )
    return (
      window.index_copy(0, changed, new),
      command.index_copy(0, changed, s.command[changed]),
      bodies,
    )
