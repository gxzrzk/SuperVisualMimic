import torch
from mjlab.utils.lab_api.math import quat_from_euler_xyz

from supervisualmimic.stage1.reference import motion_goal, reference_window, targets
from supervisualmimic.stage2.imagination import (
  DeviationGate,
  ImaginedTeacher,
  ReplanCfg,
  teacher_context,
)
from supervisualmimic.stage2.teacher import DodgeTeacher, State
from supervisualmimic.teacher.database import DT


def test_gate_wrap_streak_budget_and_terminal():
  gate = DeviationGate(torch.tensor([48] * 7 + [4]), 48, ReplanCfg())

  def pose(degrees):
    angle = torch.tensor(degrees).float().deg2rad()
    z = torch.zeros_like(angle)
    return torch.cat((z[:, None].expand(-1, 3), quat_from_euler_xyz(z, z, angle)), 1)

  ref = pose([179] + [0] * 7)
  x = pose([-179, 36, 61, 0, 0, 0, 0, 0])
  x[3:, 0] = torch.tensor([0.31, 0.51, 0.51, 0.51, 0.51])
  locked = torch.zeros(8, dtype=torch.bool)
  locked[5] = True
  gate.alive[6] = False

  def check(t):
    return gate.check(t, x, ref, locked).nonzero().flatten().tolist()

  assert check(1) == [2, 4]
  gate.commit([2, 4], 1)
  x[3, 0] = 0
  assert check(2) == []
  x[3, 0] = 0.31
  assert check(3) == [1]
  assert check(4) == [1]
  assert check(5) == [1, 3]
  assert check(10) == [1, 3]
  assert check(11) == [1, 2, 3, 4]
  gate.commit([2, 4], 11)
  assert check(43) == [1, 3]
  assert check(44) == []


def test_sparse_replan_and_rollout_isolation():
  live = DodgeTeacher(6)
  live.reset()
  planner = ImaginedTeacher(live, 6)
  t = planner.teacher
  db, m = t.db, t.matcher
  window = reference_window(live)
  initial = window.clone()
  ctx = teacher_context(live)[:, None].repeat(1, 49, 1)

  def first(mask):
    return mask.nonzero()[0, 0]

  jump = m.kinds[db.clip] == 2
  ctx[:, :, 0] = torch.stack(
    [
      first(m.turn_clip[db.clip] & (m.state == State.AIRBORNE)),
      first(jump & (m.state == State.AIRBORNE)),
      first(m.state == State.RECOVERY),
      first(m.state == State.PREPARE),
      first((m.state == State.PREPARE) & db.support.any(1)),
      torch.tensor(db.idle),
    ]
  )[:, None]
  batch = dict(
    teacher_context=ctx,
    last=torch.full((6,), 48),
    patrol_origin=live.patrol.origin,
    patrol_route=live.patrol.route,
    patrol_age=live.patrol.age,
  )
  root = window[:, 0, :7].clone()
  root[:5, 0] += 0.55
  planner.reset(batch, root)
  root = root.clone()
  root[3, 2] += 0.02
  root.requires_grad_()

  def fk(*args):
    return args

  def advance(step, x):
    return planner.advance(
      step, x, window[:, 0, 7:], window, live.command, targets(fk, window, DT), fk
    )

  new, cmd, bodies = advance(1, root)
  assert planner.gate.count.tolist() == [1, 0, 0, 0, 1, 0]
  torch.testing.assert_close(new[0, 0, :2], root[0, :2])
  torch.testing.assert_close(new[5], window[5])
  torch.testing.assert_close(cmd[5], live.command[5])
  torch.testing.assert_close(bodies[0], new[:, -1, :3])
  torch.testing.assert_close(t.nav.state.final_goal[0], live.nav.state.final_goal[0])
  assert t.patrol.age[0] == live.patrol.age[0] + 1
  assert not new.requires_grad
  loss = motion_goal(new, root).square().sum()
  planner.gate.alive[1:] = False
  # Feed the owned trajectory, even though the recorded target remains far away.
  for step in range(2, 49):
    x = root.detach().clone()
    x[0] = t.plan[0, t.cursor[0] + 1, :7]
    if step >= 20 and planner.gate.count[0] == 1:
      x[0, 0] += 0.55
    nxt, _, _ = advance(step, x)
    if step == 2:
      torch.testing.assert_close(nxt[0, 0], new[0, -1])
    if step == 19:
      assert planner.gate.count[0] == 1
    assert nxt.isfinite().all()
    torch.testing.assert_close(
      nxt[0], planner.windows[0, t.cursor[0] + planner.indices]
    )
  assert planner.gate.count[0] == 2
  loss.backward()
  assert root.grad.isfinite().all() and root.grad.abs().sum() > 0
  torch.testing.assert_close(reference_window(live), initial)
  torch.testing.assert_close(window, initial)
  planner.reset(batch, root)
  assert not planner.gate.count.any()


def test_context_tracks_replay_wrap_and_episode_end():
  from tensordict import TensorDict

  from supervisualmimic.replay_buffer import FieldSpec
  from supervisualmimic.stage2.imagination import CONTEXT_SIZE
  from supervisualmimic.stage2.train import PatrolReplay

  schema = {k: FieldSpec(1) for k in ("actor_obs", "state", "teacher_command")}
  schema.update({k: FieldSpec(dtype=torch.bool) for k in ("terminated", "truncated")})
  schema["teacher_context"] = FieldSpec(CONTEXT_SIZE)
  replay = PatrolReplay(schema=schema, num_envs=2, buffer_size=4)
  for i in range(6):
    value = torch.full((2, 1), float(i))
    replay.store_reference(torch.full_like(replay.windows[:, 0], i))
    replay.insert(
      TensorDict(
        dict(
          actor_obs=value,
          state=value,
          teacher_command=value,
          teacher_context=value.expand(-1, CONTEXT_SIZE),
          terminated=torch.tensor([i == 3, False]),
          truncated=torch.tensor([False, i == 4]),
        ),
        batch_size=[2],
      )
    )
  batch = replay.starts(2, 2, 3, motion_only=True, split_noise=True)
  expected = torch.tensor([[2.0, 3.0, 3.0, 3.0], [2.0, 3.0, 4.0, 4.0]])
  torch.testing.assert_close(batch["teacher_context"][:, :, 0], expected)
  torch.testing.assert_close(batch["reference"][:, :, 0, 0].float(), expected)
  torch.testing.assert_close(batch["commands"][:, :, 0], expected)
