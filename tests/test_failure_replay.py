"""Failure-start sampling, archive isolation and normal environment resets."""

import torch
from tensordict import TensorDict

from supervisualmimic.replay_buffer import FieldSpec
from supervisualmimic.runners.failure_replay import FailureReplay
from supervisualmimic.stage1.joint import JointReplay


def make_replay(version=3):
  schema = {k: FieldSpec(1) for k in ("actor_obs", "state", "teacher_command")}
  schema.update({k: FieldSpec(dtype=torch.bool) for k in ("terminated", "truncated")})
  replay = JointReplay(schema=schema, num_envs=8, buffer_size=12)
  replay.failures = FailureReplay(replay, 4, 4, 10, version, 16)
  return replay


def append(r, t, fail=False, timeout=False, deviation=None):
  state = (torch.arange(8) * 100 + t).float()[:, None]
  terminated = (torch.arange(8) % 2 == 0) & fail
  truncated = torch.full_like(terminated, timeout)
  r.store_reference(state[:, :, None].expand_as(r.windows[:, 0]))
  r.insert(
    TensorDict(
      dict(
        actor_obs=state,
        state=state,
        teacher_command=state,
        terminated=terminated,
        truncated=truncated,
      ),
      batch_size=[8],
    )
  )
  r.failures.record(terminated.long(), terminated | truncated, deviation)


def test_priority_archive_and_wrap():
  torch.manual_seed(4)
  r = make_replay()
  f = r.failures
  for t in range(12):
    append(r, t, fail=t == 7, timeout=t == 4)
  b = r.starts(3, 512, 4, split_noise=True)
  assert 0.25 < f.stats["recent"] < 0.45
  assert not f.stats["historical"] and f.stats["events"] == 4
  assert f.seen.tolist() == [1] * 4
  for t in range(12, 26):
    append(r, t)
  b = r.starts(3, 512, 4, split_noise=True)
  assert not f.stats["recent"] and f.stats["historical"] > 0.08
  state = b["state"][:, 0].long()
  assert torch.equal(state // 200, torch.arange(4).repeat_interleave(128))
  old = state % 100 < 12
  assert ((state[old] % 100 >= 5) & (state[old] % 100 < 7)).all()
  assert (b["state_window"][old, :, 0] % 100 >= 5).all()
  assert torch.equal(b["reference"][old, :, 0, 0], b["commands"][old, :, 0])
  assert (b["commands"][old, -1, 0] % 100 == 7).all()


def test_timeout_and_empty_group_fallback():
  r = make_replay(1)
  for t in range(9):
    append(r, t, timeout=t == 6)
  r.starts(2, 32, 4, split_noise=True)
  assert r.failures.stats["uniform"] == 1
  assert r.failures.archive is None


def test_curriculum_uses_measured_passes():
  f = make_replay().failures
  key = torch.arange(2048) % 2
  f.outcome(key, key >= 0, key == 1)
  delta = f.distance(key * 5 + 1).float()
  assert delta[key == 1].mean() > delta[key == 0].mean() + 0.6


def test_v3_adapts_on_regular_rollouts_without_retries():
  f = make_replay(3).failures
  xy = torch.tensor([[-3.0, 1.0], [3.0, 1.0]] * 4)
  for i in range(40):
    f.approach(xy)
    fail = (f.rows % 2 == 0) & (i % 4 == 3)
    f.record(fail.long(), fail)
  p = f.mastery(f.zone * 5 + 1)
  assert (p[::2] < 0.15).all() and (p[1::2] > 0.85).all()


def test_patrol_resets_normally_and_records_deviation():
  import pytest

  if not torch.cuda.is_available():
    pytest.skip("requires MuJoCo Warp")
  from supervisualmimic import recipes
  from supervisualmimic.scripts.common import create_env
  from supervisualmimic.stage2.environment import configure
  from supervisualmimic.stage2.train import PatrolTrainer
  from supervisualmimic.tasks import MAIN_TASK
  from supervisualmimic.tasks.terrain_env_cfgs import terrain_gencoord_env_cfg

  recipe = recipes.get("four-view")
  cfg = recipe.make_runner_cfg()
  ec = terrain_gencoord_env_cfg()
  recipe.prepare_env(ec)
  ec.seed = 42
  configure(ec, cfg)
  cfg.buffer_size = 32
  cfg.policy.batch_size = 8
  cfg.policy.horizon = 4
  cfg.max_iterations = 10
  cfg.failure_replay_version = 3
  cfg.failure_memory_capacity = 16
  wrapper = create_env(ec, 8, "cuda:0")
  try:
    env = wrapper.unwrapped
    runner = PatrolTrainer(wrapper, cfg, MAIN_TASK, "classroom-stage2-patrol", "cuda:0")
    wrapper.reset()
    runner._seed_sim_history()
    runner.setup_failure_replay()
    with torch.inference_mode():
      for _ in range(5):
        runner.step()
      # Force tracking failure with a concurrent timeout on one row.
      reading = runner._read_sim()
      env.sim.data.qpos[6:, 0] = 7.0
      env.episode_length_buf[6] = env.max_episode_length - 1
      env.sim.forward()
      runner._act_in_sim(reading, torch.zeros(8, 29, device="cuda:0"))
      sampler = runner.replay_buffer.failures
      assert sampler.recent_dynamic_max_ratio == 0.55
      assert sampler.event[6] == -1
      assert sampler.event[7] == sampler.step - 1
      assert sampler.event_key[7] % 5 == 1
      assert runner._sim_restarted[6:].all()
      assert not env.episode_length_buf[6:].any()
      assert not runner.motion_cmd.teacher.patrol.age[6:].any()

      # Force only the last (one-step) leg target to disagree in every
      # group. The environment replaces that window when Teacher advances.
      env.episode_length_buf.fill_(30)
      tracker = runner.deviation
      tracker.history.zero_()
      tracker.history[:11] = True
      tracker.index = 11
      runner.motion_cmd.window[:, -1, 7:19] += 2
      runner.step()
      assert not runner._sim_restarted.any()
      assert (sampler.event_key % 5 == 2).all()
      assert (sampler.event == sampler.step - 1).all()
  finally:
    wrapper.close()


def test_deviation_thresholds_debounce_and_reset():
  from supervisualmimic.stage2.environment import TrackingDeviation

  tracker = TrackingDeviation(6, "cpu")
  window = torch.zeros(6, 11, 65)
  window[:, 1, :2] = 10  # Ignore the first strided goal.
  window[0, -1, 7:19] = 0.31
  window[1, -1, 0] = 0.012  # 0.6 m/s versus standstill
  window[2, -1, 0] = 0.008  # slow reference, no ratio check
  window[3, -1, 19:] = 1  # upper body and joint velocities
  qpos = torch.zeros(6, 36)
  qpos[4, 1] = 0.02  # unrequested lateral motion
  window[5, -1, 0] = qpos[5, 0] = 0.02
  done = torch.zeros(6, dtype=torch.bool)

  def step(t):
    return tracker.update(window, torch.zeros(6, 2), qpos, torch.full((6,), t), done)

  for t in range(1, 37):
    assert not step(t).any()
  assert step(37).tolist() == [True, True, False, False, True, False]
  for t in range(38, 54):
    assert not step(t).any()
  done[0] = True
  assert not step(54).any()
  done.zero_()
  for t in range(55, 66):
    assert not step(t).any()
  assert step(66).tolist() == [True, False, False, False, False, False]
  window[1, -1, 0] = 0
  for t in range(67, 82):
    assert not step(t).any()
  window[1, -1, 0] = 0.012
  for t in range(82, 93):
    assert not step(t).any()
  assert step(93).tolist() == [False, True, False, False, False, False]


def test_stage2_failure_priority_and_stage1_outside():
  from types import SimpleNamespace

  from supervisualmimic.runners.failure_replay import failure_kind

  terms = {
    "outside": torch.tensor([True, True, False, False, False, False, False, False]),
    "anchor_far": torch.tensor([False, True, True, True, False, False, False, False]),
    "classroom_collision": torch.tensor(
      [False, False, True, True, False, False, False, False]
    ),
    "patrol_collision": torch.tensor(
      [False, False, False, True, True, False, False, False]
    ),
  }
  manager = SimpleNamespace(
    get_term=terms.__getitem__,
    terminated=torch.arange(8) < 5,
    time_outs=torch.arange(8) == 4,
  )
  env = SimpleNamespace(
    termination_manager=manager, cfg=SimpleNamespace(terminations=terms)
  )
  kind = failure_kind(env)
  assert kind.tolist() == [0, 1, 3, 4, 0, 0, 0, 0]
  f = make_replay().failures
  f.record(kind, manager.terminated, torch.ones(8, dtype=torch.bool))
  assert (f.event_key % 5).tolist() == [0, 1, 3, 4, 0, 2, 2, 2]
  assert f.begin.tolist() == [1, 1, 1, 1, 1, 0, 0, 0]
  del terms["patrol_collision"]
  assert failure_kind(env)[0] == 2


def test_live_deviation_has_future_and_enters_archive():
  torch.manual_seed(12)
  r = make_replay()
  f = r.failures
  for t in range(16):
    append(r, t, deviation=f.rows % 2 == 0 if t == 15 else None)
  r.starts(2, 256, 4, split_noise=True)
  assert not f.stats["events"] and not f.seen.any()
  for t in range(16, 19):
    append(r, t)
  f.distance = lambda key: torch.ones_like(key)
  r.starts(2, 256, 4, split_noise=True)
  assert f.stats["events"] == 4 and (f.seen == 1).all()
  assert (f.keys[::4] % 5 == 2).all()
  archived = f.archive[::4]
  assert (archived["last"] == 4).all()
  assert (archived["commands"][:, :, 0] % 100 == torch.arange(14, 19)).all()
  assert not f.begin.any()
  assert torch.equal(f.trials, f.wins)


def test_deviation_before_timeout_stops_at_actual_episode_boundary():
  torch.manual_seed(22)
  r = make_replay()
  f = r.failures
  for t in range(9):
    append(r, t, timeout=t == 8, deviation=f.rows % 2 == 0 if t == 7 else None)
  f.distance = lambda key: torch.ones_like(key)
  r.starts(2, 256, 4, split_noise=True)
  assert (f.archive[::4]["last"] == 2).all()
  assert (
    f.archive[::4]["commands"][:, :, 0] % 100 == torch.tensor([6, 7, 8, 8, 8])
  ).all()


def test_recent_dynamic_cap_replaces_only_excess_in_group():
  f = make_replay().failures
  f.recent_dynamic_max_ratio = 0.55
  f.event_key[:] = torch.tensor([4, 1, 4, 2, 4, 3, 4, 3])
  group = torch.arange(4).repeat_interleave(25)
  recent = torch.ones(100, dtype=torch.bool)
  weights = torch.ones(4, 2)
  draw = torch.rand(100) * 0.35
  for hits in (0, 30, 55, 90, 100):
    src = group * 2 + (torch.arange(100) >= hits)
    result, mask = f._cap_dynamic(src, recent, group, weights, draw)
    assert mask.all()
    assert torch.equal(result // 2, group)
    assert (f.event_key[result] == 4).sum() == min(hits, 55)
    assert torch.equal(result[hits:], src[hits:])
  for ratio, expected in ((0, 0), (0.12345678901234567, 12), (1, 100)):
    f.recent_dynamic_max_ratio = ratio
    result, mask = f._cap_dynamic(group * 2, recent, group, weights, draw)
    assert mask.all()
    assert (f.event_key[result] == 4).sum() == expected


def test_recent_dynamic_cap_after_partial_fallback():
  f = make_replay().failures
  f.recent_dynamic_max_ratio = 0.55
  f.event_key[:] = torch.tensor([4, 4, 4, 4, 4, 4, 4, 3])
  group = torch.arange(4).repeat_interleave(9)
  src, recent = f._cap_dynamic(
    group * 2,
    torch.ones(36, dtype=torch.bool),
    group,
    torch.ones(4, 2),
    torch.rand(36) * 0.35,
  )
  assert recent.sum() == 20
  assert (f.event_key[src[recent]] == 4).sum() == 11
  assert (src[-9:] == 7).all()


def test_recent_dynamic_fallback_stats_and_archive():
  torch.manual_seed(42)
  r = make_replay()
  f = r.failures
  f.recent_dynamic_max_ratio = 0.55
  for t in range(10):
    append(r, t, fail=t == 7)
  f.event_key[::2] = 4
  r.starts(2, 512, 4, split_noise=True)
  assert f.stats["uniform"] == f.stats["recent_fallback_ratio"] == 1
  assert not f.stats["recent_dynamic_ratio"] and not f.seen.any()
  f.event_key[::2] = torch.arange(1, 5)
  for _ in range(2):
    r.starts(2, 512, 4, split_noise=True)
    assert 0 < f.stats["recent_dynamic_ratio"] <= 0.55
    assert not f.stats["recent_fallback_ratio"]
    assert torch.isclose(
      sum(
        f.stats[f"recent_{name}_ratio"]
        for name in ("fall", "deviation", "static", "dynamic")
      ),
      torch.tensor(1.0),
    )
  assert f.stats["historical"] > 0
  assert f.keys[::4].tolist() == [1, 2, 3, 4]
