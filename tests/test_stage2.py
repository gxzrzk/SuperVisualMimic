"""Physical filtering, camera timing, and isolation of the static navigator."""

import mujoco as mj
import numpy as np
import pytest
import torch

from supervisualmimic import paths
from supervisualmimic.stage2.patrol import HULLS, STRIDE, Routes
from supervisualmimic.stage2.play import PatrolPlayback
from supervisualmimic.stage2.scene import add_scene
from supervisualmimic.stage2.train import history_boxes, load_actor_weights
from supervisualmimic.terrain.obstacles import parkour_g1_robot_cfg


def test_speed_wrap_history_and_overlap():
  routes = Routes("cpu")
  ids = torch.arange(2)[:, None]
  phase = torch.arange(2100) * STRIDE
  xy, _ = routes.pose(ids, phase)
  step = xy.diff(dim=1).norm(dim=-1)
  assert (step - 0.03).abs().max() < 0.0001
  torch.testing.assert_close(
    xy, routes.pose(ids, phase + routes.length[:, None])[0], atol=3e-5, rtol=0
  )
  age = torch.tensor([1, 15])
  lag = torch.tensor([[3, 5, 7], [4, 6, 8]])
  boxes = history_boxes(routes, ids.expand(-1, 2), torch.zeros(2, 2), age, lag)
  torch.testing.assert_close(boxes[:, :, 0], boxes[:, :, 1])
  torch.testing.assert_close(
    boxes[:, :, :1, :2].squeeze(2), xy[ids, (age[:, None] - lag).clamp_min(0)]
  )


def test_patrol_hulls_pass_through_one_another_but_stop_main_robot():
  spec = parkour_g1_robot_cfg().spec_fn()
  add_scene(spec, "")
  m = spec.compile()
  d = mj.MjData(m)
  hulls = {m.geom(name).id for name in HULLS}
  assert m.nq == 36 and m.nmocap == 2
  d.mocap_pos[:] = [1.5, 1.5, 0.69]
  mj.mj_forward(m, d)
  assert not any(hulls.intersection(c.geom) for c in d.contact)
  for name in HULLS:
    body = m.geom(name).bodyid[0]
    feet = [
      i
      for i in range(m.ngeom)
      if m.geom_bodyid[i] == body
      and m.geom_dataid[i] >= 0
      and "ankle_roll" in m.mesh(m.geom_dataid[i]).name
    ]
    assert len(feet) == 2
    assert all(0 < d.geom_xpos[i, 2] < 0.12 for i in feet)
  d.qpos[:2] = 1.5
  mj.mj_forward(m, d)
  assert {g for c in d.contact for g in c.geom if g in hulls} == hulls
  assert not any(hulls == set(c.geom) for c in d.contact)


@pytest.mark.skipif(
  not (paths.data_dir() / "dodge_new/train/leap").is_dir(),
  reason="requires local clips",
)
def test_vision_command_is_independent_of_patrol_and_depth_is_not():
  p = PatrolPlayback()
  assert p.offsets == (0, 5, 10)
  assert p.images.maxlen == 15
  t = p.teacher
  assert len(t.db.names) == len(
    list((paths.data_dir() / "dodge_new/train").rglob("*.npz"))
  )
  assert len(t.matcher.alternatives) == sum(
    name.startswith(("sidestep__", "jump__")) for name in t.db.names
  )
  orig = t.command.clone()
  goal = t.nav.state.final_goal.clone()
  dyn = p.scene_boxes()
  p.noisy = False
  a = p.observe()
  q = torch.tensor(p.data.qpos[None], dtype=torch.float32)
  args = (q[:, :7], q[:, 7:], torch.zeros(1, dtype=torch.long), p.noise, dyn)
  # Bypass both mount perturbation and per-pixel effects on a noisy camera.
  torch.testing.assert_close(
    p.cameras[True](*args, noisy_rows=0), p.cameras[False](*args)
  )
  assert not torch.equal(p.cameras[True](*args), p.cameras[False](*args))
  # The policy batch crosses the noise boundary inside one ray-casting chunk.
  history = (
    q[:, None, :7].expand(2, 3, -1),
    q[:, None, 7:].expand(2, 3, -1),
    torch.zeros(2, dtype=torch.long),
    p.noise.expand(2, -1),
    dyn[:, None].expand(2, 3, -1, -1),
  )
  torch.manual_seed(17)
  mixed = p.cameras[True](*history, noisy_rows=1)
  torch.manual_seed(17)
  noisy = p.cameras[True](*(x[:1] for x in history))
  clean = p.cameras[False](*(x[1:] for x in history))
  torch.testing.assert_close(mixed, torch.cat((noisy, clean)))
  p.reset(True)
  torch.testing.assert_close(p.scene_boxes(), dyn)
  pos = p.data.qpos.copy()
  t.patrol.origin += 8
  t._match(t.ids, t.pose, t.dq[:, 0].clone(), torch.zeros(1, 2), None)
  b = p.observe()
  np.testing.assert_array_equal(pos, p.data.qpos)
  assert torch.equal(goal, t.nav.state.final_goal)
  assert torch.equal(a[:, -2:], orig) and torch.equal(b[:, -2:], orig)
  assert not torch.equal(a[:, :-2], b[:, :-2])
  assert b.shape == (1, 23042)
  assert not p.noisy
  p.paused = True
  before = p.scene_boxes()
  p.step(None)
  assert torch.equal(before, p.scene_boxes())


def test_cbf_distinguishes_closing_and_leaving_before_contact():
  from supervisualmimic.stage2.teacher import barrier

  root = torch.zeros(2, 2, 2)
  patrol = torch.tensor(
    [
      [[[0.90, 0.0], [4.0, 0.0]], [[0.84, 0.0], [4.0, 0.0]]],
      [[[0.84, 0.0], [4.0, 0.0]], [[0.90, 0.0], [4.0, 0.0]]],
    ]
  )
  residual, gap = barrier(root, patrol)
  assert (gap > 0).all() and residual[0] < 0 < residual[1]
  torch.testing.assert_close(barrier(root, patrol.flip(2))[0], residual)


def test_cbf_priority_and_infeasible_fallback():
  from supervisualmimic.stage2.teacher import select_candidate

  tier = torch.arange(4).expand(5, -1)
  score = -tier.float() * 10
  allowed = torch.ones_like(tier, dtype=torch.bool)
  margin = torch.ones_like(score)
  residual = torch.where(tier >= torch.arange(5)[:, None], 1.0, -1.0)
  residual[4, 1] = -0.01
  selected = select_candidate(score, tier, allowed, margin, residual, margin)
  assert selected.tolist() == [0, 1, 2, 3, 1]


@pytest.mark.skipif(
  not (paths.data_dir() / "dodge_new/train/leap").is_dir(),
  reason="requires local clips",
)
def test_prepare_can_cancel_before_regular_match_but_flight_and_recovery_cannot():
  from supervisualmimic.stage2.teacher import DodgeTeacher, State
  from supervisualmimic.teacher.controller import align

  t = DodgeTeacher(3)
  t.reset()
  m = t.matcher
  clip = int((m.takeoff > 0).nonzero()[0, 0])
  flight = int(m.takeoff[clip])
  touch = int((m.state[flight:] == State.RECOVERY).nonzero()[0, 0]) + flight
  root = t.pose.clone()
  root[:, :2] = torch.tensor([1.5, 1.5])
  t.patrol.route.zero_()
  t.patrol.origin.zero_()
  t.start[:] = torch.tensor([flight - 18, flight, touch])
  t.cursor.zero_()
  t.plan[:] = align(t.db, t.start, root)
  t.last_pose[:] = t.pose
  assert t.state.tolist() == [State.PREPARE, State.AIRBORNE, State.RECOVERY]
  t.step()
  assert t.state.tolist() == [State.NORMAL, State.AIRBORNE, State.RECOVERY]
  assert m.cancelled.tolist() == [1, 0, 0]
  current = t.frame.clone()
  t._match(t.ids, t.pose, t.db.dq[current], torch.zeros(3, 2), None)
  assert torch.equal(t.frame[1:], current[1:])
  t.reset(torch.tensor([0]))
  assert m.cancelled.tolist() == [0, 0, 0]
  assert torch.equal(t.frame[1:], current[1:])


@pytest.mark.skipif(
  not (paths.data_dir() / "dodge_new/train/leap").is_dir(),
  reason="requires local clips",
)
def test_settled_wait_and_pivot_resume():
  """Reproduce the patrol crossing at the start of the row 17 recording."""
  from supervisualmimic.stage2.teacher import DodgeTeacher
  from supervisualmimic.terrain.command import heading_of

  t = DodgeTeacher(64, seed=42)
  t.reset()
  m = t.matcher
  assert m.quiet[m.rest].all()
  row = 17
  ids = torch.tensor([row])
  stationary = []
  for tick in range(1, 151):
    t.step(ids=ids)
    if 90 <= tick < 120:
      assert m.waiting[row] and t.db.support[t.frame[row]].all()
      stationary.append(t.pose[row].clone())
  q = torch.stack(stationary)
  legs = q[:, 7:19]
  assert (legs.amax(0) - legs.amin(0)).rad2deg().max() < 1
  assert (t.db.foot_xy(q) - t.db.foot_xy(q[:1])).norm(dim=-1).max() < 0.01
  assert not m.waiting[row]
  delta = heading_of(t.pose[row : row + 1, 3:7]) - heading_of(q[-1:, 3:7])
  assert torch.atan2(delta.sin(), delta.cos()).abs().item() > 0.25
  assert (t.patrol.age[t.ids != row] == 0).all()


def test_patrol_observation_yaw_relative_speed_and_unclipped_range():
  routes = Routes("cpu")
  route = torch.tensor([[0, 1], [0, 1]])
  phase = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
  root = torch.tensor([[-4.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
  root[1, [3, 6]] = 0.5**0.5
  velocity = torch.tensor([[0.0, 3.0], [0.0, 3.0]])
  obs = routes.observation(route, phase, root, velocity).view(2, 2, 4)
  xy, _ = routes.pose(route, phase)
  torch.testing.assert_close(obs[0, :, :2], (xy[0] - root[0, :2]) / 3)
  assert obs[0, 1, 0] > 1
  torch.testing.assert_close(obs[0, :, 2:], torch.tensor([[0.5, -1.0]]).expand(2, 2))
  torch.testing.assert_close(
    obs[1], obs[0, :, [1, 0, 3, 2]] * torch.tensor([1, -1, 1, -1])
  )


def test_stage2_spatiotemporal_features_and_gradients():
  from supervisualmimic.models import SpatioTemporalDepthEncoder

  encoder = SpatioTemporalDepthEncoder((32, 48), 2, 93, 10, (64,), 32, 256, 5, 3)
  images = torch.randn(2, 5, 3, 32, 48, requires_grad=True)
  command = torch.randn(2, 2)
  history = torch.randn(2, 10, 93, requires_grad=True)
  goal = torch.cat((images.flatten(1), command), 1)
  embedding = encoder.embed(goal)
  swapped = encoder.embed(torch.cat((images[:, :, [0, 2, 1]].flatten(1), command), 1))
  views = embedding[:, :-2].reshape(2, 5, 96)
  reversed_views = swapped[:, :-2].reshape(2, 5, 96)
  torch.testing.assert_close(views[:, :, :48], reversed_views[:, :, :48])
  assert not torch.allclose(views[:, :, 48:], reversed_views[:, :, 48:])
  torch.testing.assert_close(embedding[:, -2:], command)
  latent = encoder.head(embedding, history)
  assert latent.shape == (2, 32)
  latent.square().mean().backward()
  assert (images.grad.abs().sum((-2, -1)) > 0).all()
  for branch in (
    encoder.stem,
    encoder.spatial,
    encoder.temporal,
    encoder.ego,
    encoder.fusion,
  ):
    for weight in branch.parameters():
      assert torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0


def test_stage2_checkpoint_source(tmp_path):
  from supervisualmimic.stage2.train import is_stage1_checkpoint

  snapshot = tmp_path / "snapshots" / "32000"
  snapshot.mkdir(parents=True)
  assert not is_stage1_checkpoint(snapshot)
  metadata = tmp_path / "run.json"
  metadata.write_text('{"recipe": "classroom-joint-tracking"}')
  assert is_stage1_checkpoint(snapshot)
  assert is_stage1_checkpoint(tmp_path)
  metadata.write_text('{"recipe": "classroom-stage2-patrol"}')
  assert not is_stage1_checkpoint(snapshot)


def test_stage1_transfer_keeps_fresh_vision():
  actor = torch.nn.Module()
  actor.encoders = torch.nn.ModuleDict(
    {
      "motion": torch.nn.Linear(2, 3),
      "vision": torch.nn.Linear(5, 3),
    }
  )
  original = actor.encoders["vision"].weight.detach().clone()
  state = {k: torch.ones_like(v) for k, v in actor.state_dict().items()}
  state["encoders.vision.weight"] = torch.randn(3, 6)
  load_actor_weights(actor, state, fresh_vision=True)
  torch.testing.assert_close(actor.encoders["vision"].weight, original)
  assert (actor.encoders["motion"].weight == 1).all()
  with pytest.raises(RuntimeError, match="size mismatch"):
    load_actor_weights(actor, state)


@pytest.mark.parametrize("joint", [False, True])
def test_patrol_task_allocation(joint):
  from supervisualmimic import recipes
  from supervisualmimic.stage2.environment import configure
  from supervisualmimic.tasks.terrain_env_cfgs import terrain_gencoord_env_cfg

  recipe = recipes.get("five-view")
  cfg = recipe.make_runner_cfg()
  env = terrain_gencoord_env_cfg()
  recipe.prepare_env(env)
  if joint:
    configure(env, cfg)
  else:
    configure(env, cfg, joint=False)
  assert cfg.tasks.vision.enabled == joint
  assert cfg.slot_mix == ({"motion": 0.5, "vision": 0.5} if joint else {"motion": 1.0})
  assert cfg.latent_bc_weight == (0.5 if joint else 0.0)
  if joint:
    assert cfg.tasks.vision.camera.frame_offsets == (0, 5, 10)
    assert cfg.history_length == 10
    assert cfg.tasks.vision.spatiotemporal and cfg.tasks.vision.feature_dim == 256
  assert "patrol_collision" in env.terminations


def test_motion_snapshot_without_vision(tmp_path):
  from supervisualmimic.stage1.playback import checkpoints

  actor = torch.nn.Module()
  actor.encoders = torch.nn.ModuleDict({"motion": torch.nn.Linear(1, 1, bias=False)})
  state = {
    "encoders.motion.weight": torch.ones(1, 1),
    "encoders.vision.mlp.0.weight": torch.ones(1),
  }
  load_actor_weights(actor, state)
  motion = actor.state_dict()
  assert set(motion) == {"encoders.motion.weight"}
  folder = tmp_path / "run/snapshots/1000"
  folder.mkdir(parents=True)
  torch.save(motion, folder / "actor.pt")
  (folder / "info.json").write_text("{}")
  assert checkpoints(tmp_path) == {}
  assert (
    checkpoints(tmp_path, filename="actor.pt")["run"]["1000"] == folder / "actor.pt"
  )


def test_motion_training_noise_repeat_and_history():
  p = PatrolPlayback(mode="Motion", training_noise=True)
  clean = super(PatrolPlayback, p).proprio()
  initial = p.history.clone()
  assert (initial - clean).abs().max() > 0
  assert ((initial - clean).abs() <= p.sensor_bounds + 1e-6).all()
  torch.testing.assert_close(initial, initial[:, :1].expand_as(initial))

  def zero(goal, history):
    return torch.zeros(1, 29)

  p.step(zero)
  torch.testing.assert_close(p.history, initial)
  action = p.action.copy()
  assert np.any(action)
  p.step(zero)
  np.testing.assert_allclose(p.history[0, -1, -29:], action)
  p.reset(repeat=True)
  torch.testing.assert_close(p.history, initial)
  p.step(zero)
  np.testing.assert_array_equal(p.action, action)
  p.set_policy_noise(False, False)
  torch.testing.assert_close(p.history[:, :1], clean)
  p.step(zero)
  assert not p.action.any()
  p.set_policy_noise(True, False)
  p.step(zero)
  np.testing.assert_array_equal(p.action, action)


def test_patrol_noise_rows_and_replay():
  from tensordict import TensorDict

  from supervisualmimic.replay_buffer import FieldSpec
  from supervisualmimic.stage1.joint import JointReplay
  from supervisualmimic.stage2.environment import noise_rows

  mask = noise_rows(4096, True, "cpu")
  assert mask.view(4, -1).sum(1).tolist() == [1024, 0, 1024, 0]
  schema = {k: FieldSpec(1) for k in ("actor_obs", "state", "teacher_command")}
  schema.update({k: FieldSpec(dtype=torch.bool) for k in ("terminated", "truncated")})
  replay = JointReplay(schema=schema, num_envs=16, buffer_size=4)
  rows = torch.arange(16).float()[:, None]
  end = torch.zeros(16, dtype=torch.bool)
  for _ in range(4):
    replay.store_reference(torch.zeros_like(replay.windows[:, 0]))
    replay.insert(
      TensorDict(
        dict(
          actor_obs=rows,
          state=rows,
          teacher_command=rows,
          terminated=end,
          truncated=end,
        ),
        batch_size=[16],
      )
    )
  sampled = replay.starts(2, 1024, 2, split_noise=True)["state"][:, 0].long()
  assert torch.equal(sampled // 4, torch.arange(4).repeat_interleave(256))
  assert torch.equal(
    noise_rows(16, True, "cpu")[sampled], noise_rows(1024, True, "cpu")
  )


def test_patrol_vision_start_quotas():
  from tensordict import TensorDict

  from supervisualmimic.replay_buffer import FieldSpec
  from supervisualmimic.stage2.train import PatrolReplay

  schema = {k: FieldSpec(1) for k in ("actor_obs", "state", "teacher_command")}
  schema.update({k: FieldSpec(dtype=torch.bool) for k in ("terminated", "truncated")})
  schema["teacher_kind"] = FieldSpec(dtype=torch.uint8)
  replay = PatrolReplay(schema=schema, num_envs=8, buffer_size=6)
  rows = torch.arange(8).float()[:, None]
  end = torch.zeros(8, dtype=torch.bool)

  def record(kinds):
    replay.store_reference(torch.zeros_like(replay.windows[:, 0]))
    replay.insert(
      TensorDict(
        dict(
          actor_obs=rows,
          state=rows,
          teacher_command=rows,
          teacher_kind=torch.tensor([0] * 4 + kinds, dtype=torch.uint8),
          terminated=end,
          truncated=end,
        ),
        batch_size=[8],
      )
    )

  def sample(size=1024):
    batch = replay.starts(2, size, 2, split_noise=True)
    assert torch.equal(
      batch["state"][:, 0].long() // 2, torch.arange(4).repeat_interleave(size // 4)
    )
    return batch["teacher_kind"].view(4, -1)[2:].long()

  # Two recent slots cannot start a rollout. Each group lacks one kind.
  record([0, 1, 0, 2])
  record([2, 2, 1, 1])
  record([1, 2, 1, 2])
  noisy, clean = sample()
  assert noisy.bincount(minlength=3).tolist() == [128, 128, 0]
  assert clean.bincount(minlength=3).tolist() == [128, 0, 128]
  for _ in range(4):
    record([0] * 4)
    for group in sample():
      assert group.bincount().tolist() == [128, 51, 77]
    assert sample(12).count_nonzero() == 3
  for _ in range(2):
    record([0] * 4)
  assert sample().count_nonzero() == 0
  motion = replay.starts(2, 128, 2, split_noise=True, motion_only=True)
  assert torch.equal(
    motion["state"][:, 0].long() // 4, torch.arange(2).repeat_interleave(64)
  )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires MuJoCo Warp")
def test_patrol_clean_physics_and_history(monkeypatch):
  from supervisualmimic import recipes
  from supervisualmimic.scripts.common import create_env
  from supervisualmimic.stage2.environment import configure, noise_rows
  from supervisualmimic.stage2.train import PatrolTrainer
  from supervisualmimic.tasks import MAIN_TASK
  from supervisualmimic.tasks.terrain_env_cfgs import terrain_gencoord_env_cfg

  recipe = recipes.get("five-view")
  cfg = recipe.make_runner_cfg()
  ec = terrain_gencoord_env_cfg()
  recipe.prepare_env(ec)
  ec.seed = 42
  configure(ec, cfg)
  cfg.buffer_size = 32
  cfg.policy.batch_size = 8
  cfg.policy.horizon = 4
  wrapper = create_env(ec, 16, "cuda:0")
  try:
    env = wrapper.unwrapped
    runner = PatrolTrainer(wrapper, cfg, MAIN_TASK, "classroom-stage2-patrol", "cuda:0")
    wrapper.reset()
    mask = noise_rows(16, True, "cuda:0")
    model = env.sim.model
    nominal = env.sim.mj_model
    for field in ("body_ipos", "geom_friction"):
      actual = getattr(model, field)[:]
      reference = torch.as_tensor(
        getattr(nominal, field), device=actual.device, dtype=actual.dtype
      )
      torch.testing.assert_close(actual[~mask], reference.expand_as(actual[~mask]))
      assert ((actual[mask] - reference).abs().flatten(1).amax(1) > 1e-5).all()
    bias = env.scene["robot"].data.encoder_bias
    assert not bias[~mask].any() and bias[mask].abs().sum(1).min() > 0
    assert not env.action_manager.get_term("joint_pos").lag.any()
    runner._seed_sim_history()
    # Compare executed actions to the exact pre-exploration policy output.
    act_in_sim = runner._act_in_sim

    def check_actions(reading, actions):
      mean = runner.policy_learner.actor(reading.actor_td)
      torch.testing.assert_close(actions[~mask], mean[~mask])
      assert (actions[mask] != mean[mask]).any(dim=1).all()
      return act_in_sim(reading, actions)

    monkeypatch.setattr(runner, "_act_in_sim", check_actions)
    assert torch.equal(runner.noise_mask[:, 0], mask)
    vision = runner.policy_learner.actor.encoders["vision"]
    assert vision.mlp[0].in_features == 1188
    assert vision.fusion[0].out_features == 256
    with torch.inference_mode():
      for _ in range(6):
        obs = wrapper.get_observations()["actor"]
        assert torch.equal(runner._sim_history[~mask, -1], obs[~mask])
        assert not torch.equal(runner._sim_history[mask, -1], obs[mask])
        runner.step()
      world = runner.wm_env
      batch = world.sample_initial_states()
      world.reset(batch)
      clean = ~noise_rows(8, True, "cuda:0")
      assert torch.equal(clean, ~world.noise_mask[:, 0])
      assert batch["state_window"].shape[1] == 15
      assert torch.equal(
        world._past_sensors[clean], batch["sensor_window"][clean, -10:-1]
      )
      for feed in (runner._sim_feed, world._feed):
        assert (feed.last_lags.diff(dim=1) == 5).all()
      for _ in range(2):
        raw = world.representation.compute_actor_sensor(
          world.rep_state,
          world.sim_ctx,
          aux_state=world.aux_state,
          joint_state=world.joint_state,
          last_action=world.last_actions,
          noisy=False,
        )
        torch.testing.assert_close(world._latest_sensor[clean], raw[clean])
        assert not torch.equal(world._latest_sensor[~clean], raw[~clean])
        world.step(torch.zeros(8, 29, device="cuda:0"))
  finally:
    wrapper.close()
