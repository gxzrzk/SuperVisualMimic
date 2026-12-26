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


def test_training_patrol_mix_survives_resets_and_replay():
  from supervisualmimic.stage2.patrol import INACTIVE_ROUTE, PARK_XY, Patrol

  patrol = Patrol(4096, "cpu", 42)
  ids = torch.arange(4096)
  patrol.reset(ids, torch.zeros(4096, 2))
  assert patrol.stride == pytest.approx(1.5 * 0.02)
  active = patrol.route != INACTIVE_ROUTE
  assert active[:, :2].all()
  assert torch.equal(active[:, 2], active[:, 3])
  assert (~active[:, 2]).sum() == 1229
  assert active[:, 2].sum() == 2867
  assert (~active[:, 2]).reshape(4, -1).sum(1).tolist() == [307, 307, 308, 307]
  subset = ids[1::3]
  patrol.reset(subset, torch.zeros(len(subset), 2))
  assert torch.equal(patrol.route != INACTIVE_ROUTE, active)

  # Replay density comes from recorded routes, not sampled batch indices.
  rows = torch.tensor([1, 0, 4, 3])
  route = patrol.route[rows]
  lags = torch.tensor([[0, 5, 10]]).expand(4, -1)
  boxes = history_boxes(patrol.routes, route, patrol.origin[rows], rows + 30, lags)
  assert boxes.shape == (4, 3, 4, 10)
  assert (boxes[::2, :, 2:, :2] == PARK_XY).all()
  assert (boxes[1::2, :, :, :2].abs() < 5).all()
  assert (boxes[:, :, :2, :2].abs() < 5).all()


@pytest.mark.parametrize("count", [2, 3, 4])
def test_patrol_spawns_on_distinct_edges_with_random_destinations(count):
  from supervisualmimic.stage2.patrol import NETWORKS, Patrol, network_nodes

  ids = torch.arange(1024)
  patrol = Patrol(len(ids), "cpu", 42, count=count)
  robot = torch.zeros(len(ids), 2)
  patrol.reset(ids, robot)
  xy = patrol.boxes()[..., :2]
  sides = torch.stack(
    (xy[..., 0] == 4.16, xy[..., 0] == -4.16, xy[..., 1] == 4.37, xy[..., 1] == -4.37),
    dim=-1,
  )
  assert (sides.sum(-1) == 1).all()
  assert (sides.sum(1) <= 1).all()
  assert sides.any(0).all()
  assert not patrol.origin.any()
  trips = patrol.routes.trips(patrol.route)
  start = (trips[..., 0] // 14) % 8
  dest = (trips[..., 1] // 14) % 8
  for i in range(8):
    assert set(dest[start == i].tolist()) == set(range(8)) - {i}

  # Reset only selected worlds with the main robot right at a patrol endpoint.
  old = patrol.route.clone()
  patrol.age.fill_(10)
  nodes = torch.tensor([network_nodes(*dims)[:8] for dims in NETWORKS]).reshape(-1, 2)
  robot = nodes.repeat(32, 1)
  patrol.reset(ids[::2], robot)
  assert (patrol.boxes()[::2, :, :2] - robot[:, None]).norm(dim=-1).min() >= 1.2
  assert torch.equal(old[1::2], patrol.route[1::2])
  assert (patrol.age[1::2] == 10).all() and not patrol.age[::2].any()


def test_speed_wrap_history_and_overlap():
  routes = Routes("cpu")
  ids = torch.arange(2)[:, None]
  phase = torch.arange(2100) * STRIDE
  xy, yaw = routes.pose(ids, phase)
  step = xy.diff(dim=1).norm(dim=-1)
  # A control interval straddling a corner or reversal has a shorter chord.
  assert step.max() <= STRIDE + 1e-5
  assert (step[yaw.diff(dim=1) == 0] - STRIDE).abs().max() < 1e-5
  period = 2 * routes.length[routes.trips(ids)].sum(-1)
  torch.testing.assert_close(xy, routes.pose(ids, phase + period)[0], atol=5e-5, rtol=0)
  age = torch.tensor([1, 15])
  lag = torch.tensor([[3, 5, 7], [4, 6, 8]])
  boxes = history_boxes(routes, ids.expand(-1, 2), torch.zeros(2, 2), age, lag)
  torch.testing.assert_close(boxes[:, :, 0], boxes[:, :, 1])
  torch.testing.assert_close(boxes[..., 2], torch.full_like(boxes[..., 2], 0.89))
  size = torch.tensor([0.50, 0.56, 1.38])
  torch.testing.assert_close(boxes[..., 7:], size.expand_as(boxes[..., 7:]))
  torch.testing.assert_close(
    boxes[:, :, :1, :2].squeeze(2), xy[ids, (age[:, None] - lag).clamp_min(0)]
  )


def test_indoor_routes_follow_shortest_paths_and_reverse_at_all_endpoints():
  from supervisualmimic.stage2.patrol import NETWORKS, network_nodes, path_nodes

  routes = Routes("cpu")
  for network, dims in enumerate(NETWORKS):
    nodes = torch.tensor(network_nodes(*dims))
    for start in range(8):
      for choice in range(14):
        end = (start + 1 + choice // 2) % 8
        path = path_nodes(start, choice)
        assert path[0] == start and path[-1] == end
        assert all(i >= 8 for i in path[1:-1])
        assert len(path) == 3 + min(
          (start // 2 - end // 2) % 4, (end // 2 - start // 2) % 4
        )
        points = nodes[path]
        edges = points.diff(dim=0)
        assert ((edges == 0).sum(1) == 1).all()
        distances = edges.abs().sum(1)
        phases = torch.cat((torch.zeros(1), distances.cumsum(0)))
        route = torch.tensor(network + 2 * start + 16 * choice)
        xy, _ = routes.pose(route, phases)
        torch.testing.assert_close(xy, points)
        length = routes.length[routes.trips(route)[0]]
        xy, yaw = routes.pose(route, length + torch.tensor([-0.01, 0.0, 0.01]))
        torch.testing.assert_close(xy[0], xy[2])
        torch.testing.assert_close(xy[1], nodes[end])
        assert (yaw[0] - yaw[1]).cos() < -0.999
        assert yaw[1] == yaw[2]


def test_patrol_hulls_pass_through_one_another_but_stop_main_robot():
  spec = parkour_g1_robot_cfg().spec_fn()
  add_scene(spec, "")
  m = spec.compile()
  d = mj.MjData(m)
  hulls = {m.geom(name).id for name in HULLS}
  assert m.nq == 36 and m.nmocap == 4
  np.testing.assert_allclose(d.mocap_pos[:, 2], 0.89)
  d.mocap_pos[:, :2] = 1.5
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
    for i in feet:
      mesh = m.mesh(m.geom_dataid[i])
      start = mesh.vertadr[0]
      vertices = m.mesh_vert[start : start + mesh.vertnum[0]]
      z = vertices @ d.geom_xmat[i].reshape(3, 3)[2] + d.geom_xpos[i, 2]
      assert z.min() == pytest.approx(0.20, abs=1e-4)
  d.qpos[:2] = 1.5
  mj.mj_forward(m, d)
  assert {g for c in d.contact for g in c.geom if g in hulls} == hulls
  assert not any(hulls == set(c.geom) for c in d.contact)


@pytest.mark.skipif(
  not (paths.data_dir() / "dodge_v2/train/leap").is_dir(),
  reason="requires local clips",
)
def test_vision_command_is_independent_of_patrol_and_depth_is_not():
  p = PatrolPlayback()
  assert p.offsets == (0, 5, 10)
  assert p.images.maxlen == 15
  t = p.teacher
  assert len(t.db.names) == len(
    list((paths.data_dir() / "dodge_v2/train").rglob("*.npz"))
  )
  assert len(t.matcher.alternatives) == sum(
    name.startswith(("sidestep__", "jump__")) for name in t.db.names
  )
  orig = t.command.clone()
  goal = t.nav.state.final_goal.clone()
  dyn = p.scene_boxes()
  assert dyn.shape == (1, 4, 10)
  assert t.patrol.stride == pytest.approx(1.2 * 0.02)
  expected = t.patrol.routes.boxes(t.patrol.route, t.patrol.phase + 1.2 * 0.02)
  torch.testing.assert_close(p.scene_boxes(1), expected)
  assert p.model.nmocap == 4
  assert all(p.model.geom(f"patrol_{i}_hull").id in p.furniture for i in range(1, 5))
  np.testing.assert_allclose(p.data.mocap_pos, dyn[0, :, :3])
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
  assert b.shape == (1, 18434)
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
  not (paths.data_dir() / "dodge_v2/train/leap").is_dir(),
  reason="requires local clips",
)
def test_prepare_can_cancel_before_regular_match_but_flight_and_recovery_cannot():
  from supervisualmimic.stage2.teacher import DodgeTeacher, State
  from supervisualmimic.teacher.controller import align

  t = DodgeTeacher(3, patrol_count=2)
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
  # Cancelling may now enter a grounded turn, which shares AIRBORNE.
  assert t.kind[0] != 2
  assert t.state[0] == (
    State.AIRBORNE if m.turn_clip[t.db.clip[t.frame[0]]] else State.NORMAL
  )
  assert t.state[1:].tolist() == [State.AIRBORNE, State.RECOVERY]
  assert not m.takeoffs.any()
  assert m.cancelled.tolist() == [1, 0, 0]
  current = t.frame.clone()
  t._match(t.ids, t.pose, t.db.dq[current], torch.zeros(3, 2), None)
  assert torch.equal(t.frame[1:], current[1:])
  t.reset(torch.tensor([0]))
  assert m.cancelled.tolist() == [0, 0, 0]
  assert torch.equal(t.frame[1:], current[1:])


@pytest.mark.skipif(
  not (paths.data_dir() / "dodge_v2/train/leap").is_dir(),
  reason="requires local clips",
)
def test_settled_wait_and_pivot_resume(monkeypatch):
  """Exercise a crossing, settled wait and subsequent pivot on the indoor network."""
  from supervisualmimic.stage2.teacher import DodgeTeacher, State
  from supervisualmimic.terrain.command import heading_of

  t = DodgeTeacher(64, seed=42, patrol_count=2)
  row = 55
  reset = t.patrol.reset

  def crossing(ids, robot):
    reset(ids, robot)
    # Replay the original mid-route crossing independently of spawn sampling.
    t.patrol.route[row] = torch.tensor([79999607184390380, 113890551144976790])
    t.patrol.origin[row] = torch.tensor([1.6920899, 6.7192254])

  monkeypatch.setattr(t.patrol, "reset", crossing)
  t.reset()
  m = t.matcher
  assert m.quiet[m.rest].all()
  ids = torch.tensor([row])
  stationary = []
  # Wait through the second pass. It clears the new 1.35 m release
  # radius at tick 130, then allow one transition and ten pivot frames.
  for tick in range(1, 151):
    t.step(ids=ids)
    if tick == 120:
      assert m.waiting[row] and m.nudge_end[row] == 0
    if tick == 130:
      assert not m.waiting[row] and m.nudge_end[row] == -1
    if 42 <= tick < 72:
      assert m.waiting[row] and t.db.support[t.frame[row]].all()
      assert t.state[row] == State.NORMAL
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
  torch.testing.assert_close(obs[0, :, 2:], torch.tensor([[-0.5, -1.0]]).expand(2, 2))
  torch.testing.assert_close(
    obs[1], obs[0, :, [1, 0, 3, 2]] * torch.tensor([1, -1, 1, -1])
  )


def test_welsch_latent_bc_value_and_gradient():
  from tensordict import TensorDict

  from supervisualmimic.models import MultiEncoderAE
  from supervisualmimic.tasks.task_spec import TaskSpec

  specs = [
    TaskSpec(name, 2, None, normalize_goal=False) for name in ("motion", "vision")
  ]
  actor = MultiEncoderAE(
    2, 1, specs, {"motion": 0.5, "vision": 0.5}, 2, (), 0.35, 1, latent_bc_sigma=0.4
  )
  with torch.no_grad():
    for encoder in actor.encoders.values():
      encoder[0].weight.copy_(torch.eye(2))
      encoder[0].bias.zero_()
  z = torch.tensor([[0.0, 0.0], [0.2, 0.6], [0.99, 0.99]])
  goal = torch.cat((torch.zeros_like(z), z.atanh()))
  obs = TensorDict(
    {"goal_motion": -goal, "goal_vision": goal, "history": torch.zeros(6, 1, 2)},
    batch_size=[6],
  )
  actor(obs)
  loss = actor.auxiliary_loss()
  attenuation = torch.exp(-(2 * z).square().mean(-1) / 0.32)
  torch.testing.assert_close(loss[:3], torch.zeros(3))
  torch.testing.assert_close(loss[3:], 0.112 * (1 - attenuation))
  loss.sum().backward()
  expected = 0.35 * attenuation[:, None] * (2 * z) * (1 - z.square())
  torch.testing.assert_close(actor.encoders["vision"][0].bias.grad, expected.sum(0))
  assert all(p.grad is None for p in actor.encoders["motion"].parameters())
  assert all(p.grad is None for p in actor.decoder.parameters())


@pytest.mark.parametrize("latent_weight", [0.0, 0.35])
def test_vision_action_bc_matches_same_state_and_isolates_gradients(latent_weight):
  from tensordict import TensorDict

  from supervisualmimic.models import MultiEncoderAE, SpatioTemporalDepthEncoder
  from supervisualmimic.tasks.task_spec import TaskSpec

  specs = [
    TaskSpec("motion", 5, None),
    TaskSpec(
      "vision",
      194,
      None,
      normalize_goal=False,
      build_encoder=lambda obs, hist, dims, latent: SpatioTemporalDepthEncoder(
        (8, 8), 2, obs, hist, dims, latent, 8, 1, 3
      ),
    ),
  ]
  actor = MultiEncoderAE(
    3,
    29,
    specs,
    {"motion": 0.5, "vision": 0.5},
    4,
    (16,),
    latent_weight,
    2,
    latent_bc_sigma=0.4,
    action_bc_weight=0.25,
  )
  obs = TensorDict(
    {
      "history": torch.randn(6, 2, 3, requires_grad=True),
      "goal_motion": torch.randn(6, 5, requires_grad=True),
      "goal_vision": torch.randn(6, 194, requires_grad=True),
    },
    batch_size=[6],
  )
  calls = []
  hook = actor.decoder.register_forward_hook(lambda *args: calls.append(1))
  with torch.inference_mode():
    collected = actor(obs)
    assert actor.training and not actor.auxiliary_loss().any()
  hook.remove()
  assert len(calls) == 1
  actions = actor(obs)
  torch.testing.assert_close(collected, actions)
  loss = actor.auxiliary_loss()
  with torch.no_grad():
    h = actor.obs_normalizer(obs["history"][3:])
    goal = actor.goal_normalizers["motion"](obs["goal_motion"][3:])
    anchor = actor.encoders["motion"](goal).tanh()
    z = actor.encoders["vision"](obs["goal_vision"][3:], h).tanh()
    target = actor.decoder(torch.cat((anchor, h.flatten(1)), 1))
    mse = (actions[3:] - target).square().mean(1)
    welsch = 0.32 * (1 - torch.exp(-(z - anchor).square().mean(1) / 0.32))
  torch.testing.assert_close(loss[3:], latent_weight * welsch + 0.25 * mse)
  assert not loss[:3].any()
  assert set(actor.auxiliary_stats()) == {"bc_loss"}
  loss.sum().backward()
  assert actor.encoders["vision"].stem[0].weight.grad.abs().sum() > 0
  assert all(p.grad is None for p in actor.encoders["motion"].parameters())
  assert all(p.grad is None for p in actor.decoder.parameters())
  assert all(v.grad is None for v in obs.values())
  actions.square().mean().backward()
  assert actor.decoder[0].weight.grad.abs().sum() > 0


def test_stage2_spatiotemporal_features_and_gradients():
  from supervisualmimic.models import SpatioTemporalDepthEncoder

  encoder = SpatioTemporalDepthEncoder((32, 48), 2, 93, 10, (64,), 32, 256, 4, 3)
  images = torch.randn(2, 4, 3, 32, 48, requires_grad=True)
  command = torch.randn(2, 2)
  history = torch.randn(2, 10, 93, requires_grad=True)
  goal = torch.cat((images.flatten(1), command), 1)
  embedding = encoder.embed(goal)
  swapped = encoder.embed(torch.cat((images[:, :, [0, 2, 1]].flatten(1), command), 1))
  views = embedding[:, :-2].reshape(2, 4, 96)
  reversed_views = swapped[:, :-2].reshape(2, 4, 96)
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

  recipe = recipes.get("four-view")
  cfg = recipe.make_runner_cfg()
  env = terrain_gencoord_env_cfg()
  recipe.prepare_env(env)
  if joint:
    configure(env, cfg)
  else:
    configure(env, cfg, joint=False)
  assert cfg.tasks.vision.enabled == joint
  assert cfg.slot_mix == ({"motion": 0.5, "vision": 0.5} if joint else {"motion": 1.0})
  assert cfg.latent_bc_weight == (0.35 if joint else 0.0)
  assert cfg.latent_bc_sigma == (0.4 if joint else None)
  assert cfg.action_bc_weight == (0.25 if joint else 0.0)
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


@pytest.mark.parametrize("motion_only,groups", [(False, 4), (True, 2)])
def test_patrol_uniform_starts_within_noise_groups(motion_only, groups):
  from tensordict import TensorDict

  from supervisualmimic.replay_buffer import FieldSpec
  from supervisualmimic.stage2.train import PatrolReplay

  schema = {k: FieldSpec(1) for k in ("actor_obs", "state", "teacher_command")}
  schema.update({k: FieldSpec(dtype=torch.bool) for k in ("terminated", "truncated")})
  replay = PatrolReplay(schema=schema, num_envs=8, buffer_size=6)
  rows = torch.arange(8).float()[:, None]
  end = torch.zeros(8, dtype=torch.bool)
  for step in range(8):
    replay.store_reference(torch.zeros_like(replay.windows[:, 0]))
    replay.insert(
      TensorDict(
        dict(
          actor_obs=rows,
          state=rows,
          teacher_command=torch.full_like(rows, step),
          terminated=end,
          truncated=end,
        ),
        batch_size=[8],
      )
    )

  # After wraparound, steps 2..7 remain. A two-step horizon allows starts 2..5.
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(42)
    batch = replay.starts(2, 4096, 2, split_noise=True, motion_only=motion_only)
  row = batch["state"][:, 0].long()
  start = batch["commands"][:, 0, 0].long()
  assert torch.equal(
    row // (8 // groups), torch.arange(groups).repeat_interleave(4096 // groups)
  )
  assert ((start >= 2) & (start <= 5)).all()
  counts = (row * 4 + start - 2).bincount(minlength=32)
  assert ((counts - 128).abs() < 55).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires MuJoCo Warp")
def test_patrol_clean_physics_and_history(monkeypatch):
  from supervisualmimic import recipes
  from supervisualmimic.scripts.common import create_env
  from supervisualmimic.stage2.environment import configure, noise_rows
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
  wrapper = create_env(ec, 16, "cuda:0")
  try:
    env = wrapper.unwrapped
    runner = PatrolTrainer(wrapper, cfg, MAIN_TASK, "classroom-stage2-patrol", "cuda:0")
    wrapper.reset()
    p = runner.motion_cmd.teacher.patrol
    assert ((p.route >= 0).sum(1) == 2).nonzero().flatten().tolist() == [
      1,
      4,
      8,
      11,
      14,
    ]
    torch.testing.assert_close(env.sim.data.mocap_pos[:], p.boxes()[..., :3])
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


def test_body_clearance_accounts_for_facing_and_patrol_ground_gap():
  from supervisualmimic.stage2.clearance import box_risk

  # Identical root at y=0.5. Only the broadside shoulder clips the box.
  points = torch.tensor(
    [
      [[0.0, 0.26, 1.1], [0.0, 0.74, 1.1]],
      [[-0.24, 0.5, 1.1], [0.24, 0.5, 1.1]],
      [[0.0, 0.0, 0.10], [0.0, 0.0, 0.10]],
      [[0.0, 0.0, 1.7], [0.0, 0.0, 1.7]],
    ]
  )
  gap, area = box_risk(points, torch.tensor([0.04, 0.04]))
  torch.testing.assert_close(gap, torch.tensor([-0.06, 0.18, 0.06, 0.08]))
  assert 0 < area[0] < 0.15 and not area[1:].any()


def test_turn_tiers_and_least_overlap_fallback():
  from supervisualmimic.stage2.clearance import BUFFER
  from supervisualmimic.stage2.teacher import State, select_candidate, turn_priority

  assert len(State) == 4
  gap = -BUFFER - torch.tensor([0.01, 0.04, 0.11, 0.01, 0.04])
  area = torch.tensor([0.05, 0.12, 0.13, 0.42, 0.12])
  urgent = torch.tensor([False, False, False, False, True])
  assert turn_priority(gap, area, urgent).tolist() == [1, 2, 3, 3, 3]
  score = torch.zeros(1, 2)
  choice = select_candidate(
    score,
    torch.tensor([[2, 3]]),
    torch.ones_like(score, dtype=torch.bool),
    score,
    -torch.ones_like(score),
    score,
    torch.tensor([[0.6, 0.1]]),
  )
  assert choice.item() == 1


def test_turn_sweep_and_second_patrol_are_checked():
  from supervisualmimic.stage2.clearance import BodyClearance
  from supervisualmimic.stage2.teacher import GAMMA

  # Only the middle frame intersects, and only with patrol 2 rotated by 90°.
  body = BodyClearance.__new__(BodyClearance)
  body.offsets = torch.tensor([[[0.0, 0.0, 1.0]], [[0.32, 0.0, 1.0]]])
  body.radii = torch.tensor([0.04])
  body.extent = torch.tensor([0.04, 0.36])
  frames = torch.tensor([[[0, 1, 0]]])
  root = torch.zeros(1, 1, 3, 2)
  patrol = torch.tensor([[[[4.0, 0.0], [0.63, 0.0]]]]).expand(1, 3, 2, 2)
  yaw = torch.zeros(1, 3, 2)
  yaw[..., 1] = torch.pi / 2
  inputs = (root, frames, torch.zeros(1, 1), body.offsets[None, :1], torch.zeros(1))
  residual, gap, area, hit = body.evaluate(*inputs, patrol, yaw, GAMMA)
  assert hit.item() == 1 and residual.item() < 0 and area.item() > 0
  assert gap.item() < 0
  assert body.evaluate(*inputs, patrol, yaw * 0, GAMMA)[3].item() == 3


@pytest.mark.skipif(
  not (paths.data_dir() / "dodge_v2/train/leap").is_dir(),
  reason="requires local clips",
)
def test_grazing_pass_turns_and_head_on_conflict_displaces(monkeypatch):
  from supervisualmimic.stage2.teacher import DodgeTeacher, State
  from supervisualmimic.teacher.controller import align

  t = DodgeTeacher(2, patrol_count=2)
  t.reset()
  m, db = t.matcher, t.db
  t.start[:] = db.valid[m.rest]
  root = t.pose.clone()
  root[:, :2] = 1.5
  root[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
  t.plan[:] = align(db, t.start, root)
  t.last_pose[:] = t.pose
  t.nav.state.waypoint[:] = torch.tensor([3.7, 1.5])
  t.nav.state.final_goal[:] = t.nav.state.waypoint
  t.nav.state.command[:] = torch.tensor([0.0, 0.8])
  t.patrol.origin.zero_()
  t.patrol.route[:, 0] = torch.arange(2)

  def passing(route, phase):
    xy = phase.new_zeros((*phase.shape, 2))
    xy[..., 0] = 2.9 - phase
    xy[:, :, 0, 1] = torch.tensor([2.065, 1.5])[route[:, :, 0]]
    xy[:, :, 1, 1] = 4
    return xy, torch.full_like(phase, torch.pi)

  monkeypatch.setattr(t.patrol.routes, "pose", passing)
  t._match(t.ids, t.pose, db.dq[t.frame], torch.zeros(2, 2), None)
  assert t.state[0] == State.AIRBORNE and t.kind[0] == 0 and m.tier[0] == 1
  assert t.kind[1] in (1, 2) and m.tier[1] >= 2
  assert not m.unsafe.any()
  t.step()
  assert not m.takeoffs[0] and not m.cooldown[0]


def test_comfort_step_hold_release_and_reset(monkeypatch):
  from supervisualmimic.stage2.imagination import ImaginedTeacher, teacher_context
  from supervisualmimic.stage2.teacher import (
    MAX_NUDGE_DISTANCE,
    MIN_NUDGE_DISTANCE,
    DodgeTeacher,
  )
  from supervisualmimic.terrain.command import heading_of

  t = DodgeTeacher(4, seed=42, patrol_count=1)
  t.reset()
  xy = t.pose[:, :2].clone()
  yaw = heading_of(t.pose[:, 3:7])
  forward = torch.stack((yaw.cos(), yaw.sin()), 1)
  left = torch.stack((-yaw.sin(), yaw.cos()), 1)
  # Safe crossing, comfortable crossing, receding patrol, unsafe crossing.
  gap = torch.tensor([0.90, 1.23, 0.91, 0.5])
  initial = torch.tensor([-1.35, -1.35, 0.1, -1.35])

  def crossing(route, phase):
    r = route.expand_as(phase)
    pos = xy[r] + forward[r] * gap[r][..., None]
    return pos + left[r] * (initial[r] + phase)[..., None], yaw[r] + torch.pi / 2

  def setup(ids, robot):
    t.patrol.age[ids] = 0
    t.patrol.route[ids, 0] = ids
    t.patrol.origin[ids] = 0

  monkeypatch.setattr(t.nav, "reset", lambda ids: (xy[ids], yaw[ids]))
  monkeypatch.setattr(t.patrol, "reset", setup)
  monkeypatch.setattr(t.patrol.routes, "pose", crossing)
  t.reset()
  m = t.matcher
  assert (m.nudge_end > 0).tolist() == [True, False, False, False]
  imagined = ImaginedTeacher(t, 4)
  imagined._restore(t.ids, teacher_context(t))
  torch.testing.assert_close(imagined.teacher.matcher.nudge_end, m.nudge_end)
  positions = []
  for tick in range(1, 81):
    t.step()
    positions.append(t.pose[0, :2].clone())
    if 20 <= tick <= 45:
      assert m.waiting[0] and m.nudge_end[0] == 0
    assert not m.unsafe[0]
  delta = torch.stack(positions) - xy[0]
  assert delta[:45].norm(dim=-1).max() <= MAX_NUDGE_DISTANCE
  assert delta[44].norm() >= MIN_NUDGE_DISTANCE
  assert delta[44] @ forward[0] < -0.04
  assert (delta[30:45] - delta[30]).norm(dim=-1).max() < 0.01
  assert m.nudge_end[0] == -1 and not m.waiting[0]
  m.nudge_end[:2] = 0
  t.reset(t.ids[1:2])
  assert m.nudge_end[:2].tolist() == [0, -1]


def test_safe_nudge_finishes_below_warning_radius_but_unsafe_one_yields():
  from supervisualmimic.stage2.teacher import comfort_choice

  # The first three rows have a passing patrol 75 cm away. The remaining
  # two test the release threshold with no other patrol approaching.
  gap = torch.tensor([0.75, 0.75, 0.75, 1.34, 1.36])
  patrol = torch.zeros(5, 31, 1, 2)
  patrol[:, :, 0, 0] = gap[:, None]
  root = torch.zeros(5, 3, 31, 2)
  safe = torch.ones(5, 3, dtype=torch.bool)
  safe[1, 0] = False
  safe[2, :2] = False
  continuing = torch.zeros_like(safe)
  continuing[:, 0] = True
  quiet = torch.zeros_like(safe)
  quiet[:, 1] = True
  best, start, keep, hold = comfort_choice(
    torch.tensor([1, 1, 2, 0, 0]),
    root,
    patrol,
    patrol.norm(dim=-1),
    safe,
    quiet,
    continuing,
    slice(2, 3),
    torch.full((5,), 10),
    torch.tensor([20, 20, 20, 0, 0]),
    torch.zeros(5, dtype=torch.bool),
    root[:, :, 0, 0],
  )
  assert not start.any()
  assert keep.tolist() == [True, False, False, False, False]
  assert hold.tolist() == [False, True, False, True, False]
  assert best.tolist() == [0, 1, 2, 1, 0]
