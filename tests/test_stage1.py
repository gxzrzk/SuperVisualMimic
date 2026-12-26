"""Regression checks for joint classroom training, navigation rewards and substep contacts."""

from types import SimpleNamespace

import pytest
import torch

from supervisualmimic import paths, recipes
from supervisualmimic.scripts.common import create_env
from supervisualmimic.stage1.environment import configure
from supervisualmimic.stage1.rewards import NavigationReward
from supervisualmimic.tasks.terrain_env_cfgs import terrain_gencoord_env_cfg


def classroom(terrain_probes=False):
  recipe = recipes.get("four-view")
  env = terrain_gencoord_env_cfg()
  recipe.prepare_env(env)
  env.seed = 42
  env.commands["motion"].motion_file = str(
    paths.data_dir() / "dodge_new/train/walk/*.npz"
  )
  cfg = recipe.make_runner_cfg()
  configure(env, cfg, terrain_probes=terrain_probes)
  return env, cfg


def test_joint_configuration():
  env, cfg = classroom()
  assert not cfg.enable_terrain_probes and not cfg.wm_terrain_features
  assert cfg.slot_mix == {"motion": 0.5, "vision": 0.5} and cfg.init_from is None
  assert list(env.observations["goal"].terms) == ["teacher_command"]
  assert list(env.rewards) == ["tracking"]
  assert "motion_end" not in env.terminations
  assert env.terminations["anchor_far"].params["threshold"] == recipes.ANCHOR_FAR
  assert cfg.latent_bc_weight == 0.1
  assert env.scene.terrain is None
  assert "box_fields" not in env.events


def test_velocity_history_and_stop():
  data = SimpleNamespace(soft_joint_pos_limits=torch.zeros(1, 29, 2))
  cmd = SimpleNamespace(
    terrain_table=torch.zeros(1, 18, 10),
    robot=SimpleNamespace(data=data),
    cfg=SimpleNamespace(body_names=["left_ankle_roll_link", "right_ankle_roll_link"]),
  )
  r = NavigationReward(cmd, 0.02)
  h = torch.zeros(2, r.window, 2)
  assert r.window == 15
  delta = torch.tensor([[0.02, 0.0], [-0.02, 0.0]])
  h, v = r.velocity(h, delta, torch.zeros(2), torch.ones(2))
  torch.testing.assert_close(v, torch.tensor([1.0, -1.0]))
  for _ in range(r.window):
    h, v = r.velocity(h, torch.zeros_like(delta), torch.zeros(2), torch.zeros(2))
  assert not h.any()
  assert (v == 1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires MuJoCo Warp")
def test_classroom_contact_and_timeout(monkeypatch):
  def forbidden(*args, **kwargs):
    pytest.fail("Navigation reward should be inactive")

  monkeypatch.setattr(NavigationReward, "__call__", forbidden)
  cfg, _ = classroom()
  if not list((paths.data_dir() / "dodge_new/train/walk").glob("*.npz")):
    pytest.skip("requires local walk clips")
  wrapper = create_env(cfg, 4, "cuda:0")
  env = wrapper.unwrapped
  try:
    env.reset()
    c = env.command_manager.get_term("motion")
    assert c.direction.shape == (4, 2)
    from supervisualmimic.stage1.reference import motion_goal

    root = env.sim.data.qpos[:, :7]
    torch.testing.assert_close(motion_goal(c.window, root), c.teacher.motion_goal(root))
    torch.testing.assert_close(c.direction, c.teacher.nav.state.command)
    assert not hasattr(c, "navigator")
    assert c.window.shape == (4, 11, 65)
    torch.testing.assert_close(c.anchor_pos_w, c.teacher.plan[:, 1, :3])
    env.episode_length_buf[1] = env.max_episode_length - 1
    robot = env.scene["robot"]
    state = torch.cat([robot.data.root_link_pose_w, robot.data.root_link_vel_w], -1)
    gid = env.sim.mj_model.geom("classroom_desk_01").id
    state[0, :2] = env.sim.data.geom_xpos[0, gid, :2]
    state[0, 2] = 0.95
    state[0, 3:7] = state.new_tensor([1.0, 0.0, 0.0, 0.0])
    state[0, 7:] = 0.0
    # Outside alone and outside with a low root. Both also test timeout precedence.
    state[2:, :3] = state.new_tensor([[6, 0, 0.85], [-6, 0, 0.3]])
    state[2:, 3:] = state[0, 3:]
    env.episode_length_buf[2:] = env.max_episode_length - 1
    robot.write_root_state_to_sim(state)
    env.scene.write_data_to_sim()
    env.sim.forward()
    _, reward, failed, truncated, _ = env.step(torch.zeros(4, 29, device=env.device))
    assert env.termination_manager.get_term("classroom_collision").tolist() == [
      True,
      False,
      False,
      False,
    ]
    assert failed.tolist() == [True, False, True, True]
    assert truncated.tolist() == [False, True, True, True]
    assert env.termination_manager.get_term("anchor_pos")[3]
    torch.testing.assert_close(reward, c.score * env.step_dt)
    assert (reward > -1).all()
    assert not c.teacher.cursor.any()
  finally:
    wrapper.close()


def test_coincident_waypoint_has_finite_gradient():
  from supervisualmimic.navigation import NavigationCfg
  from supervisualmimic.navigation.turn_control import navigation_command

  xy = torch.zeros(2, 2, requires_grad=True)
  yaw = torch.zeros(2, requires_grad=True)
  waypoint = torch.zeros_like(xy)
  command, scale = navigation_command(
    NavigationCfg(), xy, yaw, waypoint, waypoint, waypoint, torch.tensor([True, False])
  )
  (command.sum() + scale.sum()).backward()
  assert torch.isfinite(xy.grad).all()
  assert torch.isfinite(yaw.grad).all()


def test_classroom_terrain_probes_opt_in():
  _, cfg = classroom(terrain_probes=True)
  assert cfg.enable_terrain_probes and cfg.wm_terrain_features
  tracker = recipes.get("tracker").make_runner_cfg()
  assert tracker.enable_terrain_probes and tracker.wm_terrain_features


@pytest.mark.parametrize("share_fk", [False, True])
def test_shared_tracking_soft_termination_and_hard_boundaries(share_fk):
  from supervisualmimic.representations import StateRepresentation
  from supervisualmimic.stage1.runner import JointWorld

  n = 8
  root = torch.zeros(n, 7)
  root[:, 2:4] = torch.tensor([0.8, 1.0])
  root[[1, 5], 2] = 0.55
  root[2, 0] = 5.1
  root[6, 0] = 2.0
  root.requires_grad_()
  action = torch.zeros(n, 29)
  world = object.__new__(JointWorld)
  world._anchor_index = 0
  world._anchor_pos_threshold = 0.25
  world._anchor_ori_threshold = 0.8
  world._anchor_far_threshold = 1.0
  world._termination_softness = 0.05
  world._delayed = False
  world._classroom_inputs = None
  world.terrain_feat = None
  world.t = 0
  world.last = torch.ones(n)
  world.last[[3, 7]] = 0
  world.boxes = torch.tensor([[[2.0, 0, 0.8, 1, 0, 0, 0, 0.5, 0.5, 0.5]]])
  world.radii = torch.tensor([0.13])
  pos = root.detach()[:, None, :3].clone()
  pos[:, :, 2] = 0.8
  vel = torch.zeros_like(pos)
  world._ref_body_state = (pos, root.detach()[:, None, 3:7], vel, vel)
  world.dynamics = lambda *args: (root, action)

  class Rep:
    dt = 0.02
    _soft_joint_pos_limits = torch.zeros(29, 2)
    compute_wm_reward_from_reference = (
      StateRepresentation.compute_wm_reward_from_reference
    )

    def joint_state(self, rep):
      return rep.repeat(1, 2)

    calls = 0

    def world_frame_bodies(self, aux, rep):
      self.calls += 1
      return aux[:, None, :3], torch.eye(3).repeat(n, 1, 1, 1), vel, vel

  world.representation = Rep()
  if share_fk:
    world.body_fk = world.representation.world_frame_bodies
  *_, done, reward = world._wm_step(action, root, action, action, None)
  assert world.representation.calls == (1 if share_fk else 2)
  torch.testing.assert_close(reward[:4], reward[4:])
  torch.testing.assert_close(reward[[0, 2, 3, 4, 6, 7]], torch.full((6,), 0.1))
  torch.testing.assert_close(
    done, torch.tensor([0.0, 0.5, 1.0, 1.0, 0.0, 0.5, 1.0, 1.0])
  )
  done.sum().backward()
  assert (root.grad[[1, 5], 2] < 0).all()
  assert torch.isfinite(root.grad).all()


def test_collision_and_fall_cost_only_once():
  from supervisualmimic.tasks.classroom_rewards import Rewards

  zero = torch.zeros(4)
  collision = torch.tensor([False, True, False, True])
  fall = torch.tensor([False, False, True, True])
  terms = Rewards(zero, zero, zero, zero, zero, collision, collision)
  assert (terms.total() * 0.02).tolist() == [0, -4, 0, -4]
  assert (terms.total(fall) * 0.02).tolist() == [0, -4, -4, -4]


def test_bc_only_updates_vision_on_vision_rows():
  from tensordict import TensorDict

  from supervisualmimic.models import HistoryGoalEncoder, MultiEncoderAE
  from supervisualmimic.stage1.joint import VisionPolicy
  from supervisualmimic.tasks.task_spec import TaskSpec

  class Visual(HistoryGoalEncoder):
    def __init__(self):
      super().__init__()
      self.linear = torch.nn.Linear(8, 4)

    def embed(self, goal):
      return goal

    def head(self, goal, history):
      return self.linear(torch.cat((goal, history.flatten(1)), 1))

  actor = MultiEncoderAE(
    obs_dim=3,
    action_dim=2,
    history_length=2,
    latent_dim=4,
    hidden_dims=(8,),
    latent_bc_weight=1.0,
    slot_mix={"motion": 0.5, "vision": 0.5},
    task_specs=[
      TaskSpec("motion", 5, None),
      TaskSpec(
        "vision",
        2,
        None,
        build_encoder=lambda *args: Visual(),
        normalize_goal=False,
      ),
    ],
  )
  obs = dict(
    history=torch.randn(4, 2, 3, requires_grad=True),
    goal_motion=torch.randn(4, 5, requires_grad=True),
    goal_vision=torch.randn(4, 2),
  )
  obs = TensorDict(obs, batch_size=[4])
  actions = actor(obs)
  torch.testing.assert_close(
    actions[2:], VisionPolicy(actor)(obs["goal_vision"][2:], obs["history"][2:])
  )
  loss = actor.auxiliary_loss()
  assert not loss[:2].any() and (loss[2:] > 0).all()
  changed = obs.clone()
  changed["goal_motion"][2:] += 5
  torch.testing.assert_close(actor(changed), actions)
  assert not torch.allclose(actor.auxiliary_loss()[2:], loss[2:])
  loss.sum().backward()
  assert actor.encoders["vision"].linear.weight.grad.abs().sum() > 0
  assert all(
    p.grad is None
    for module in (actor.encoders["motion"], actor.decoder)
    for p in module.parameters()
  )
  assert all(v.grad is None or not v.grad.any() for v in obs.values())


def test_balanced_replay_clamps_after_reset():
  from tensordict import TensorDict

  from supervisualmimic.replay_buffer import FieldSpec
  from supervisualmimic.stage1.joint import JointReplay

  schema = {name: FieldSpec(dtype=torch.bool) for name in ("terminated", "truncated")}
  schema.update(
    {name: FieldSpec(1) for name in ("state", "actor_obs", "teacher_command")}
  )
  replay = JointReplay(schema=schema, num_envs=4, buffer_size=4)
  for i in range(6):
    row = torch.arange(4)[:, None].float()
    replay.store_reference(torch.full_like(replay.windows[:, 0], i))
    replay.insert(
      TensorDict(
        dict(
          state=row,
          actor_obs=row,
          teacher_command=row * 0 + i,
          terminated=torch.full((4,), i == 3),
          truncated=torch.zeros(4, dtype=torch.bool),
        ),
        batch_size=[4],
      )
    )
  batch = replay.starts(2, 8, 3)
  assert (batch["state"][:4] < 2).all() and (batch["state"][4:] >= 2).all()
  assert (batch["last"] == 1).all()
  assert batch["commands"][0, :, 0].tolist() == [2, 3, 3, 3]
  assert batch["reference"][0, :, 0, 0].tolist() == [2, 3, 3, 3]
  torch.testing.assert_close(
    batch["reference"][:, :, 0, 0].float(), batch["commands"][:, :, 0]
  )
