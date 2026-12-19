"""Regression checks for stage boundaries, navigation rewards and substep contacts."""

from types import SimpleNamespace

import pytest
import torch

from supervisualmimic import paths, recipes
from supervisualmimic.scripts.common import create_env
from supervisualmimic.stage1.environment import configure
from supervisualmimic.stage1.rewards import NavigationReward
from supervisualmimic.tasks.terrain_env_cfgs import terrain_gencoord_env_cfg


def classroom():
  recipe = recipes.get("five-view")
  env = terrain_gencoord_env_cfg()
  recipe.prepare_env(env)
  env.seed = 42
  env.commands["motion"].motion_file = str(
    paths.data_dir() / "dodge_new/train/walk/*.npz"
  )
  cfg = recipe.make_runner_cfg()
  configure(env, cfg, SimpleNamespace(checkpoint="tracker"))
  return env, cfg


def test_no_reference_goal_or_termination():
  env, cfg = classroom()
  assert cfg.slot_mix["vision"] == 1
  assert list(env.observations["goal"].terms) == ["navigation"]
  assert list(env.rewards) == ["navigation"]
  assert "motion_end" not in env.terminations
  assert "anchor_far" not in env.terminations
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
def test_classroom_contact_and_timeout():
  cfg, _ = classroom()
  if not list((paths.data_dir() / "dodge_new/train/walk").glob("*.npz")):
    pytest.skip("requires local walk clips")
  wrapper = create_env(cfg, 2, "cuda:0")
  env = wrapper.unwrapped
  try:
    env.reset()
    c = env.command_manager.get_term("motion")
    assert c.direction.shape == (2, 2)
    env.episode_length_buf[1] = env.max_episode_length - 1
    robot = env.scene["robot"]
    state = torch.cat([robot.data.root_link_pose_w, robot.data.root_link_vel_w], -1)
    gid = env.sim.mj_model.geom("classroom_desk_01").id
    state[0, :2] = env.sim.data.geom_xpos[0, gid, :2]
    state[0, 2] = 0.95
    state[0, 3:7] = state.new_tensor([1.0, 0.0, 0.0, 0.0])
    state[0, 7:] = 0.0
    robot.write_root_state_to_sim(state)
    env.scene.write_data_to_sim()
    env.sim.forward()
    c.previous.copy_(env.sim.data.qpos[:, :7])
    _, reward, failed, truncated, _ = env.step(torch.zeros(2, 29, device=env.device))
    assert c.terms.collision.tolist() == [True, False]
    assert failed.tolist() == [True, False]
    assert truncated.tolist() == [False, True]
    assert reward[0] < -3 and reward[1] > -1
    assert not c.history.any()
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
