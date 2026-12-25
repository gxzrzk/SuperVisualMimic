"""Check the two LP tasks, including the actual sensor-to-filter path."""

import math

import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.tasks.velocity.mdp.four_view import MOUNT, VIEWS, TorsoPattern


def test_projection():
  for yaw in VIEWS.values():
    origins, rays = TorsoPattern(yaw=yaw).generate_rays(None, "cpu")
    assert origins.shape == rays.shape == (1536, 3)
    torch.testing.assert_close(origins[0], torch.tensor(MOUNT))
    forward = torch.tensor([math.cos(yaw), math.sin(yaw), 0.0])
    left = torch.tensor([-math.sin(yaw), math.cos(yaw), 0.0])
    torch.testing.assert_close(rays.mean(0).div(rays.mean(0).norm()), forward)
    assert (rays[0] @ left) / (rays[0] @ forward) == pytest.approx(
      47 / 48 * math.tan(math.radians(50))
    )
    assert rays[0, 2] / (rays[0] @ forward) == pytest.approx(
      31 / 32 * math.tan(math.radians(55))
    )


@pytest.mark.parametrize("stage", [1, 2])
def test_depth4_task(stage):
  name = f"Mjlab-G1-Depth4-Stage{stage}"
  cfg = load_env_cfg(name)
  rl = load_rl_cfg(name)
  assert rl.actor.raycast_grid_size == (32, 48)
  assert rl.actor.raycast_history_length == 1
  assert not rl.actor.share_raycast_encoder
  assert rl.obs_groups["actor"] == ("actor", *VIEWS)
  assert rl.obs_groups["critic"] == ("critic",)
  assert cfg.commands["goal"].safety_velocity_envelope.enabled
  original = load_env_cfg("Mjlab-CircularGoal-Flat-G1Rw-Pure-v6")
  assert set(cfg.rewards) == set(original.rewards) | (
    {"body_collision", "feet_collision"} if stage == 2 else set()
  )
  for key, reward in original.rewards.items():
    assert cfg.rewards[key].weight == reward.weight
    assert cfg.rewards[key].func is reward.func
  assert not any(k.startswith("raycast") for k in cfg.observations)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Warp GPU integration")
@pytest.mark.parametrize("stage", [1, 2])
def test_depth4_reset_and_filter(stage):
  cfg = load_env_cfg(f"Mjlab-G1-Depth4-Stage{stage}", play=True)
  cfg.scene.num_envs = 4
  cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  try:
    obs, _ = env.reset()
    goal = env.command_manager.get_term("goal")
    state = goal.nav.state
    assert (env.scene.env_origins == 0).all()
    torch.testing.assert_close(
      goal.robot.data.root_link_pos_w[:, :2], state.segment_start
    )
    dist = (state.final_goal - state.segment_start).norm(dim=-1)
    assert ((dist >= 5 - 1e-5) & (dist <= 8 + 1e-5)).all()
    if stage == 1:
      torch.testing.assert_close(state.final_goal, state.waypoint)
    for key in VIEWS:
      assert obs[key].shape == (4, 1536)
      assert (obs[key].abs() <= 0.5).all()
      assert (obs[key].amax(-1) > obs[key].amin(-1)).all()
    keep = state.final_goal[1:].clone()
    env.reset(env_ids=torch.tensor([0], device=env.device))
    torch.testing.assert_close(state.final_goal[1:], keep)
    # Face the centre desk from the west at 55 cm, then rotate each view
    # towards it. The empty stage has no furniture at these coordinates.
    pose = goal.robot.data.root_link_pose_w.clone()
    pose[:, :2] = pose.new_tensor([-1.15, -0.4])
    angle = -pose.new_tensor(list(VIEWS.values())) / 2
    pose[:, 3:] = 0
    pose[:, 3] = angle.cos()
    pose[:, 6] = angle.sin()
    goal.robot.write_root_link_pose_to_sim(pose)
    env.sim.forward()
    env.sim.sense(dt=env.step_dt)
    raw = pose.new_tensor([[0.0, 1.3], [0.0, 1.3], [0.6, 0.5], [-0.6, 0.5]])
    goal.raw_command.copy_(raw)
    goal.after_sense()
    torch.testing.assert_close(goal.raw_command, raw)
    for i, key in enumerate(VIEWS):
      clearance = goal._get_raycast_clearance(key)[i].item()
      assert clearance == pytest.approx(0.55 if stage == 2 else 6.0, abs=0.025)
    if stage == 1:
      torch.testing.assert_close(goal.command, raw)
    else:
      assert goal.command[0, 1].item() == pytest.approx(0.30 / 0.55, abs=0.05)
      assert goal.command[1, 1] == 1.3
      pose[:, 0] = -0.95
      goal.robot.write_root_link_pose_to_sim(pose)
      env.sim.forward()
      env.sim.sense(dt=env.step_dt)
      goal.after_sense()
      assert (goal.command[2:, 0] == 0.0).all()
  finally:
    env.close()
