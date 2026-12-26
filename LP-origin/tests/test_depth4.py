"""Check the three LP tasks, including the actual sensor-to-filter path."""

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
    pitch = math.radians(15)
    horizontal = torch.tensor([math.cos(yaw), math.sin(yaw), 0.0])
    vertical = torch.tensor([0.0, 0.0, 1.0])
    forward = math.cos(pitch) * horizontal - math.sin(pitch) * vertical
    up = math.sin(pitch) * horizontal + math.cos(pitch) * vertical
    left = torch.tensor([-math.sin(yaw), math.cos(yaw), 0.0])
    torch.testing.assert_close(rays.mean(0).div(rays.mean(0).norm()), forward)
    assert (rays[0] @ left) / (rays[0] @ forward) == pytest.approx(
      47 / 48 * math.tan(math.radians(50))
    )
    assert (rays[0] @ up) / (rays[0] @ forward) == pytest.approx(
      31 / 32 * math.tan(math.radians(55))
    )


@pytest.mark.parametrize("stage", [1, 2, 3])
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
  base = ("CircularGoal-Flat", "ObstacleFlat-AStar", "ObstacleMildRough-AStar")[
    stage - 1
  ]
  original = load_env_cfg(f"Mjlab-{base}-G1Rw-Pure-v6")
  goal = cfg.commands["goal"]
  assert type(goal) is type(original.commands["goal"])
  assert goal.resampling_time_range == original.commands["goal"].resampling_time_range
  assert cfg.curriculum == original.curriculum
  assert cfg.rewards == original.rewards
  assert rl.experiment_name == "g1_depth4_v6"
  assert rl.max_iterations == (4500 if stage == 3 else 4000)
  if stage > 1:
    assert goal.path_planning.enabled
    assert goal.path_planning.centered_room == (stage == 3)
  if stage == 3:
    assert cfg.scene.terrain.terrain_generator.size == (10.0, 10.0)
  elif stage == 2:
    assert (
      cfg.scene.terrain.terrain_generator == original.scene.terrain.terrain_generator
    )
  assert not any(k.startswith("raycast") for k in cfg.observations)


@pytest.mark.parametrize("stage", [1, 2, 3])
@pytest.mark.parametrize(
  "device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
)
def test_depth4_reset_and_filter(stage, device):
  cfg = load_env_cfg(f"Mjlab-G1-Depth4-Stage{stage}", play=True)
  cfg.scene.num_envs = 4
  cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
  env = ManagerBasedRlEnv(cfg, device=device)
  try:
    obs, _ = env.reset()
    goal = env.command_manager.get_term("goal")
    for key in VIEWS:
      assert obs[key].shape == (4, 1536)
      assert (obs[key].abs() <= 0.5).all()
      assert (obs[key].amax(-1) > obs[key].amin(-1)).all()
    env.reset(env_ids=torch.tensor([0], device=env.device))
    for _ in range(3):
      env.step(torch.zeros(4, env.action_manager.total_action_dim, device=env.device))
    assert torch.isfinite(goal.command).all()
    if stage == 1:
      assert torch.any(goal.command[:, 1] > 0)
      return
    assert goal._path_planner._walls_in_range_count > 0
    assert env.scene["depth_front"].obstacles.any()
    if stage == 2:
      return
    assert goal._path_planner._walls_in_range_count == 18
    assert (goal.path_length > 0).all()
    assert not goal._needs_goal_resample.any()
    # Face the centre desk from the west, 55 cm from its nearest edge.
    pose = goal.robot.data.root_link_pose_w.clone()
    pose[:, :2] = pose.new_tensor([-1.15, -0.4])
    angle = -pose.new_tensor(list(VIEWS.values())) / 2
    pose[:, 3:] = 0
    pose[:, 3] = angle.cos()
    pose[:, 6] = angle.sin()
    goal.robot.write_root_link_pose_to_sim(pose)
    env.sim.forward()
    env.sim.sense(dt=env.step_dt)
    ids = torch.arange(4, device=env.device)
    for i, key in enumerate(VIEWS):
      clearance = goal._get_raycast_clearance(key, ids)[i].item()
      assert clearance == pytest.approx(0.55, abs=0.025)
    goal._base_target_velocity_cmd.fill_(1.3)
    _, speed = goal._apply_safety_velocity_envelope(ids, torch.zeros(4, device=device))
    assert speed[0].item() == pytest.approx(0.30 / 0.55, abs=0.05)
  finally:
    env.close()
