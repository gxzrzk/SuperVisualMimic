"""Four synchronized depth views, history and policy integration."""

import math
from dataclasses import replace
from types import SimpleNamespace

import torch

from supervisualmimic import recipes
from supervisualmimic.models import MultiEncoderAE
from supervisualmimic.scripts.export_vision import VisionPolicy
from supervisualmimic.tasks.sensing import SensorFeed
from supervisualmimic.tasks.task_spec import make_sensor_feed, make_vision_task
from supervisualmimic.terrain.depth import (
  DepthCamera,
  DepthCameraCfg,
  camera_rays,
  cast_rays,
)
from supervisualmimic.terrain.depth_noise import DepthNoiseCfg
from supervisualmimic.terrain.obstacles import parkour_g1_robot_cfg


def _camera(cfg, device="cpu"):
  model = parkour_g1_robot_cfg().spec_fn().compile()
  robot = SimpleNamespace(
    indexing=SimpleNamespace(
      body_ids=torch.tensor(model.jnt_bodyid.copy()),
      joint_q_adr=torch.tensor(model.jnt_qposadr[1:].copy()),
    )
  )
  env = SimpleNamespace(scene={"robot": robot}, sim=SimpleNamespace(mj_model=model))
  env.device = device
  return DepthCamera.classroom(env, cfg)


def test_four_axis_targets_and_depth_scale():
  cfg = DepthCameraCfg.four_view()
  rays, cosine = camera_rays(cfg)
  axes = torch.tensor([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0]])
  pitch = math.radians(15)
  forward = axes * math.cos(pitch)
  forward[:, 2] = -math.sin(pitch)
  mean = rays.reshape(4, -1, 3).mean(1)
  torch.testing.assert_close(torch.nn.functional.normalize(mean), forward)
  torch.testing.assert_close(
    cosine.view(4, -1), (rays.view(4, -1, 3) * forward[:, None]).sum(-1)
  )
  boxes = torch.zeros(4, 10)
  distances = torch.arange(1.0, 5.0)
  boxes[:, :3] = axes * (distances[:, None] + 0.25)
  boxes[:, 2] = -distances * math.tan(pitch)
  boxes[:, 3] = 1
  boxes[:, 7:] = 0.5
  hit = cast_rays(torch.zeros(1, 3), rays[None], boxes[None], ground_plane=False)
  depths = (hit * cosine).reshape(4, 32, 48)
  expected = distances / (math.cos(pitch) - 0.5 / cfg.focal[1] * math.sin(pitch))
  torch.testing.assert_close(depths[:, 16, 24], expected)
  assert cfg.num_pixels == 18432
  assert cfg.views == ("front", "back", "left", "right")


def test_delayed_stack_and_partial_reset():
  feed = SensorFeed((3, 4), 7, (0, 2, 4))
  window = torch.arange(10.0).reshape(1, 10, 1)
  feed.begin(window.expand(8, 10, 7), window.expand(8, 10, 29))
  assert feed.max_lag == 8
  aux, joints, _ = feed.read()
  assert ((aux[:, 0, 0] == 6) | (aux[:, 0, 0] == 5)).all()
  assert (aux[:, :, 0].diff() == -2).all()
  torch.testing.assert_close(aux[:, :, 0], joints[:, :, 0])
  feed.advance(
    torch.full((8, 7), 10.0), torch.full((8, 29), 10.0), torch.arange(8) == 3
  )
  aux, joints, _ = feed.read()
  assert (aux[3] == 10).all() and (joints[3] == 10).all()
  assert (aux[0, :, 0].diff() == -2).all()


def test_classroom_history_is_view_major():
  camera = _camera(
    replace(DepthCameraCfg.four_view(), noise=DepthNoiseCfg(), sees_robot=False)
  )
  aux = torch.tensor([1.6, 1.6, 0.8, 1.0, 0.0, 0.0, 0.0]).repeat(1, 3, 1)
  aux[0, :, 0] += torch.tensor([0.0, 0.2, 0.4])
  joints = torch.zeros(1, 3, 29)
  ids = torch.zeros(1, dtype=torch.long)
  stack = camera(aux, joints, ids).view(1, 4, 3, 32, 48)
  for i in range(3):
    single = camera(aux[:, i], joints[:, i], ids).view(1, 4, 32, 48)
    torch.testing.assert_close(stack[:, :, i], single)
  assert (stack[:, :, 0] != stack[:, :, 2]).any()
  assert stack.min() >= -0.5 and stack.max() <= 0.5


def test_noisy_vision_and_shared_cnn_backward():
  cfg = recipes.get("four-view").make_runner_cfg()
  vision = cfg.tasks.vision
  assert cfg.slot_mix["vision"] == 1
  camera = _camera(vision.camera)
  task = make_vision_task(camera, torch.eye(15), vision.feature_dim, vision.lag)
  feed = make_sensor_feed([task])
  assert feed is not None and task.sense_goal is not None
  feed.advance(torch.tensor([[1.6, 1.6, 0.8, 1.0, 0.0, 0.0, 0.0]]), torch.zeros(1, 29))
  aux, joints, noise = feed.read()
  goal = task.sense_goal(torch.tensor([4]), aux, joints, torch.tensor([0]), noise)
  assert goal.shape == (1, 18447) and torch.isfinite(goal).all()
  torch.testing.assert_close(goal[0, -15:], torch.eye(15)[4])
  actor = MultiEncoderAE(93, 29, [task], {"vision": 1.0}, 32, (64,), 0.0, 10)
  policy = VisionPolicy(actor)
  depth = goal[:, :-15].detach().requires_grad_()
  output = policy(torch.randn(1, 10, 93), depth, goal[:, -15:])
  assert output.shape == (1, 29)
  output.square().sum().backward()
  assert depth.grad is not None
  assert (depth.grad.reshape(4, 3, -1).abs().sum(-1) > 0).all()


def test_sim2sim_history_matches_sensor_layout():
  import numpy as np

  from supervisualmimic.scripts.sim2sim import Player

  player = SimpleNamespace(
    _history=None,
    _frames=10,
    _images=[],
    _views=4,
    _offsets=(0, 2, 4),
    _camera={"height": 1, "width": 1},
    _rng=np.random.default_rng(42),
    _lag=(3, 3),
    cfg=SimpleNamespace(noise=False),
    proprioception=lambda: np.zeros(93),
    policy=lambda history, image, command: image,
    apply=lambda action: None,
  )
  for step in range(10):
    player.depth = lambda noisy, t=step: np.arange(4) * 100 + t
    result = Player.act(player, 0)
    expected = np.arange(4)[:, None] * 100 + np.maximum(0, step - np.array([3, 5, 7]))
    np.testing.assert_array_equal(result.reshape(4, 3), expected)
    np.testing.assert_array_equal(player.image[0], expected[:, 0])
