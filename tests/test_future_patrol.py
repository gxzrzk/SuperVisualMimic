from types import SimpleNamespace

import pytest
import torch

from supervisualmimic.safe import PatrolForecast, config, future_patrol_cost
from supervisualmimic.safe.future_patrol import future_gaps
from supervisualmimic.stage2.patrol import STRIDE, Routes
from supervisualmimic.stage2.train import PatrolWorld


def box(x, y=0.0):
  return [x, y, 0.89, 1, 0, 0, 0, 0.5, 0.56, 1.38]


def approach():
  f = PatrolForecast(48, 0.02, "cpu")
  boxes = torch.tensor([box(1.65 - 1.5 * t) for t in f.times.tolist()])[None, :, None]
  return f, boxes


def score(xy, velocity, boxes, f, mask=None):
  if mask is None:
    mask = torch.ones(len(xy), boxes.shape[2], dtype=torch.bool)
  return future_patrol_cost(xy, velocity, boxes, mask, f.times, f.weights)[0]


def test_stationary_collision_side_step_wait_and_acceleration():
  f, b = approach()
  xy = torch.tensor([[0.0, 0], [0, 0], [0, 1.2], [0, 1.2], [0, -1.2], [0, -1.2]])
  vel = torch.tensor([[0.0, 0], [0, 1.0], [0, 0], [0, -1.0], [0, 1.0], [0, 2.5]])
  stop, side, safe, enter, slow, fast = score(xy, vel, b, f)
  assert stop > side and safe == 0 and enter > safe and fast < slow
  assert score(xy[:1], vel[:1], b + torch.tensor(box(10)), f) == 0
  away = b.clone()
  away[..., 0] = 1 + f.times[:, None]
  assert score(xy[:1], vel[:1], away, f) == 0


def test_overlapping_and_inactive_patrols():
  f, b = approach()
  xy = torch.zeros(1, 2)
  single = score(xy, xy, b, f)
  two = torch.cat((b, b), 2)
  torch.testing.assert_close(score(xy, xy, two, f), 2 * single)
  torch.testing.assert_close(
    score(xy, xy, two, f, torch.tensor([[True, False]])), single
  )
  assert score(xy, xy, two, f, torch.tensor([[False, False]])) == 0


def test_rotated_box():
  b = torch.tensor(box(1.0)).reshape(1, 1, 1, 10)
  xy = torch.zeros(1, 2)
  assert future_gaps(xy, xy, b, torch.ones(1))[1].item() == pytest.approx(0.45)
  b[..., 3] = b[..., 6] = 2**-0.5
  assert future_gaps(xy, xy, b, torch.ones(1))[1].item() == pytest.approx(0.42)


def test_no_flat_cap_or_spurious_turn_at_symmetry():
  f, b = approach()
  b.requires_grad_()
  xy = torch.tensor([[0.0, 0.12], [0, 0], [0, 5]], requires_grad=True)
  v = torch.zeros_like(xy, requires_grad=True)
  cost = score(xy, v, b, f)
  cost.sum().backward()
  assert b.grad is None
  for g in (xy.grad, v.grad):
    assert torch.isfinite(g).all()
    assert g[0, 1] < 0
    assert g[1, 1] == 0
    assert not g[2].any()
  assert v.grad[1, 0] != 0
  x = torch.tensor([[0.05, 0.0]], requires_grad=True)
  deep = torch.tensor(box(0.0)).reshape(1, 1, 1, 10)
  score(x, torch.zeros_like(x), deep, f).backward()
  assert x.grad[0, 0] < 0


def test_cache_matches_routes_after_turn_and_reset():
  routes = Routes("cpu")
  f = PatrolForecast(48, 0.02, "cpu")
  route = torch.tensor([[0, -1], [3, 4]])
  age = torch.tensor([35, 290])
  origin = torch.tensor([[0.1, 0], [0, 0.23]])
  for offset in (0, 70):
    f.reset(routes, route, origin, age + offset, STRIDE)
    for t in (1, 48):
      expected = torch.stack(
        [
          routes.boxes(route, origin + STRIDE * (age[:, None] + offset + t + k))
          for k in f.steps
        ],
        1,
      )
      torch.testing.assert_close(f.at(t), expected)
  assert not f.active[0, 1]


def test_only_vision_discounted_once_without_cbf(monkeypatch):
  monkeypatch.setattr(config, "vision_link_cbf_enabled", False)
  world = object.__new__(PatrolWorld)
  world._slots = {"motion": (0, 1), "vision": (1, 2)}
  world.representation = SimpleNamespace(dt=0.02, world_frame_bodies=None)
  world.device = "cpu"
  world.horizon = 48
  reward = torch.full((2,), 0.08)
  assert world._obstacle_reward(reward, None, None, None) is reward
  world.enable_forecast(0.75)
  world.forecast_alive = torch.ones(1)
  f = world.forecast
  f.active = torch.ones(1, 1, dtype=torch.bool)
  f.boxes = torch.tensor(box(10.0)).expand(1, 119, 1, 10).clone()
  f.boxes[:, 1 + f.steps] = torch.tensor(box(0.4))
  world.t = 0
  points = torch.zeros(2, 1, 3, requires_grad=True)
  v = torch.zeros_like(points, requires_grad=True)
  actual = world._obstacle_reward(reward, (points, None, v), None, None)
  expected = score(points[1:, 0, :2], v[1:, 0, :2], f.at(1), f)
  assert actual[0] == reward[0]
  torch.testing.assert_close(actual[1:], reward[1:] - 0.02 * 0.75 * expected)
  actual.sum().backward()
  assert not v.grad[0].any() and v.grad[1, 0, 0] < 0
  metrics = world.safety_metrics()
  assert metrics["Vision/risky_stop_rate"] == 1
  assert metrics["Safety/future_patrol_cost"] > 0
  assert world.safety_metrics()["Safety/future_patrol_cost"] == 0
