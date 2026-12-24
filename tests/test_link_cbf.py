from types import SimpleNamespace

import pytest
import torch

from supervisualmimic.safe import config, link_cbf_cost
from supervisualmimic.stage2.patrol import SPEED, Routes, patrol_box_velocity
from supervisualmimic.stage2.train import PatrolWorld
from supervisualmimic.terrain.boxes import box_signed_distance


def box(x):
  return [x, 0, 0, 1, 0, 0, 0, 1, 1, 1]


def test_two_distinct_links_per_class_with_shared_obstacles():
  # Both static boxes threaten link 0 more than link 1. Both moving boxes
  # threaten link 3 more than link 4. Link 2 approaches neither class.
  points = torch.tensor(
    [[[x, 0.0, 0.0] for x in (0.7, 0.8, 0.65, 4.3, 4.2)]], requires_grad=True
  )
  velocity = torch.tensor(
    [[[-2.0, 0, 0], [-1.0, 0, 0], [0.2, 0, 0], [1.0, 0, 0], [0.5, 0, 0]]],
    requires_grad=True,
  )
  boxes = torch.tensor([[box(0), box(-0.05), box(5), box(5.05)]], dtype=torch.float)
  patrol_v = torch.tensor([[[0.0, 0, 0], [-0.5, 0, 0]]])
  d, n = box_signed_distance(points[:, :, None], boxes[:, None])
  total, patrol = link_cbf_cost(
    points,
    velocity,
    torch.full((5,), 0.1),
    boxes,
    d,
    2,
    patrol_v,
    normals=n,
    return_patrol=True,
  )
  # The farther moving obstacle wins because it closes faster.
  assert patrol.item() == pytest.approx(0.3 * (1.35**2 + 0.7**2))
  assert (total - patrol).item() == pytest.approx(0.3 * (1.925**2 + 0.775**2))
  total.sum().backward()
  for grad in (points.grad, velocity.grad):
    assert torch.isfinite(grad).all()
    assert not grad[0, 2].any()
    assert (grad[0, :2, 0] < 0).all()
    assert (grad[0, 3:, 0] > 0).all()


def test_top_two_exclude_third_violation_and_allow_same_links_in_both_classes():
  points = torch.tensor(
    [[[0.65, 0, 0], [0.75, 0, 0], [0.85, 0, 0], [0.95, 0, 0]]], requires_grad=True
  )
  velocity = torch.tensor(
    [[[v, 0, 0] for v in (1.0, -0.5, -1.0, -2.0)]], requires_grad=True
  )
  boxes = torch.tensor([[box(0), box(0), box(50)]], dtype=torch.float)
  d, n = box_signed_distance(points[:, :, None], boxes[:, None])
  # Parked patrol has no effect even with an extreme closing velocity.
  patrol_v = torch.tensor([[[0.2, 0, 0], [-100.0, 0, 0]]])
  total, patrol = link_cbf_cost(
    points,
    velocity,
    torch.full((4,), 0.1),
    boxes,
    d,
    1,
    patrol_v,
    normals=n,
    return_patrol=True,
  )
  assert patrol.item() == pytest.approx(0.3 * (0.9**2 + 1.75**2))
  assert (total - patrol).item() == pytest.approx(0.3 * (0.7**2 + 1.55**2))
  total.sum().backward()
  for grad in (points.grad, velocity.grad):
    assert not grad[0, :2].any()
    assert (grad[0, 2:, 0] < 0).all()


def test_single_violation_not_averaged_and_all_safe_zero():
  points = torch.tensor([[[0.65, 0, 0], [0.65, 0, 0]]]).expand(2, -1, -1)
  velocity = torch.tensor([[[-1.0, 0, 0], [1.0, 0, 0]], [[1.0, 0, 0], [1.0, 0, 0]]])
  boxes = torch.tensor([[box(0), box(50)]], dtype=torch.float).expand(2, -1, -1)
  d, n = box_signed_distance(points[:, :, None], boxes[:, None])
  total = link_cbf_cost(
    points,
    velocity,
    torch.full((2,), 0.1),
    boxes,
    d,
    1,
    torch.zeros(2, 1, 3),
    normals=n,
  )
  torch.testing.assert_close(total, torch.tensor([0.3, 0.0]))


@pytest.mark.parametrize(
  "x,v,violation",
  [(0.65, 0, 0), (0.63, 0, 0.03), (0.63, 1, 0), (1, -8, 3), (5, -10, 0)],
)
def test_margin_separation_clip_and_range(x, v, violation):
  points = torch.tensor([[[x, 0, 0]]], dtype=torch.float)
  velocity = torch.tensor([[[v, 0, 0]]], dtype=torch.float)
  boxes = torch.tensor([[box(0), box(-20)]], dtype=torch.float)
  distance, _ = box_signed_distance(points[:, :, None], boxes[:, None])
  cost = link_cbf_cost(
    points, velocity, torch.tensor([0.1]), boxes, distance, 1, torch.zeros_like(points)
  )
  assert cost.item() == pytest.approx(0.3 * violation**2, rel=1e-6, abs=1e-8)


def test_patrol_velocity_reverses_at_endpoint():
  routes = Routes("cpu")
  route = torch.zeros(2, dtype=torch.long)
  end = routes.length[routes.trips(route)[0, 0]]
  boxes = routes.boxes(route, end + torch.tensor([-0.001, 0.001]))
  v = patrol_box_velocity(boxes)
  torch.testing.assert_close(v[0], -v[1])
  torch.testing.assert_close(v.norm(dim=-1), torch.full((2,), SPEED))


def test_score_vision_only_and_disable(monkeypatch):
  world = object.__new__(PatrolWorld)
  world._slots = {"motion": (0, 2), "vision": (2, 4)}
  world.boxes = torch.tensor([[box(0)]], dtype=torch.float)
  boxes = torch.tensor([[box(0), box(-10), box(-20)]], dtype=torch.float).expand(
    4, -1, -1
  )
  world.collision_boxes = lambda: boxes
  world.radii = torch.tensor([0.1])
  world.last = torch.full((4,), 48)
  world.t = 0
  world._ref_body_state = (None,) * 4
  world._classroom_inputs = None
  world._compute_term_prob = lambda *_: torch.zeros(4)
  points = torch.tensor([[[0.65, 0, 0]]]).expand(4, -1, -1)
  velocity = torch.tensor([[[-1.0, 0, 0]]]).expand(4, -1, -1).requires_grad_()
  world.representation = SimpleNamespace(
    dt=0.02,
    joint_state=lambda x: x,
    world_frame_bodies=lambda *_: (points, None, velocity, None),
    compute_wm_reward_from_reference=lambda *args, **kw: torch.full((4,), 0.1),
  )

  world.body_fk = world.representation.world_frame_bodies

  def score():
    return world._score_step(torch.zeros(4, 7), None, None, None)[3:]

  prob, reward = score()
  assert not prob.any()
  torch.testing.assert_close(reward, torch.tensor([0.1, 0.1, 0.094, 0.094]))
  reward.sum().backward()
  assert not velocity.grad[:2].any()
  assert (velocity.grad[2:, :, 0] > 0).all()
  monkeypatch.setattr(config, "vision_link_cbf_enabled", False)
  torch.testing.assert_close(score()[1], torch.full((4,), 0.1))
  monkeypatch.setattr(config, "vision_link_cbf_enabled", True)
  world._slots = {"motion": (0, 4)}
  torch.testing.assert_close(score()[1], torch.full((4,), 0.1))
