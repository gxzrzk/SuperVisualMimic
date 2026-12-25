"""Static navigation checks, using a planar follower rather than a G1 policy."""

import math

import pytest
import torch

from mjlab.tasks.velocity.navigation import NavigationCfg, TeacherGoalCommand
from mjlab.tasks.velocity.navigation.classroom import FURNITURE
from mjlab.tasks.velocity.navigation.turn_control import (
  navigation_command,
  turn_profile,
)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
  previous = torch.get_num_threads()
  torch.set_num_threads(min(previous, 4))
  yield
  torch.set_num_threads(previous)


def test_turn_profile_and_distance_ramp():
  angles = torch.tensor([0.0, 20.0, -45.0, 75.0, 90.0, 150.0]).deg2rad()
  speed, scale = turn_profile(angles)
  torch.testing.assert_close(speed, torch.tensor([1.3, 1.3, 0.4, 0.2, 0.0, 0.0]))
  torch.testing.assert_close(scale, torch.tensor([1.0, 1.0, 0.5, 0.2, 0.2, 0.2]))
  xy = torch.tensor([[0.0, 0.0], [0.5, 0.0], [2.0, 0.0], [3.5, 0.0], [2.0, 0.0]])
  goal = torch.tensor([[4.0, 0.0]]).expand_as(xy)
  command, _ = navigation_command(
    NavigationCfg(),
    xy,
    torch.tensor([0.0, 0.0, 0.0, 0.0, -3.0]),
    goal,
    torch.zeros_like(xy),
    goal,
    torch.ones(5, dtype=torch.bool),
  )
  torch.testing.assert_close(command[:, 1], torch.tensor([0.4, 0.85, 1.3, 0.85, 0.0]))
  assert command[-1, 0].item() == pytest.approx(math.radians(100))


def test_batch_reachable_safe_goals_and_segments():
  nav = TeacherGoalCommand(4096)
  p, s = nav.planner, nav.state
  xy, yaw = nav.reset()
  assert p.shape == (50, 50) and (yaw.abs() <= math.pi).all()
  assert s.route_valid.all() and s.command.shape == (4096, 2)
  assert torch.isfinite(p.distances[p.nearest(xy), s.goal_node]).all()
  distances = (xy - s.final_goal).norm(dim=-1)
  assert (distances >= 5 - 1e-6).all() and (distances <= 8 + 1e-6).all()
  assert (p.clearance(xy, xy) > 0.45).all()
  assert (p.clearance(s.final_goal, s.final_goal) > 0.45).all()
  # Independent sampled check against all 18 actual furniture footprints.
  line = torch.lerp(
    xy[:, None], s.waypoint[:, None], torch.linspace(0, 1, 65)[None, :, None]
  )
  assert line.abs().amax() <= 4.55
  for box in FURNITURE:
    delta = (line - torch.tensor(box.center[:2])).abs() - torch.tensor(box.size[:2]) / 2
    assert (delta.amax(-1) > 0.25).all()
  assert (p.clearance(xy, s.final_goal) < 0).any()
  assert (p.clearance(xy, s.waypoint) > 0.45).all()


def test_continuous_goal_switch_and_partial_reset():
  a, b = TeacherGoalCommand(4), TeacherGoalCommand(4)
  xy, yaw = a.reset()
  other_xy, other_yaw = b.reset()
  torch.testing.assert_close(xy, other_xy)
  torch.testing.assert_close(yaw, other_yaw)
  a.reset(torch.tensor([0, 2]))
  ids = torch.tensor([1, 3])
  old = a.state.final_goal[ids].clone()
  xy[ids] = old
  a.step(xy, yaw)
  assert a.state.goals_reached.tolist() == [0, 1, 0, 1]
  assert a.state.steps.tolist() == [1] * 4
  torch.testing.assert_close(a.state.segment_start[ids], old)
  assert ((a.state.final_goal[ids] - old).norm(dim=-1) >= 5 - 1e-6).all()
  b.step(xy, yaw)
  torch.testing.assert_close(a.state.final_goal[ids], b.state.final_goal[ids])
  a.reset(torch.tensor([0]))
  assert a.state.steps.tolist() == [0, 1, 1, 1]
  assert a.state.goals_reached.tolist() == [0, 1, 0, 1]


def test_replanning_and_failed_route_stop():
  nav = TeacherGoalCommand(64)
  xy, yaw = nav.reset()
  s = nav.state
  indirect = (s.waypoint != s.final_goal).any(-1) & (
    (xy - s.waypoint).norm(dim=-1) > 0.4
  )
  assert indirect.any()
  for _ in range(24):
    nav.step(xy, yaw)
  assert (s.last_plan_step[indirect] == 0).all()
  nav.step(xy, yaw)
  assert (s.last_plan_step[indirect] == 25).all()
  xy[0] = torch.tensor([0.0, -0.4])
  nav.step(xy, yaw)
  assert not s.route_valid[0] and not s.command[0].any()


def test_navigation_through_turns_and_timeout():
  nav = TeacherGoalCommand(64)
  xy, yaw = nav.reset()
  s = nav.state
  assert nav.max_steps == 750
  for _ in range(nav.max_steps):
    assert not s.timed_out.any()
    delta, speed = s.command.unbind(-1)
    yaw += delta.clamp(-0.02, 0.02)
    xy += 0.02 * speed[:, None] * torch.stack((yaw.cos(), yaw.sin()), -1)
    nav.step(xy, yaw)
    assert (s.route_valid | s.timed_out).all()
    assert nav.planner.clearance(xy, xy).min() > nav.cfg.robot_radius
  assert s.timed_out.all() and not s.command.any()
  assert s.goals_reached.min() >= 1
  nav.reset(torch.tensor([1]))
  assert not s.timed_out[1] and s.timed_out[0]


def test_impossible_goals():
  with pytest.raises(ValueError, match="No safe spawn"):
    TeacherGoalCommand(1, NavigationCfg(goal_distance=(15.0, 16.0)))
