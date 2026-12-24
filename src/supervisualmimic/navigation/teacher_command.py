"""Standalone teacher for Stage 0. No simulator or policy dependencies."""

import math

import torch
from torch import Tensor

from .config import NavigationCfg
from .grid_planner import GridPlanner
from .spawn import SpawnSampler
from .state import NavigationState
from .turn_control import navigation_command


class TeacherGoalCommand:
  """Call reset() before stepping. Poses are room-local metres and radians.

  reset(ids) returns only the selected initial poses. Apply them to the robot
  and read state.command for the first action. Call step(xy, yaw) once after
  each control interval. Timed-out rows stop until explicitly reset.
  """

  def __init__(
    self,
    num_envs: int,
    cfg: NavigationCfg | None = None,
    *,
    device: str | torch.device = "cpu",
    dt: float = 0.02,
  ):
    if num_envs < 1 or not math.isfinite(dt) or dt <= 0:
      raise ValueError("Positive environment count and control dt required")
    cfg = cfg or NavigationCfg()
    self.cfg = cfg
    self.max_steps = math.ceil(cfg.episode_seconds / dt)
    self.planner = GridPlanner(cfg, device)
    self.sampler = SpawnSampler(self.planner, num_envs)
    self.state = NavigationState.create(num_envs, self.planner.device)
    self.ids = torch.arange(num_envs, device=device)

  @torch.no_grad()
  def reset(self, ids: Tensor | None = None) -> tuple[Tensor, Tensor]:
    ids = self.ids if ids is None else ids.to(device=self.ids.device, dtype=torch.long)
    xy, yaw = self.sampler.sample(ids)
    s = self.state
    s.steps[ids] = 0
    s.goals_reached[ids] = 0
    s.timed_out[ids] = False
    s.goal_node[ids] = -1
    s.route_valid[ids] = False
    self._update(ids, xy, yaw)
    return xy, yaw

  @torch.no_grad()
  def step(self, xy: Tensor, yaw: Tensor, ids: Tensor | None = None) -> Tensor:
    """Return (B,2) [relative heading, speed]. State tensors update in place."""
    s = self.state
    if xy.shape != s.command.shape or yaw.shape != self.ids.shape:
      raise ValueError("Expected xy (num_envs, 2) and yaw (num_envs,)")
    ids = self.ids if ids is None else ids
    s.steps[ids] += (~s.timed_out[ids]).long()
    s.timed_out[ids] = s.steps[ids] >= self.max_steps
    self._update(ids, xy[ids].float(), yaw[ids].float())
    return s.command

  def _update(self, ids: Tensor, xy: Tensor, yaw: Tensor, *, fixed_goal=False):
    s, p, cfg = self.state, self.planner, self.cfg
    active = ~s.timed_out[ids]
    has_goal = s.goal_node[ids] >= 0
    reached = (
      active & has_goal & ((xy - s.final_goal[ids]).norm(dim=-1) <= cfg.reach_distance)
    )
    s.goals_reached[ids] += reached.long()
    if fixed_goal:
      # An imagined rollout cannot draw a new goal from the live sampler.
      active = active & ~reached
      fresh = torch.zeros_like(active)
    else:
      fresh = active & (~has_goal | reached)
    new_ids = ids[fresh]
    if len(new_ids):
      new_xy = xy[fresh]
      nodes = self.sampler.goals(new_ids, new_xy)
      s.goal_node[new_ids] = nodes
      s.final_goal[new_ids] = torch.where(
        (nodes >= 0)[:, None], p.points[nodes], new_xy
      )
      s.segment_start[new_ids] = new_xy

    target = s.goal_node[ids]
    goal = s.final_goal[ids]
    usable = active & (target >= 0)
    direct = usable & (p.clearance(xy, goal) > cfg.padding + 1e-6)
    waypoint = s.waypoint[ids]
    clearance = p.clearance(xy, xy)
    visible = p.visible(clearance, p.clearance(xy, waypoint))
    due = (s.steps[ids] - s.last_plan_step[ids]) >= cfg.replan_steps
    close = (xy - waypoint).norm(dim=-1) < cfg.lookahead / 2
    replan = usable & ~direct & (fresh | ~s.route_valid[ids] | ~visible | due | close)
    local = ids[replan]
    if len(local):
      waypoint[replan], s.route_valid[local] = p.waypoints(xy[replan], target[replan])
    s.waypoint[ids] = torch.where(direct[:, None], goal, waypoint)
    s.route_valid[ids] = usable & (direct | s.route_valid[ids])
    planned = ids[replan | direct]
    s.last_plan_step[planned] = s.steps[planned]
    s.command[ids], s.velocity_reward_scale[ids] = navigation_command(
      cfg, xy, yaw, s.waypoint[ids], s.segment_start[ids], goal, s.route_valid[ids]
    )

    s.command[ids] = p.limit_speed(xy, yaw, s.command[ids])
