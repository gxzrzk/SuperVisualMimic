"""Persistent batched navigation state, indexed by environment."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class NavigationState:
  final_goal: Tensor
  goal_node: Tensor
  waypoint: Tensor
  segment_start: Tensor
  command: Tensor
  velocity_reward_scale: Tensor
  route_valid: Tensor
  goals_reached: Tensor
  steps: Tensor
  last_plan_step: Tensor
  timed_out: Tensor

  @classmethod
  def create(cls, num_envs: int, device: torch.device):
    xy = torch.zeros(num_envs, 2, device=device)
    count = torch.zeros(num_envs, dtype=torch.long, device=device)
    return cls(
      final_goal=xy.clone(),
      goal_node=count - 1,
      waypoint=xy.clone(),
      segment_start=xy.clone(),
      command=xy,
      velocity_reward_scale=count.float(),
      route_valid=count.bool(),
      goals_reached=count.clone(),
      steps=count,
      last_plan_step=count - 1,
      timed_out=count.bool(),
    )
