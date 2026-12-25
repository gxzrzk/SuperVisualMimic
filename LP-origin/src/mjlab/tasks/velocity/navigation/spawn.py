"""Independent per-world random streams for safe starts and reachable goals."""

import numpy as np
import torch
from torch import Tensor

from .grid_planner import GridPlanner


class SpawnSampler:
  def __init__(self, planner: GridPlanner, num_envs: int):
    self.planner = planner
    self.streams = [
      [np.random.default_rng([planner.cfg.seed, i, purpose]) for i in range(num_envs)]
      for purpose in (0, 1)
    ]
    nodes = planner.goal_nodes
    eligible = []
    for chunk in nodes.split(256):
      eligible.append(self._choices(planner.points[chunk], chunk).any(-1))
    self.spawn_nodes = nodes[torch.cat(eligible)]
    if not len(self.spawn_nodes):
      raise ValueError("No safe spawn with a reachable goal in the requested range")

  def _choices(self, xy: Tensor, nodes: Tensor) -> Tensor:
    p = self.planner
    lo, hi = p.cfg.goal_distance
    squared = (xy[:, None] - p.points[p.goal_nodes]).square().sum(-1)
    reachable = torch.isfinite(p.distances[nodes[:, None], p.goal_nodes])
    return reachable & (squared >= lo**2 - 1e-5) & (squared <= hi**2 + 1e-5)

  def sample(self, ids: Tensor) -> tuple[Tensor, Tensor]:
    """Sample planar positions and uniform yaw independently of goal draws."""
    draws = np.array([self.streams[0][i].random(2) for i in ids.tolist()]).reshape(
      -1, 2
    )
    nodes = self.spawn_nodes[
      torch.as_tensor(
        (draws[:, 0] * len(self.spawn_nodes)).astype(np.int64), device=ids.device
      )
    ]
    yaw = torch.as_tensor(
      (2 * draws[:, 1] - 1) * np.pi, device=ids.device, dtype=torch.float32
    )
    return self.planner.points[nodes], yaw

  def goals(self, ids: Tensor, xy: Tensor) -> Tensor:
    """Uniform among all eligible nodes. Return -1 if displaced out of range."""
    p = self.planner
    draws = torch.tensor(
      [self.streams[1][i].random() for i in ids.tolist()],
      device=ids.device,
      dtype=torch.float64,
    )
    result = torch.full_like(ids, -1)
    for i in range(0, len(ids), 256):
      sl = slice(i, i + 256)
      choices = self._choices(xy[sl], p.nearest(xy[sl]))
      counts = choices.sum(-1)
      ranks = (counts * draws[sl]).long()
      index = (choices.cumsum(-1) > ranks[:, None]).int().argmax(-1)
      result[sl] = torch.where(counts > 0, p.goal_nodes[index], -1)
    return result
