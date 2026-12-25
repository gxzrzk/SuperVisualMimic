"""Shared classroom graph and batched waypoint queries."""

import math
from functools import lru_cache

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from torch import Tensor

from .classroom import FURNITURE, ROOM_SIZE
from .config import NavigationCfg

_EPS = 1e-6


class GridPlanner:
  """Room-local XY coordinates. Nodes keep robot clearance even on fallback."""

  def __init__(self, cfg: NavigationCfg, device: str | torch.device = "cpu"):
    self.cfg = cfg
    self.device = torch.device(device)
    self.half = torch.tensor(ROOM_SIZE, device=device) / 2
    self.centers = torch.tensor([b.center[:2] for b in FURNITURE], device=device)
    self.extents = torch.tensor([b.size[:2] for b in FURNITURE], device=device) / 2
    self.shape = tuple(round(s / cfg.grid_resolution) for s in ROOM_SIZE)
    graph = _graph(cfg)
    self.points = torch.as_tensor(graph["points"], device=device)
    self.lookup = torch.as_tensor(graph["lookup"], device=device)
    self.padding = torch.as_tensor(graph["padding"], device=device)
    self.goal_nodes = torch.as_tensor(graph["goal_nodes"], device=device)
    self.distances = torch.as_tensor(graph["distances"], device=device)
    self.candidates = torch.as_tensor(graph["candidates"], device=device)

  def clearance(self, start: Tensor, end: Tensor) -> Tensor:
    """Maximum axis-aligned inflation clear along each entire XY segment.

    Separating axes for a rectangle and a segment are X, Y and the segment
    normal. L1-normalizing the normal expresses all gaps in box padding units.
    """
    boundary = (self.half - torch.maximum(start.abs(), end.abs())).amin(-1)
    if not self.cfg.furnished:
      return boundary
    dx, dy = ((end - start) * 0.5).unbind(-1)
    x, y = (((start + end) * 0.5).unsqueeze(-2) - self.centers).unbind(-1)
    w, h = self.extents.unbind(-1)
    gap = torch.maximum(
      x.abs() - w - dx.abs()[..., None], y.abs() - h - dy.abs()[..., None]
    )
    norm = (dx.abs() + dy.abs()).clamp_min(1e-12)
    nx, ny = (-dy / norm)[..., None], (dx / norm)[..., None]
    diagonal = (x * nx + y * ny).abs() - w * nx.abs() - h * ny.abs()
    separation = torch.where(
      (dx.abs() + dy.abs())[..., None] > 0, torch.maximum(gap, diagonal), gap
    )
    return torch.minimum(boundary, separation.amin(-1))

  def limit_speed(self, xy, yaw, command):
    p, cfg = self, self.cfg
    clearance = p.clearance(xy, xy)
    # A turn can cut inside a clear segment. Limit the forward displacement
    # while the robot is still facing a nearby obstacle.
    forward = torch.stack((yaw.cos(), yaw.sin()), -1)
    ahead = p.clearance(xy, xy + forward * 0.30)
    # Once aligned, follow the validated segment even in a narrow passage.
    hazard = (
      (ahead < cfg.robot_radius + 0.05)
      & (ahead < clearance - 1e-6)
      & (command[:, 0].abs() > 0.035)
    )
    speed = torch.where(
      hazard,
      ((clearance - cfg.robot_radius - 0.05) / 0.3).clamp_min(0).minimum(command[:, 1]),
      command[:, 1],
    )
    return torch.stack((command[:, 0], speed), -1)

  def visible(self, current: Tensor, clearance: Tensor) -> Tensor:
    floor = self.cfg.robot_radius + _EPS
    threshold = torch.where(
      current > self.cfg.padding,
      self.cfg.padding + _EPS,
      (current - 0.03).clamp_min(floor).minimum(current - _EPS),
    )
    return (clearance >= threshold) & (current > 0)

  def nearest(self, xy: Tensor) -> Tensor:
    cell = ((xy + self.half) / self.cfg.grid_resolution).floor().long()
    return self.lookup[
      cell[:, 1].clamp(0, self.shape[1] - 1), cell[:, 0].clamp(0, self.shape[0] - 1)
    ]

  def waypoints(self, xy: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
    """Local search in bounded chunks. targets are node indices."""
    result = torch.empty_like(xy)
    valid = torch.empty(len(xy), dtype=torch.bool, device=xy.device)
    for i in range(0, len(xy), 256):
      sl = slice(i, i + 256)
      result[sl], valid[sl] = self._local(xy[sl], targets[sl])
    return result, valid

  def _local(self, xy, targets):
    nodes = self.nearest(xy)
    ids = self.candidates[nodes]
    points = self.points[ids]
    remaining = self.distances[ids, targets[:, None]]
    advance = remaining < self.distances[nodes, targets, None] - 1e-5
    length = (points - xy[:, None]).norm(dim=-1)
    clearance = self.clearance(xy[:, None], points)
    # Inside the margin allow a little lateral drift on the way out.
    # Otherwise millimetre-scale changes at a corner can reverse the turn.
    current = self.clearance(xy, xy)[:, None]
    visible = self.visible(current, clearance)
    nearby = length <= self.cfg.waypoint_search_radius + _EPS
    safe = advance & nearby & visible & (self.padding[ids] > self.cfg.padding + _EPS)
    allowed = advance & nearby & (clearance > self.cfg.robot_radius + _EPS)
    escape = nearby & visible & (self.padding[ids] > current + _EPS)
    allowed = torch.where(
      (current <= self.cfg.padding) & escape.any(-1, keepdim=True), escape, allowed
    )
    padding = self.padding[ids].masked_fill(~allowed, -torch.inf)
    fallback = allowed & (padding >= padding.amax(-1, keepdim=True) - _EPS)
    preferred = torch.where(safe.any(-1, keepdim=True), safe, fallback)
    best = remaining.masked_fill(~preferred, torch.inf).amin(-1, keepdim=True)
    preferred &= remaining <= best + 1e-5
    chosen = length.masked_fill(~preferred, torch.inf).argmin(-1, keepdim=True)
    waypoint = self.points[ids.gather(1, chosen).squeeze(1)]
    valid = preferred.any(-1)
    return torch.where(valid[:, None], waypoint, xy), valid


@lru_cache(maxsize=4)
def _graph(cfg: NavigationCfg) -> dict[str, np.ndarray]:
  """Build the eight-connected graph once on CPU; cache all-pairs route costs."""
  res = cfg.grid_resolution
  nx, ny = (round(s / res) for s in ROOM_SIZE)
  y, x = np.indices((ny, nx))
  grid = (np.stack((x, y), -1) + 0.5) * res - np.array(ROOM_SIZE) / 2
  centers = np.array([b.center[:2] for b in FURNITURE])
  half = np.array([b.size[:2] for b in FURNITURE]) / 2

  def padding(p):
    walls = (np.array(ROOM_SIZE) / 2 - np.abs(p)).min(-1)
    if not cfg.furnished:
      return walls
    return np.minimum(walls, (np.abs(p[..., None, :] - centers) - half).max(-1).min(-1))

  free = padding(grid) > max(cfg.robot_radius, res / math.sqrt(2)) + _EPS
  points = grid[free]
  if not len(points):
    raise ValueError("No traversable classroom nodes")
  lookup = np.full((ny, nx), -1, dtype=np.int64)
  lookup[free] = np.arange(len(points))
  tree = cKDTree(points)
  a, b = tree.query_pairs(res * math.sqrt(2) + _EPS, output_type="ndarray").T
  ys, xs = np.nonzero(free)
  good = free[ys[a], xs[b]] & free[ys[b], xs[a]]
  a, b = a[good], b[good]
  # Slab intersection with each expanded rectangle, including grazing edges.
  delta = points[b] - points[a]

  def clear(margin):
    if not cfg.furnished:
      return np.ones(len(a), dtype=bool)
    start = points[a, None] - centers
    direction = np.where(np.abs(delta[:, None]) < 1e-10, 1e-12, delta[:, None])
    t0 = (-half - margin - _EPS - start) / direction
    t1 = (half + margin + _EPS - start) / direction
    enter = np.maximum(0, np.minimum(t0, t1).max(-1))
    leave = np.minimum(1, np.maximum(t0, t1).min(-1))
    return (enter > leave).all(-1)

  space = padding(points)
  safe = space > cfg.padding + _EPS
  good = clear(cfg.robot_radius)
  preferred = safe[a] & safe[b] & clear(cfg.padding)
  cost = np.linalg.norm(delta, axis=-1) + (~preferred) * len(points) * res * math.sqrt(
    2
  )
  graph = csr_matrix((cost[good], (a[good], b[good])), shape=(len(points),) * 2)
  distances = dijkstra(graph, directed=False).astype(np.float32)
  lookup[~free] = tree.query(grid[~free])[1]
  # Include the offset between a continuous robot pose and its nearest node.
  neighbors = tree.query_ball_tree(
    tree, cfg.waypoint_search_radius + res / math.sqrt(2) + _EPS
  )
  candidates = np.repeat(
    np.arange(len(points))[:, None], max(map(len, neighbors)), axis=1
  )
  for i, row in enumerate(neighbors):
    candidates[i, : len(row)] = row
  return dict(
    points=points.astype(np.float32),
    lookup=lookup,
    padding=space.astype(np.float32),
    goal_nodes=np.flatnonzero(safe),
    distances=distances,
    candidates=candidates,
  )
