"""One flat connected layer. UE centimetres to start-relative right-handed metres."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from supervisualmimic.navigation import NavigationCfg, TeacherGoalCommand
from supervisualmimic.navigation.grid_planner import GridPlanner
from supervisualmimic.navigation.state import NavigationState

ROOT = Path(__file__).resolve().parent
SIGN = np.array([1.0, -1.0, 1.0])


def read_task(root, scene, level, index):
  path = root / "episodes" / f"{scene}_{level}.jsonl"
  with path.open() as stream:
    for i, line in enumerate(stream):
      if i == index:
        task = json.loads(line)
        if task["map_id"] != scene:
          raise ValueError("wrong scene")
        return task
  raise IndexError(index)


def rasterize(points, spacing_cm):
  """Union of released square support cells on a 10 cm centre grid."""
  half = spacing_cm.astype(float)[:, None] / 200
  lo = np.ceil((points - half) * 10 - 1e-6).astype(int)
  hi = np.ceil((points + half) * 10 - 1e-6).astype(int)
  base = lo.min(0)
  lo -= base
  hi -= base
  dims = hi.max(0) + 1
  if np.prod(dims) > 20000000:
    raise ValueError("task area too large")
  diff = np.zeros(dims, dtype=np.int32)
  for x, y, v in [
    (lo[:, 0], lo[:, 1], 1),
    (hi[:, 0], lo[:, 1], -1),
    (lo[:, 0], hi[:, 1], -1),
    (hi[:, 0], hi[:, 1], 1),
  ]:
    np.add.at(diff, (x, y), v)
  full = np.cumsum(np.cumsum(diff, 0), 1) > 0
  return (np.argwhere(full) + base) * 0.1


class Neighbors:
  """Lazily construct candidate rows only for visited nodes."""

  def __init__(self, tree, radius):
    self.tree, self.radius = tree, radius

  def __getitem__(self, nodes):
    if nodes.numel() != 1:
      raise ValueError("single robot only")
    row = self.tree.query_ball_point(self.tree.data[nodes.item()], self.radius)
    return torch.tensor([sorted(row)], dtype=torch.long)


class FixedGoal(TeacherGoalCommand):
  """The classroom sampler is unused. The only distance column is the official goal."""

  def __init__(self, surface):
    self.cfg = surface.cfg
    self.planner = surface
    self.ids = torch.tensor([0])
    self.state = NavigationState.create(1, torch.device("cpu"))
    self.state.goal_node.fill_(0)
    self.state.final_goal[:] = torch.tensor(surface.goal)

  def command(self, xy, yaw):
    self.state.steps += 1
    self._update(self.ids, xy, yaw, fixed_goal=True)
    return self.state.command


class Surface(GridPlanner):
  def __init__(self, task, root):
    self.cfg = cfg = NavigationCfg()
    robot = task["robot"]
    self.origin = np.array(robot["start"], float)
    self.yaw = -np.deg2rad(robot["start_yaw"])
    goal = np.asarray(robot["goal"])
    self.goal = (goal - self.origin)[:2] * SIGN[:2] / 100
    with np.load(root / "navmesh" / task["map_id"] / "surface.npz") as surface:
      xyz = surface["actor_xyz_cm"]
      multi = "sample_spacing_cm" in surface.files
      if multi:
        # Index the complete map, rasterizing the task area plus a detour margin.
        low = np.minimum(self.origin[:2], goal[:2]) - 5000
        high = np.maximum(self.origin[:2], goal[:2]) + 5000
        mask = (
          (xyz[:, 0] >= low[0])
          & (xyz[:, 0] <= high[0])
          & (xyz[:, 1] >= low[1])
          & (xyz[:, 1] <= high[1])
        )
        ids = np.flatnonzero(mask)
      else:
        ids = slice(None)
      tree = cKDTree(xyz[ids])
      gap, (start, end) = tree.query([self.origin, goal])
      if max(gap) > 35:
        raise ValueError("endpoint unsupported")
      layer = surface["component_ids"][ids]
      ground = surface["ground_xyz_cm"][ids]
      self.origin[2] = ground[start, 2]
      flat = (layer == layer[start]) & (abs(ground[:, 2] - self.origin[2]) <= 5.0)
      if not flat[end]:
        raise ValueError("different elevation or component")
      pts = (ground[flat, :2] - self.origin[:2]) * SIGN[:2] / 100
      if multi:
        pts = rasterize(pts, surface["sample_spacing_cm"][ids][flat])
    # Surface points are already agent-centre samples. Do not inflate twice.
    self.res = res = round(float(np.median(cKDTree(pts).query(pts, k=2)[0][:, 1])), 4)
    if not 0.01 <= res <= 0.6:
      raise ValueError("unsupported sampling grid")
    self.base = pts.min(0) - res
    cells = np.rint((pts - self.base) / res).astype(int)
    if np.max(abs(cells * res + self.base - pts)) > res * 0.07:
      raise ValueError("irregular surface")
    if np.prod(cells.max(0) + 2) > 20000000:
      raise ValueError("surface too large")
    grid = np.full(tuple(cells.max(0)[::-1] + 2), -1, np.int32)
    x, y = cells.T
    grid[y, x] = np.arange(len(pts))
    free = grid >= 0
    self.field = np.where(
      free, (distance_transform_edt(free) - 0.5) * res + cfg.robot_radius, 0
    )
    self.padding = torch.tensor(self.field[y, x], dtype=torch.float32)
    rows = []
    for dx, dy in [(0, 1), (1, 0), (1, 1), (-1, 1)]:
      dst = grid[y + dy, x + dx]
      ok = (dst >= 0) & free[y, x + dx] & free[y + dy, x]
      rows.append((np.flatnonzero(ok), dst[ok]))
    a, b = np.concatenate(rows, axis=1)
    p = self.padding.numpy()
    weight = np.linalg.norm(pts[a] - pts[b], axis=1) + len(pts) * res * 2 * (
      np.minimum(p[a], p[b]) <= cfg.padding
    )
    graph = csr_matrix((weight, (a, b)), shape=(len(pts),) * 2)
    self.tree = cKDTree(pts)
    i, j = self.tree.query([[0, 0], self.goal])[1]
    dist, prev = dijkstra(graph, directed=False, indices=j, return_predecessors=True)
    if not np.isfinite(dist[i]):
      raise ValueError("no flat route")
    path = [i]
    while path[-1] != j:
      path.append(prev[path[-1]])
    self.path = pts[path]
    self.points = torch.tensor(pts, dtype=torch.float32)
    self.distances = torch.tensor(dist[:, None], dtype=torch.float32)
    self.candidates = Neighbors(self.tree, cfg.waypoint_search_radius + res)
    self.nav = FixedGoal(self)
    self.limit = round(
      float(task.get("task_horizon_s", task["max_steps"] * 0.1)) / 0.02
    )
    self.threshold = task.get("success_distance_cm", 50) / 100

  def nearest(self, xy):
    return torch.tensor(self.tree.query(xy.numpy())[1])

  def clearance(self, start, end):
    a, b = np.broadcast_arrays(start.numpy(), end.numpy())
    n = max(1, int(np.ceil(np.max(abs(b - a)) / (self.res * 0.45))))
    samples = (
      a[..., None, :] + (b - a)[..., None, :] * np.linspace(0, 1, n + 1)[:, None]
    )
    x, y = np.moveaxis(np.rint((samples - self.base) / self.res).astype(int), -1, 0)
    field = self.field
    v = field[y.clip(0, len(field) - 1), x.clip(0, field.shape[1] - 1)]
    return torch.tensor(v.min(-1), dtype=torch.float32)

  def command(self, robot):
    return self.nav.command(*robot.location())

  def ue(self, xyz):
    return self.origin + np.asarray(xyz) * SIGN * 100
