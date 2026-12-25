"""Static navigation parameters. Distances in metres, angles in radians."""

import math
from dataclasses import dataclass

from .classroom import ROOM_SIZE


@dataclass(frozen=True)
class NavigationCfg:
  grid_resolution: float = 0.2
  robot_radius: float = 0.25
  obstacle_margin: float = 0.20
  waypoint_search_radius: float = 1.0
  lookahead: float = 0.8
  reach_distance: float = 0.35
  goal_distance: tuple[float, float] = (5.0, 8.0)
  replan_steps: int = 25
  max_yaw: float = math.radians(100)
  min_speed: float = 0.4
  max_speed: float = 1.3
  episode_seconds: float = 15.0
  seed: int = 42
  furnished: bool = True

  @property
  def padding(self) -> float:
    return self.robot_radius + self.obstacle_margin

  def __post_init__(self):
    for name, value in vars(self).items():
      if name not in ("goal_distance", "obstacle_margin", "seed", "furnished") and not (
        math.isfinite(value) and value > 0
      ):
        raise ValueError(f"Invalid {name}")
    if not 0 <= self.obstacle_margin < min(ROOM_SIZE) / 2 or self.seed < 0:
      raise ValueError("Invalid obstacle margin or seed")
    if (
      not self.reach_distance
      < self.goal_distance[0]
      <= self.goal_distance[1]
      < math.inf
    ):
      raise ValueError("Invalid goal distance range")
    if self.max_speed < max(0.4, self.min_speed) or self.max_yaw > math.pi:
      raise ValueError("Invalid speed or yaw limits")
    if self.waypoint_search_radius < self.grid_resolution:
      raise ValueError("Waypoint search must include adjacent cells")
    if any(
      not math.isclose(round(s / self.grid_resolution) * self.grid_resolution, s)
      for s in ROOM_SIZE
    ):
      raise ValueError("Grid must tile the classroom")
