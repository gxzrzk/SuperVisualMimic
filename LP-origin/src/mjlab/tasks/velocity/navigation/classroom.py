"""Static classroom in metres, centred at the origin with no enclosing walls."""

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeometry,
  TerrainOutput,
)

ROOM_SIZE = (10.0, 10.0)
STATIONS = (-3.2, 0.0, 3.2)
DESK_SIZE = (1.2, 0.8, 0.76)  # World axes, after the original quarter turn.
CHAIR_SIZE = (0.5, 0.5, 0.82)
CHAIR_OFFSET = 0.95


@dataclass(frozen=True)
class Box:
  name: str
  center: tuple[float, float, float]
  size: tuple[float, float, float]
  rgba: tuple[float, float, float, float]


FLOOR = Box("floor", (0, 0, -0.05), (*ROOM_SIZE, 0.1), (0.88, 0.87, 0.82, 1))


def layout() -> tuple[Box, ...]:
  """Preserve the source scene's row-major numbering and desk/chair order."""
  boxes = []
  for y in STATIONS:
    for x in STATIONS:
      index = len(boxes) // 2 + 1
      desk_y = y - 0.4
      boxes.append(
        Box(
          f"desk_{index:02d}",
          (x, desk_y, DESK_SIZE[2] / 2),
          DESK_SIZE,
          (0.72, 0.47, 0.24, 1),
        )
      )
      boxes.append(
        Box(
          f"chair_{index:02d}",
          (x, desk_y + CHAIR_OFFSET, CHAIR_SIZE[2] / 2),
          CHAIR_SIZE,
          (0.20, 0.46, 0.65, 1),
        )
      )
  return tuple(boxes)


FURNITURE = layout()


def add_classroom(body: mujoco.MjsBody, *, include_floor: bool = True) -> None:
  """Attach directly to a fixed body, with no joints or mocap."""
  for box in (FLOOR, *FURNITURE) if include_floor else FURNITURE:
    body.add_geom(
      name=f"classroom_{box.name}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=box.center,
      size=[length / 2 for length in box.size],
      rgba=box.rgba,
      contype=1,
      conaffinity=1,
      friction=(1.0, 0.005, 0.0001),
    )


@dataclass(kw_only=True)
class ClassroomTerrainCfg(SubTerrainCfg):
  """Build the LP terrain body so A* sees the same boxes as MuJoCo."""

  def function(self, difficulty, spec, rng):
    body = spec.body("terrain")
    origin = np.array([self.size[0] / 2, self.size[1] / 2, 0.0])
    geometries = []
    for box in (FLOOR, *FURNITURE):
      size = np.array(box.size) / 2
      pos = origin + box.center
      if box is FLOOR:
        # LP classifies boxes with half-height >= 5 cm as obstacles.
        size[2] = 0.025
        pos[2] = -size[2]
      geom = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=pos,
        size=size,
        rgba=box.rgba,
        contype=1,
        conaffinity=1,
        friction=(1.0, 0.005, 0.0001),
      )
      geometries.append(TerrainGeometry(geom=geom, color=box.rgba))
    return TerrainOutput(origin=origin, geometries=geometries)
