"""Static classroom in metres, centred at the origin with no enclosing walls."""

from dataclasses import dataclass

import mujoco
import numpy as np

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

  def row(self) -> tuple[float, ...]:
    """Clip format uses wxyz and full lengths."""
    return (*self.center, 1.0, 0.0, 0.0, 0.0, *self.size)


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
BOX_POOL_SIZE = len(FURNITURE)


def terrain_boxes() -> np.ndarray:
  """Furniture for clips, with identical geometry in all ten variants.

  Use BOX_POOL_SIZE for both box_entity_cfgs and the motion command pool.
  The floor is separate from the movable obstacle pool.
  """
  rows = np.asarray([box.row() for box in FURNITURE], dtype=np.float32)
  return np.repeat(rows[:, None, :], 10, axis=1)


def depth_boxes() -> np.ndarray:
  """Static geometry for cast_rays(..., ground_plane=False), including the slab."""
  return np.asarray([box.row() for box in (FLOOR, *FURNITURE)], dtype=np.float32)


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


def build_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  spec.modelname = "classroom"
  add_classroom(spec.worldbody)
  spec.worldbody.add_light(pos=(0, 0, 6), type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
  spec.worldbody.add_camera(name="top", pos=(0, 0, 13), fovy=46)
  spec.worldbody.add_camera(
    name="overview", pos=(0, -12, 12), quat=(0.92387953, 0.38268343, 0, 0), fovy=48
  )
  return spec
