"""Abstract interface for debug visualization across different viewers.

跨查看器通用调试可视化接口 (Debug Visualizer Interface)
------------------------------------------------------
提供与底层渲染引擎（Native MuJoCo OpenGL 视窗或 Viser Web 前端）解耦的 3D 几何图元绘制接口：
- `add_arrow`: 绘制指示方向与速度的三维空间箭头
- `add_ghost_mesh`: 绘制目标构型或专家示教姿态的半透明幽灵机器人 (Ghost Robot)
- `add_frame`: 绘制红绿蓝三轴笛卡尔坐标系
- `add_box` / `add_sphere`: 绘制空间包围盒与球体标记
- `add_lines` / `add_points`: 绘制射线激光线段与点云阵列
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
  import mujoco


class DebugVisualizer(ABC):
  """Abstract base class for viewer-agnostic debug visualization.

  This allows manager terms to draw debug visualizations without knowing the underlying
  viewer implementation.
  """

  env_idx: int
  """Index of the environment being visualized."""

  show_all_envs: bool
  """If True, visualize all environments instead of just env_idx."""

  def get_env_indices(self, num_envs: int) -> Iterable[int]:
    """Get the environment indices to visualize.

    This helper method handles the show_all_envs logic so implementations
    don't need to repeat this boilerplate.

    Args:
      num_envs: Total number of environments.

    Returns:
      An iterable of environment indices to visualize.
    """
    if self.show_all_envs:
      return range(num_envs)
    elif self.env_idx < num_envs:
      return [self.env_idx]
    else:
      return []

  @property
  @abstractmethod
  def meansize(self) -> float:
    """Mean size of the model, used for scaling visualization elements."""
    ...

  @abstractmethod
  def add_arrow(
    self,
    start: np.ndarray | torch.Tensor,
    end: np.ndarray | torch.Tensor,
    color: tuple[float, float, float, float],
    width: float = 0.015,
    label: str | None = None,
  ) -> None:
    """Add an arrow from start to end position.

    Args:
      start: Start position (3D vector).
      end: End position (3D vector).
      color: RGBA color (values 0-1).
      width: Arrow shaft width.
      label: Optional label for this arrow.
    """
    ...

  @abstractmethod
  def add_ghost_mesh(
    self,
    qpos: np.ndarray | torch.Tensor,
    model: mujoco.MjModel,
    mocap_pos: np.ndarray | torch.Tensor | None = None,
    mocap_quat: np.ndarray | torch.Tensor | None = None,
    alpha: float = 0.5,
    label: str | None = None,
  ) -> None:
    """Add a ghost/transparent rendering of a robot at a target pose.

    Args:
      qpos: Joint positions for the ghost pose.
      model: MuJoCo model with pre-configured appearance (geom_rgba for colors).
      mocap_pos: Optional mocap position(s) for fixed-base entities.
      mocap_quat: Optional mocap quaternion(s) for fixed-base entities.
      alpha: Transparency override (0=transparent, 1=opaque). May not be supported by
        all implementations.
      label: Optional label for this ghost.
    """
    ...

  @abstractmethod
  def add_frame(
    self,
    position: np.ndarray | torch.Tensor,
    rotation_matrix: np.ndarray | torch.Tensor,
    scale: float = 0.3,
    label: str | None = None,
    axis_radius: float = 0.01,
    alpha: float = 1.0,
    axis_colors: tuple[tuple[float, float, float], ...] | None = None,
  ) -> None:
    """Add a coordinate frame visualization.

    Args:
      position: Position of the frame origin (3D vector).
      rotation_matrix: Rotation matrix (3x3).
      scale: Scale/length of the axis arrows.
      label: Optional label for this frame.
      axis_radius: Radius/thickness of the axis arrows.
      alpha: Transparency override (0=transparent, 1=opaque). Note: The Viser
        implementation does not support per-arrow transparency. All arrows in the
        scene will share the same alpha value.
      axis_colors: Optional tuple of 3 RGB colors for X, Y, Z axes. Each color is a
        tuple of 3 floats (R, G, B) with values 0-1. If None, uses default RGB coloring
        (X=red, Y=green, Z=blue).
    """
    ...

  @abstractmethod
  def add_sphere(
    self,
    center: np.ndarray | torch.Tensor,
    radius: float,
    color: tuple[float, float, float, float],
    label: str | None = None,
  ) -> None:
    """Add a sphere visualization.

    Args:
      center: Center position (3D vector).
      radius: Sphere radius.
      color: RGBA color (values 0-1).
      label: Optional label for this sphere.
    """
    ...

  @abstractmethod
  def add_cylinder(
    self,
    start: np.ndarray | torch.Tensor,
    end: np.ndarray | torch.Tensor,
    radius: float,
    color: tuple[float, float, float, float],
    label: str | None = None,
  ) -> None:
    """Add a cylinder visualization.

    Args:
      start: Bottom center position (3D vector).
      end: Top center position (3D vector).
      radius: Cylinder radius.
      color: RGBA color (values 0-1).
      label: Optional label for this cylinder.
    """
    ...

  @abstractmethod
  def add_ellipsoid(
    self,
    center: np.ndarray | torch.Tensor,
    size: np.ndarray | torch.Tensor,
    mat: np.ndarray | torch.Tensor,
    color: tuple[float, float, float, float],
    label: str | None = None,
  ) -> None:
    """Add an ellipsoid visualization.

    Args:
      center: Center position (3D vector).
      size: Semi-axes lengths (3D vector: a, b, c).
      mat: 3x3 rotation matrix (or flattened 9-element array).
      color: RGBA color (values 0-1).
      label: Optional label for this ellipsoid.
    """
    ...

  @abstractmethod
  def clear(self) -> None:
    """Clear all debug visualizations."""
    ...


class NullDebugVisualizer:
  """No-op visualizer when visualization is disabled."""

  def __init__(self, env_idx: int = 0, meansize: float = 0.1):
    self.env_idx = env_idx
    self.show_all_envs = False
    self._meansize = meansize

  def get_env_indices(self, num_envs: int) -> Iterable[int]:
    """Get the environment indices to visualize."""
    if self.show_all_envs:
      return range(num_envs)
    elif self.env_idx < num_envs:
      return [self.env_idx]
    else:
      return []

  @property
  def meansize(self) -> float:
    return self._meansize

  def add_arrow(self, start, end, color, width=0.015, label=None) -> None:
    pass

  def add_ghost_mesh(
    self,
    qpos,
    model,
    mocap_pos=None,
    mocap_quat=None,
    alpha=0.5,
    label=None,
  ) -> None:
    del mocap_pos, mocap_quat
    pass

  def add_frame(
    self,
    position,
    rotation_matrix,
    scale=0.3,
    label=None,
    axis_radius=0.01,
    alpha=1.0,
    axis_colors=None,
  ) -> None:
    pass

  def add_sphere(self, center, radius, color, label=None) -> None:
    pass

  def add_cylinder(self, start, end, radius, color, label=None) -> None:
    pass

  def add_ellipsoid(self, center, size, mat, color, label=None) -> None:
    pass

  def clear(self) -> None:
    pass
