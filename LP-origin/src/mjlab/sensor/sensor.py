"""Base sensor interface with typed data and caching mechanisms.

传感器抽象基类接口（支持泛型强类型数据与步级按需缓存机制）：
- ``SensorCfg``: 传感器通用声明与工厂配置抽象基类；
- ``Sensor[T]``: 泛型传感器抽象基类，规范了场景构建 (`edit_spec`)、模型编译后初始化 (`initialize`)、
  缓存生命周期管理 (`reset`, `update`, `_invalidate_cache`)、以及调试可视化 (`debug_vis`)。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import mujoco
import mujoco_warp as mjwarp
import torch

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.viewer.debug_visualizer import DebugVisualizer


T = TypeVar("T")


@dataclass
class SensorCfg(ABC):
  """Base configuration for a sensor.

  传感器配置抽象基类：
  规定所有传感器子类配置必须包含唯一名称，并实现 ``build()`` 工厂构造方法。
  """

  name: str
  """Unique name of the sensor instance. / 传感器实例的唯一命名标识。"""

  @abstractmethod
  def build(self) -> Sensor[Any]:
    """Build sensor instance from this config.

    根据当前配置构建对应的传感器运行时实例。
    """
    raise NotImplementedError


class Sensor(ABC, Generic[T]):
  """Base sensor interface with typed data and per-step caching.

  带强类型返回值与步级数据缓存的传感器抽象基类：
  类型参数 ``T`` 指定该传感器返回的数据类型（例如 ``Sensor[torch.Tensor]`` 返回原始张量，
  ``Sensor[ContactData]`` 返回结构化接触数据）。

  生命周期与子类实现准则：
  - 子类构造函数务必显式调用 ``super().__init__()``；
  - 若子类重载 ``reset()`` 或 ``update()``，必须优先调用 ``super().reset()`` / ``super().update()``
    以触发缓存失效 (`_invalidate_cache`)；
  - 仅在被外部访问 ``self.data`` 时按需懒加载调用 ``_compute_data()``，避免无谓计算开销。
  """

  requires_sensor_context: bool = False
  """Whether this sensor needs a SensorContext (render context).

  指示此传感器是否依赖 SensorContext（如离线渲染上下文与动态 BVH 树）。
  """

  def __init__(self) -> None:
    """Initialize base sensor with empty data cache. / 初始化传感器缓存状态。"""
    self._cached_data: T | None = None
    self._cache_valid: bool = False

  @abstractmethod
  def edit_spec(
    self,
    scene_spec: mujoco.MjSpec,
    entities: dict[str, Entity],
  ) -> None:
    """Edit the scene spec to add this sensor.

    编辑场景规范 (MjSpec)：在模型编译前将传感器所需的 site/camera/sensor 几何或逻辑元素注入 MjSpec。

    Args:
      scene_spec: The scene MjSpec to edit. / 待修改的场景 MjSpec 对象。
      entities: Dictionary of entities in the scene, keyed by name. / 场景中的实体字典映射。
    """
    raise NotImplementedError

  @abstractmethod
  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    """Initialize the sensor after model compilation.

    场景编译后初始化：缓存传感器在 MuJoCo 中的索引、预分配 GPU 显存缓冲区等。

    Args:
      mj_model: The compiled MuJoCo model. / 已编译的底层原生 MuJoCo 模型。
      model: The mjwarp model wrapper. / Warp 端模型结构体包装。
      data: The mjwarp data arrays. / Warp 端仿真状态数据结构。
      device: Device for tensor operations (e.g., "cuda", "cpu"). / 目标计算设备字符串。
    """
    raise NotImplementedError

  @property
  def data(self) -> T:
    """Get the current sensor data, using cached value if available.

    获取当前传感器数据（若缓存有效则直接返回，否则按需触发计算）：
    数据在每次仿真步进或环境重置时失效，保障强化学习决策时感知数据与物理状态完全同步。

    Returns:
      The sensor data in the format specified by type parameter T.
      泛型类型 T 指定的传感器数据结构。
    """
    if not self._cache_valid:
      self._cached_data = self._compute_data()
      self._cache_valid = True
    assert self._cached_data is not None
    return self._cached_data

  @abstractmethod
  def _compute_data(self) -> T:
    """Compute and return the sensor data.

    计算并返回具体的传感器数据（由子类负责具体提取与格式封装）。

    Returns:
      The computed sensor data. / 计算得到的传感器结构化数据。
    """
    raise NotImplementedError

  def _invalidate_cache(self) -> None:
    """Invalidate the cached data, forcing recomputation on next access.

    使数据缓存失效，强制下一次访问 ``data`` 属性时触发重新计算。
    """
    self._cache_valid = False

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Reset sensor state for specified environments.

    重置指定环境的传感器内部状态（清空历史滤波与失效缓存）。

    Args:
      env_ids: Environment indices to reset. If None, reset all environments.
        需要重置的环境索引张量。若为 None 则重置全部环境。
    """
    del env_ids  # Unused in base class.
    self._invalidate_cache()

  def update(self, dt: float) -> None:
    """Update sensor state after a simulation step.

    物理推进单步后更新传感器状态（触发缓存失效）：
    若子类具有时间差分滤波或周期采样逻辑，可在重载后补充实现。

    Args:
      dt: Time step in seconds. / 物理时间推进步长 (秒)。
    """
    del dt  # Unused in base class.
    self._invalidate_cache()

  def debug_vis(self, visualizer: DebugVisualizer) -> None:
    """Visualize sensor data for debugging.

    调试可视化接口：将传感器感知结果（如射线投射点云、碰撞力矢量等）绘制在可视化窗口中。

    Args:
      visualizer: The debug visualizer to draw to. / 调试可视化渲染器实例。
    """
    del visualizer  # Unused in base class.
