"""Wrappers for actuators pre-defined in robot XML/MJCF description files.

机器人原生 XML/MJCF 模型文件中预定义执行器的包装模块：
- ``XmlActuator``: XML 执行器基类，在 MjSpec 中自动检索与目标关节/肌腱/site 关联的既有执行器；
- ``XmlPositionActuator`` / ``XmlPositionActuatorCfg``: 包装 XML 中既有的 ``<position>`` 位置伺服执行器；
- ``XmlMotorActuator`` / ``XmlMotorActuatorCfg``: 包装 XML 中既有的 ``<motor>`` 直接力矩执行器；
- ``XmlVelocityActuator`` / ``XmlVelocityActuatorCfg``: 包装 XML 中既有的 ``<velocity>`` 速度执行器；
- ``XmlMuscleActuator`` / ``XmlMuscleActuatorCfg``: 包装 XML 中既有的 ``<muscle>`` 仿生肌肉执行器。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

import mujoco
import torch

from mjlab.actuator.actuator import Actuator, ActuatorCfg, ActuatorCmd

if TYPE_CHECKING:
  from mjlab.entity import Entity

XmlActuatorCfgT = TypeVar("XmlActuatorCfgT", bound=ActuatorCfg)


class XmlActuator(Actuator[XmlActuatorCfgT], Generic[XmlActuatorCfgT]):
  """Base class for XML-defined actuators.

  XML 预定义执行器抽象基类：
  在实体构建阶段检索 MjSpec 中已经存在的执行器标签，并建立目标关节与执行器的关联映射。
  """

  def __init__(
    self,
    cfg: XmlActuatorCfgT,
    entity: Entity,
    target_ids: list[int],
    target_names: list[str],
  ) -> None:
    super().__init__(cfg, entity, target_ids, target_names)

  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    """Filter and bind to existing XML actuators targeting specified names.

    检索并过滤：仅保留在 XML 中已存在对应执行器的目标，绑定原生 MjsActuator 实例。
    """
    filtered_target_ids = []
    filtered_target_names = []
    for i, target_name in enumerate(target_names):
      actuator = self._find_actuator_for_target(spec, target_name)
      if actuator is not None:
        self._mjs_actuators.append(actuator)
        filtered_target_ids.append(self._target_ids_list[i])
        # 存储面向用户的非前缀名称 / Store stripped name
        filtered_target_names.append(self._target_names[i])

    if len(filtered_target_names) == 0:
      raise ValueError(
        f"No XML actuators found for any targets matching the patterns. "
        f"Searched targets: {target_names}. "
        f"XML actuator config expects actuators to already exist in the XML."
      )

    # 更新目标 ID 与名称列表 / Update target IDs and names
    self._target_ids_list = filtered_target_ids
    self._target_names = filtered_target_names

  def _find_actuator_for_target(
    self, spec: mujoco.MjSpec, target_name: str
  ) -> mujoco.MjsActuator | None:
    """Find an actuator that targets the given target (joint, tendon, or site).

    在 MjSpec 的执行器列表中查找绑定目标名为 target_name 的执行器。
    """
    for actuator in spec.actuators:
      if actuator.target == target_name:
        return actuator
    return None


@dataclass(kw_only=True)
class XmlPositionActuatorCfg(ActuatorCfg):
  """Wrap existing XML-defined <position> actuators. / 包装 XML 中既有的 <position> 执行器配置。"""

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> XmlPositionActuator:
    """Build XmlPositionActuator instance. / 构建 XML 位置执行器实例。"""
    return XmlPositionActuator(self, entity, target_ids, target_names)


class XmlPositionActuator(XmlActuator[XmlPositionActuatorCfg]):
  """Wrapper for XML-defined <position> actuators. / 包装 XML 中既有 <position> 执行器运行时。"""

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    """Pass position target directly. / 直接透传期望位置指令。"""
    return cmd.position_target


@dataclass(kw_only=True)
class XmlMotorActuatorCfg(ActuatorCfg):
  """Wrap existing XML-defined <motor> actuators. / 包装 XML 中既有的 <motor> 执行器配置。"""

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> XmlMotorActuator:
    """Build XmlMotorActuator instance. / 构建 XML 力矩电机执行器实例。"""
    return XmlMotorActuator(self, entity, target_ids, target_names)


class XmlMotorActuator(XmlActuator[XmlMotorActuatorCfg]):
  """Wrapper for XML-defined <motor> actuators. / 包装 XML 中既有 <motor> 执行器运行时。"""

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    """Pass effort target directly. / 直接透传前馈力矩指令。"""
    return cmd.effort_target


@dataclass(kw_only=True)
class XmlVelocityActuatorCfg(ActuatorCfg):
  """Wrap existing XML-defined <velocity> actuators. / 包装 XML 中既有的 <velocity> 执行器配置。"""

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> XmlVelocityActuator:
    """Build XmlVelocityActuator instance. / 构建 XML 速度执行器实例。"""
    return XmlVelocityActuator(self, entity, target_ids, target_names)


class XmlVelocityActuator(XmlActuator[XmlVelocityActuatorCfg]):
  """Wrapper for XML-defined <velocity> actuators. / 包装 XML 中既有 <velocity> 执行器运行时。"""

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    """Pass velocity target directly. / 直接透传期望速度指令。"""
    return cmd.velocity_target


@dataclass(kw_only=True)
class XmlMuscleActuatorCfg(ActuatorCfg):
  """Wrap existing XML-defined <muscle> actuators. / 包装 XML 中既有的 <muscle> 执行器配置。"""

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> XmlMuscleActuator:
    """Build XmlMuscleActuator instance. / 构建 XML 仿生肌肉执行器实例。"""
    return XmlMuscleActuator(self, entity, target_ids, target_names)


class XmlMuscleActuator(XmlActuator[XmlMuscleActuatorCfg]):
  """Wrapper for XML-defined <muscle> actuators. / 包装 XML 中既有 <muscle> 执行器运行时。"""

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    """Pass muscle effort/excitation target directly. / 直接透传肌肉激活度指令。"""
    return cmd.effort_target
