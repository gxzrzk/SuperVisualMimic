"""Batch processing for MuJoCo builtin actuators to minimize overhead.

MuJoCo 原生内置执行器批量批处理优化器：
- 原生执行器（position、velocity、motor、muscle）仅承担将 EntityData 中的目标指令透传至底层 ``ctrl`` 数组的作用；
- ``BuiltinActuatorGroup``: 将同类型、同传动机构的内置执行器预先聚合拼接 (pre-compute index mapping)，
  在仿真步推进时直接批量切片写回 ``data.write_ctrl``，彻底消除逐个执行器 Python 循环迭代与零碎张量搬运的性能开销。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.actuator.actuator import TransmissionType
from mjlab.actuator.builtin_actuator import (
  BuiltinMotorActuator,
  BuiltinMuscleActuator,
  BuiltinPositionActuator,
  BuiltinVelocityActuator,
)

if TYPE_CHECKING:
  from mjlab.actuator.actuator import Actuator
  from mjlab.entity.data import EntityData

# 内置原生执行器类型联合
BuiltinActuatorType = (
  BuiltinMotorActuator
  | BuiltinMuscleActuator
  | BuiltinPositionActuator
  | BuiltinVelocityActuator
)

# 映射字典：(执行器类型, 传动类型) -> EntityData 中对应的目标张量属性名
# Maps (actuator_type, transmission_type) to EntityData target tensor attribute name.
_TARGET_TENSOR_MAP: dict[tuple[type[BuiltinActuatorType], TransmissionType], str] = {
  (BuiltinPositionActuator, TransmissionType.JOINT): "joint_pos_target",
  (BuiltinVelocityActuator, TransmissionType.JOINT): "joint_vel_target",
  (BuiltinMotorActuator, TransmissionType.JOINT): "joint_effort_target",
  (BuiltinPositionActuator, TransmissionType.TENDON): "tendon_len_target",
  (BuiltinVelocityActuator, TransmissionType.TENDON): "tendon_vel_target",
  (BuiltinMotorActuator, TransmissionType.TENDON): "tendon_effort_target",
  (BuiltinMotorActuator, TransmissionType.SITE): "site_effort_target",
  (BuiltinMuscleActuator, TransmissionType.JOINT): "joint_effort_target",
  (BuiltinMuscleActuator, TransmissionType.TENDON): "tendon_effort_target",
}


@dataclass(frozen=True)
class BuiltinActuatorGroup:
  """Groups builtin actuators for batch processing.

  原生内置执行器批量化管理分组：
  由于内置执行器仅执行目标值的直接透传，本类在模型初始化时预先拼接所有同类执行器的
  目标索引 (target_ids) 与控制通道索引 (ctrl_ids)，实现单次批量写入。
  """

  # Map from (BuiltinActuator type, transmission_type) to (target_ids, ctrl_ids).
  # 预先拼接的 (执行器类型, 传动类型) 到 (目标索引张量, 控制通道索引张量) 映射
  _index_groups: dict[
    tuple[type[BuiltinActuatorType], TransmissionType],
    tuple[torch.Tensor, torch.Tensor],
  ]

  @staticmethod
  def process(
    actuators: list[Actuator],
  ) -> tuple[BuiltinActuatorGroup, tuple[Actuator, ...]]:
    """Register builtin actuators and pre-compute their mappings.

    对实体全部执行器进行分类处理：
    将所有原生内置执行器归类并预先合并索引，分离出自定义执行器（如 IdealPdActuator、DcMotorActuator 等）。

    Args:
      actuators: List of initialized actuators to process. / 待处理的执行器列表。

    Returns:
      A tuple containing:
        - BuiltinActuatorGroup with pre-computed mappings. / 包含预计算索引的内置执行器组。
        - List of custom (non-builtin) actuators. / 自定义非内置执行器元组。
    """
    builtin_groups: dict[
      tuple[type[BuiltinActuatorType], TransmissionType], list[Actuator]
    ] = {}
    custom_actuators: list[Actuator] = []

    # Group actuators by (type, transmission_type).
    # 按照 (执行器类型, 传动类型) 进行归类分组
    for act in actuators:
      if isinstance(act, BuiltinActuatorType):
        key: tuple[type[BuiltinActuatorType], TransmissionType] = (
          type(act),
          act.cfg.transmission_type,
        )
        builtin_groups.setdefault(key, []).append(act)
      else:
        custom_actuators.append(act)

    # Return stacked indices for each (actuator_type, transmission_type) group.
    # 沿第 0 维拼接各组内所有执行器的局部目标索引与全局控制索引
    index_groups: dict[
      tuple[type[BuiltinActuatorType], TransmissionType],
      tuple[torch.Tensor, torch.Tensor],
    ] = {
      key: (
        torch.cat([act.target_ids for act in acts], dim=0),
        torch.cat([act.ctrl_ids for act in acts], dim=0),
      )
      for key, acts in builtin_groups.items()
    }
    return BuiltinActuatorGroup(index_groups), tuple(custom_actuators)

  def apply_controls(self, data: EntityData) -> None:
    """Write builtin actuator controls directly to simulation data.

    将所有内置执行器的控制输入一次性批量写入仿真状态数据：
    遍历各个预计算索引分组，提取对应目标张量切片并写入底层 ``ctrl``。

    Args:
      data: Entity data containing targets and control arrays. / 包含目标指令与控制数组的实体数据容器。
    """
    for (actuator_type, transmission_type), (
      target_ids,
      ctrl_ids,
    ) in self._index_groups.items():
      attr_name = _TARGET_TENSOR_MAP[(actuator_type, transmission_type)]
      target_tensor = getattr(data, attr_name)
      data.write_ctrl(target_tensor[:, target_ids], ctrl_ids)
