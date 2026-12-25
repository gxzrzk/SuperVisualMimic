"""Actions that control actuator transmissions (e.g., joints, tendons, sites).

执行机构传动动作模块 (Actuator Transmission Actions)
--------------------------------------------------
定义了直接作用于 MuJoCo 执行机构传动层（关节 Joint、肌腱 Tendon、位姿点 Site）的动作项基类与子类：
- `BaseAction` / `BaseActionCfg`: 动作仿射变换基类 ($a_{processed} = a_{raw} \cdot s + o$)
- `JointPositionAction`: 关节位置控制，支持默认偏置与编码器漂移补偿
- `JointVelocityAction`: 关节速度控制
- `JointEffortAction`: 关节力矩/推力直接控制
- `TendonLengthAction` / `TendonVelocityAction` / `TendonEffortAction`: 肌腱长度/速度/拉力控制
- `SiteEffortAction`: 空间位姿点作用力控制
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.actuator.actuator import TransmissionType
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class BaseActionCfg(ActionTermCfg):
  """Configuration for actions that control actuator transmissions.

  传动动作项通用配置基类。
  """

  transmission_type: TransmissionType = TransmissionType.JOINT
  """Type of transmission to control. 受控传动类型 (关节 JOINT / 肌腱 TENDON / 坐标点 SITE)。"""

  actuator_names: tuple[str, ...] | list[str]
  """Actuator names to control. 受控执行机构/关节名称列表或正则模式。"""

  scale: float | dict[str, float] = 1.0
  """Action scale. Float or dict mapping actuator names to scales.
  动作缩放因子，可为全局标量或按执行机构名称映射的字典。"""

  offset: float | dict[str, float] = 0.0
  """Action offset. Float or dict mapping actuator names to offsets.
  动作偏置偏移量，可为全局标量或按执行机构名称映射的字典。"""

  preserve_order: bool = False
  """Whether to preserve the order of actuator names.
  是否严格保持 actuator_names 的顺序（而非按模型 ID 排序）。"""


class BaseAction(ActionTerm):
  """Apply actions to actuator transmissions with scale/offset processing.

  传动动作项基类：执行动作的仿射变换预处理与目标传动元素映射。

  Supports controlling different transmission types (e.g., joints, tendons,
  sites) with configurable affine transformations applied to raw actions:
  $$a_{processed} = a_{raw} \cdot \mathrm{scale} + \mathrm{offset}$$
  """

  cfg: BaseActionCfg
  _entity: Entity

  def __init__(self, cfg: BaseActionCfg, env: ManagerBasedRlEnv):
    """初始化传动动作项，解析目标元素索引并构建缩放与偏置张量。"""
    super().__init__(cfg=cfg, env=env)

    # Find targets based on transmission type.
    # 根据受控传动类型解析目标 ID 与名称
    target_ids, target_names = self._find_targets(cfg)
    self._target_ids = torch.tensor(target_ids, device=self.device, dtype=torch.long)
    self._target_names = target_names

    self._num_targets = len(target_ids)
    self._action_dim = len(target_ids)

    # 动作缓存：原始动作与经仿射变换后的处理后动作
    self._raw_actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)
    self._processed_actions = torch.zeros_like(self._raw_actions)

    # 解析缩放因子 scale (标量或按目标分配的张量)
    if isinstance(cfg.scale, (float, int)):
      self._scale = float(cfg.scale)
    elif isinstance(cfg.scale, dict):
      self._scale = torch.ones(self.num_envs, self.action_dim, device=self.device)
      index_list, _, value_list = resolve_matching_names_values(
        cfg.scale, self._target_names
      )
      self._scale[:, index_list] = torch.tensor(value_list, device=self.device)
    else:
      raise ValueError(
        f"Unsupported scale type: {type(cfg.scale)}. "
        f"Supported types are float and dict."
      )

    # 解析偏置 offset (标量或按目标分配的张量)
    if isinstance(cfg.offset, (float, int)):
      self._offset = float(cfg.offset)
    elif isinstance(cfg.offset, dict):
      self._offset = torch.zeros_like(self._raw_actions)
      index_list, _, value_list = resolve_matching_names_values(
        cfg.offset, self._target_names
      )
      self._offset[:, index_list] = torch.tensor(value_list, device=self.device)
    else:
      raise ValueError(
        f"Unsupported offset type: {type(cfg.offset)}. "
        f"Supported types are float and dict."
      )

  def _find_targets(self, cfg: BaseActionCfg) -> tuple[list[int], list[str]]:
    """Find target IDs and names based on transmission type.

    根据配置的传动类型检索实体的目标索引 (target_ids) 与目标名称 (target_names)。

    Args:
      cfg: Action configuration. 动作配置对象。

    Returns:
      Tuple of (target_ids, target_names). 目标 ID 列表与名称列表二元组。
    """
    if cfg.transmission_type == TransmissionType.JOINT:
      return self._entity.find_joints_by_actuator_names(cfg.actuator_names)
    elif cfg.transmission_type == TransmissionType.TENDON:
      return self._entity.find_tendons(
        cfg.actuator_names, preserve_order=cfg.preserve_order
      )
    elif cfg.transmission_type == TransmissionType.SITE:
      return self._entity.find_sites(
        cfg.actuator_names, preserve_order=cfg.preserve_order
      )
    else:
      raise ValueError(f"Unknown transmission type: {cfg.transmission_type}")

  # Properties.

  @property
  def scale(self) -> torch.Tensor | float:
    """Action scale. 动作缩放因子。"""
    return self._scale

  @property
  def offset(self) -> torch.Tensor | float:
    """Action offset. 动作偏置偏移量。"""
    return self._offset

  @property
  def raw_action(self) -> torch.Tensor:
    """Raw actions (before scale/offset). 原始策略动作（未经缩放与偏置处理）。"""
    return self._raw_actions

  @property
  def action_dim(self) -> int:
    """Dimension of the action space. 动作空间维度。"""
    return self._action_dim

  @property
  def target_ids(self) -> torch.Tensor:
    """Target IDs for the controlled transmission. 受控传动对象在模型中的全局或局部索引。"""
    return self._target_ids

  @property
  def target_names(self) -> list[str]:
    """Target names for the controlled transmission. 受控传动对象名称列表。"""
    return self._target_names

  def process_actions(self, actions: torch.Tensor):
    """Process raw actions by applying scale and offset.

    对策略输出的原始动作执行仿射映射：
    $$a_{processed} = a_{raw} \cdot \mathrm{scale} + \mathrm{offset}$$

    Args:
      actions: 策略网络输出的原始动作张量 [num_envs, action_dim]。
    """
    self._raw_actions[:] = actions
    self._processed_actions = self._raw_actions * self._scale + self._offset

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Reset raw actions to zero for specified environments.

    重置指定环境的动作缓存（清零）。

    Args:
      env_ids: 需要重置的环境索引张量或切片，默认全部。
    """
    self._raw_actions[env_ids] = 0.0


##
# Joint actions. (关节动作项)
##


@dataclass(kw_only=True)
class JointPositionActionCfg(BaseActionCfg):
  """Configuration for joint position control.

  关节位置控制动作配置。
  """

  use_default_offset: bool = True
  """是否以机器人的默认关节构型 (default_joint_pos) 作为初始动作偏置 offset。"""

  def __post_init__(self):
    self.transmission_type = TransmissionType.JOINT

  def build(self, env: ManagerBasedRlEnv) -> JointPositionAction:
    """构建 JointPositionAction 实例。"""
    return JointPositionAction(self, env)


@dataclass(kw_only=True)
class JointVelocityActionCfg(BaseActionCfg):
  """Configuration for joint velocity control.

  关节速度控制动作配置。
  """

  use_default_offset: bool = True
  """是否以默认关节速度 (default_joint_vel) 作为动作偏置 offset。"""

  def __post_init__(self):
    self.transmission_type = TransmissionType.JOINT

  def build(self, env: ManagerBasedRlEnv) -> JointVelocityAction:
    """构建 JointVelocityAction 实例。"""
    return JointVelocityAction(self, env)


@dataclass(kw_only=True)
class JointEffortActionCfg(BaseActionCfg):
  """Configuration for joint effort (torque) control.

  关节力矩/推力控制动作配置。
  """

  def __post_init__(self):
    self.transmission_type = TransmissionType.JOINT

  def build(self, env: ManagerBasedRlEnv) -> JointEffortAction:
    """构建 JointEffortAction 实例。"""
    return JointEffortAction(self, env)


class JointPositionAction(BaseAction):
  """Control joints via position targets.

  关节目标位置控制动作项。
  目标设定值计算：
  $$q_{target} = a_{processed} - \mathrm{bias}_{encoder}$$
  其中编码器零点偏置用于模拟关节标定校准误差或零位漂移。
  """

  def __init__(self, cfg: JointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

    if cfg.use_default_offset:
      self._offset = self._entity.data.default_joint_pos[:, self._target_ids].clone()

  def apply_actions(self) -> None:
    """将处理后的目标位置写入实体关节位置目标缓冲区。"""
    encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
    target = self._processed_actions - encoder_bias
    self._entity.set_joint_position_target(target, joint_ids=self._target_ids)


class JointVelocityAction(BaseAction):
  """Control joints via velocity targets.

  关节目标速度控制动作项。
  """

  def __init__(self, cfg: JointVelocityActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

    if cfg.use_default_offset:
      self._offset = self._entity.data.default_joint_vel[:, self._target_ids].clone()

  def apply_actions(self) -> None:
    """将处理后的目标速度写入实体关节速度目标缓冲区。"""
    self._entity.set_joint_velocity_target(
      self._processed_actions, joint_ids=self._target_ids
    )


class JointEffortAction(BaseAction):
  """Control joints via effort (torque) targets.

  关节力矩/推力控制动作项。直接将动作值作为驱动力矩 $\tau$ 施加于对应执行机构。
  """

  def __init__(self, cfg: JointEffortActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

  def apply_actions(self) -> None:
    """将处理后的力矩目标写入实体关节力矩目标缓冲区。"""
    self._entity.set_joint_effort_target(
      self._processed_actions, joint_ids=self._target_ids
    )


##
# Tendon actions. (肌腱传动动作项)
##


@dataclass(kw_only=True)
class TendonLengthActionCfg(BaseActionCfg):
  """Configuration for tendon length control. 肌腱长度控制动作配置。"""

  def __post_init__(self):
    self.transmission_type = TransmissionType.TENDON

  def build(self, env: ManagerBasedRlEnv) -> TendonLengthAction:
    return TendonLengthAction(self, env)


@dataclass(kw_only=True)
class TendonVelocityActionCfg(BaseActionCfg):
  """Configuration for tendon velocity control. 肌腱速度控制动作配置。"""

  def __post_init__(self):
    self.transmission_type = TransmissionType.TENDON

  def build(self, env: ManagerBasedRlEnv) -> TendonVelocityAction:
    return TendonVelocityAction(self, env)


@dataclass(kw_only=True)
class TendonEffortActionCfg(BaseActionCfg):
  """Configuration for tendon effort control. 肌腱张力控制动作配置。"""

  def __post_init__(self):
    self.transmission_type = TransmissionType.TENDON

  def build(self, env: ManagerBasedRlEnv) -> TendonEffortAction:
    return TendonEffortAction(self, env)


class TendonLengthAction(BaseAction):
  """Control tendons via length targets. 肌腱长度目标控制动作项。"""

  def __init__(self, cfg: TendonLengthActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

  def apply_actions(self) -> None:
    """将目标长度写入实体肌腱长度目标缓冲区。"""
    self._entity.set_tendon_len_target(
      self._processed_actions, tendon_ids=self._target_ids
    )


class TendonVelocityAction(BaseAction):
  """Control tendons via velocity targets. 肌腱线速度目标控制动作项。"""

  def __init__(self, cfg: TendonVelocityActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

  def apply_actions(self) -> None:
    """将目标速度写入实体肌腱速度目标缓冲区。"""
    self._entity.set_tendon_vel_target(
      self._processed_actions, tendon_ids=self._target_ids
    )


class TendonEffortAction(BaseAction):
  """Control tendons via effort targets. 肌腱拉力目标控制动作项。"""

  def __init__(self, cfg: TendonEffortActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

  def apply_actions(self) -> None:
    """将目标拉力写入实体肌腱力目标缓冲区。"""
    self._entity.set_tendon_effort_target(
      self._processed_actions, tendon_ids=self._target_ids
    )


##
# Site actions. (空间坐标点动作项)
##


@dataclass(kw_only=True)
class SiteEffortActionCfg(BaseActionCfg):
  """Configuration for site effort control. 空间坐标点作用力控制动作配置。"""

  def __post_init__(self):
    self.transmission_type = TransmissionType.SITE

  def build(self, env: ManagerBasedRlEnv) -> SiteEffortAction:
    return SiteEffortAction(self, env)


class SiteEffortAction(BaseAction):
  """Control sites via effort targets. 空间坐标点作用力控制动作项。"""

  def __init__(self, cfg: SiteEffortActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

  def apply_actions(self) -> None:
    """将目标作用力写入实体坐标点力目标缓冲区。"""
    self._entity.set_site_effort_target(
      self._processed_actions, site_ids=self._target_ids
    )
