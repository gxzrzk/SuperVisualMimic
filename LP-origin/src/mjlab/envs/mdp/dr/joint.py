"""Domain randomization functions for joint and DOF fields.

关节与自由度动力学领域随机化模块 (Joint & DOF Domain Randomization)
-------------------------------------------------------------------
提供关节与自由度层级的各项物理参数随机化，极大提升力矩控制与位置控制的 Sim-to-Real 鲁棒性：
1. `joint_damping` / `dof_damping`: 关节粘性阻尼系数 $D$ (反抗角速度的力矩项 $\tau = -D \dot{q}$)
2. `joint_armature` / `dof_armature`: 电机转子电枢等效惯量 $I_a$ (在广义质量矩阵对角线累加 $M_{ii} \leftarrow M_{ii} + I_a$)
3. `joint_friction` / `dof_frictionloss`: 关节静态与库仑干摩擦阻力损失
4. `joint_stiffness` / `jnt_stiffness`: 关节弹簧被动回正刚度 $K_s$
5. `joint_limits` / `jnt_range`: 机械运动行程软/硬限位区间 $[q_{min}, q_{max}]$
6. `joint_default_pos` / `qpos0`: 初始标称关节角姿态
7. `encoder_bias`: 关节编码器零点标定误差 (用于模拟真实机器人上电回零漂移与零位对齐误差)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import sample_uniform

from ._core import (
  _DEFAULT_ASSET_CFG,
  Ranges,
  _randomize_model_field,
)
from ._types import Distribution, Operation

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@requires_model_fields("dof_damping")
def joint_damping(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize joint damping (dof_damping).

  关节粘性阻尼系数 (dof_damping) 随机化。
  """
  _randomize_model_field(
    env,
    env_ids,
    "dof_damping",
    entity_type="dof",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
    use_address=True,
  )


# Raw alias. (原生字段别名)
dof_damping = joint_damping


@requires_model_fields("dof_armature", recompute=RecomputeLevel.set_const_0)
def joint_armature(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize joint armature. Triggers ``set_const_0``.

  电机转子电枢等效转动惯量 (dof_armature) 随机化。触发 set_const_0 重新计算。
  """
  _randomize_model_field(
    env,
    env_ids,
    "dof_armature",
    entity_type="dof",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
    use_address=True,
  )


# Raw alias.
dof_armature = joint_armature


@requires_model_fields("dof_frictionloss")
def joint_friction(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize joint friction loss (dof_frictionloss).

  关节干摩擦力矩损失 (dof_frictionloss) 随机化。
  """
  _randomize_model_field(
    env,
    env_ids,
    "dof_frictionloss",
    entity_type="dof",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
    use_address=True,
  )


# Raw alias.
dof_frictionloss = joint_friction


@requires_model_fields("jnt_stiffness")
def joint_stiffness(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize joint stiffness (jnt_stiffness).

  关节被动弹簧回正刚度 (jnt_stiffness) 随机化。
  """
  _randomize_model_field(
    env,
    env_ids,
    "jnt_stiffness",
    entity_type="joint",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
  )


# Raw alias.
jnt_stiffness = joint_stiffness


@requires_model_fields("jnt_range")
def joint_limits(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize joint limits (jnt_range).

  关节行程物理角度限位区间 $[q_{min}, q_{max}]$ (jnt_range) 随机化。
  """
  _randomize_model_field(
    env,
    env_ids,
    "jnt_range",
    entity_type="joint",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
  )


# Raw alias.
jnt_range = joint_limits


@requires_model_fields("qpos0", recompute=RecomputeLevel.set_const_0)
def joint_default_pos(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "add",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize default joint positions (qpos0). Triggers ``set_const_0``.

  关节默认初始构型位置 (qpos0) 随机化。触发 set_const_0 重新计算。
  """
  _randomize_model_field(
    env,
    env_ids,
    "qpos0",
    entity_type="joint",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
    use_address=True,
  )


# Raw alias.
qpos0 = joint_default_pos


def encoder_bias(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  bias_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Randomize encoder bias to simulate joint encoder calibration errors.

  关节编码器零位偏置误差随机化：
  模拟真实机器人上电校准零位漂移与装配零点标定误差，测试控制器与策略的鲁棒性。
  """
  asset: Entity = env.scene[asset_cfg.name]

  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.int)

  joint_ids = asset_cfg.joint_ids
  if isinstance(joint_ids, slice):
    num_joints = asset.num_joints
    joint_ids_tensor = torch.arange(num_joints, device=env.device)
  else:
    joint_ids_tensor = torch.tensor(joint_ids, device=env.device)

  num_joints = len(joint_ids_tensor)
  bias_samples = sample_uniform(
    torch.tensor(bias_range[0], device=env.device),
    torch.tensor(bias_range[1], device=env.device),
    (len(env_ids), num_joints),
    env.device,
  )

  if isinstance(joint_ids, slice):
    asset.data.encoder_bias[env_ids] = bias_samples
  else:
    asset.data.encoder_bias[env_ids[:, None], joint_ids_tensor] = bias_samples
