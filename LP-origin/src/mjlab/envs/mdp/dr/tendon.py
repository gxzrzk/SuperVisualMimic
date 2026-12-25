"""Domain randomization functions for tendon fields.

肌腱动力学参数领域随机化模块 (Tendon Domain Randomization)
--------------------------------------------------------
提供 MuJoCo 连续传动肌腱 (Tendon) 的物理阻抗与动力学参数随机化：
1. `tendon_damping`: 肌腱伸缩阻尼系数
2. `tendon_stiffness`: 肌腱弹性伸长刚度系数
3. `tendon_friction` / `tendon_frictionloss`: 肌腱与滑轮/导孔接触干摩擦损失
4. `tendon_armature`: 肌腱传动等效惯量 (触发 set_const_0 重新计算常量)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from ._core import (
  _DEFAULT_ASSET_CFG,
  Ranges,
  _randomize_model_field,
)
from ._types import Distribution, Operation

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@requires_model_fields("tendon_damping")
def tendon_damping(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize tendon damping.

  肌腱伸缩阻尼系数 (tendon_damping) 随机化。
  """
  _randomize_model_field(
    env,
    env_ids,
    "tendon_damping",
    entity_type="tendon",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
  )


@requires_model_fields("tendon_stiffness")
def tendon_stiffness(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize tendon stiffness.

  肌腱弹性伸长刚度 (tendon_stiffness) 随机化。
  """
  _randomize_model_field(
    env,
    env_ids,
    "tendon_stiffness",
    entity_type="tendon",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
  )


@requires_model_fields("tendon_frictionloss")
def tendon_friction(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize tendon friction loss (tendon_frictionloss).

  肌腱滑动摩擦力损失 (tendon_frictionloss) 随机化。
  """
  _randomize_model_field(
    env,
    env_ids,
    "tendon_frictionloss",
    entity_type="tendon",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
  )


# Raw alias.
tendon_frictionloss = tendon_friction


@requires_model_fields("tendon_armature", recompute=RecomputeLevel.set_const_0)
def tendon_armature(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize tendon armature. Triggers ``set_const_0``.

  肌腱转子/滑轮电枢等效惯量 (tendon_armature) 随机化。触发 set_const_0 重新计算。
  """
  _randomize_model_field(
    env,
    env_ids,
    "tendon_armature",
    entity_type="tendon",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
  )
