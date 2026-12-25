"""Domain randomization functions for light fields.

场景光照领域随机化模块 (Light Domain Randomization)
--------------------------------------------------
提供仿真场景中光源的参数随机化，用于视觉强化的光照不变性表征学习：
1. `light_pos`: 光源空间位置 $(x, y, z)$ 随机化
2. `light_dir`: 平行光/聚光灯照射方向矢量 $(d_x, d_y, d_z)$ 随机化
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from ._core import (
  _DEFAULT_ASSET_CFG,
  Ranges,
  _randomize_model_field,
)
from ._types import Distribution, Operation

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@requires_model_fields("light_pos")
def light_pos(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize light positions.

  光源空间位置坐标 $(x, y, z)$ 随机化。
  """
  _randomize_model_field(
    env,
    env_ids,
    "light_pos",
    entity_type="light",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
    default_axes=[0, 1, 2],
  )


@requires_model_fields("light_dir")
def light_dir(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize light direction vectors.

  光源照射方向矢量 $(d_x, d_y, d_z)$ 随机化。
  """
  _randomize_model_field(
    env,
    env_ids,
    "light_dir",
    entity_type="light",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
    default_axes=[0, 1, 2],
  )
