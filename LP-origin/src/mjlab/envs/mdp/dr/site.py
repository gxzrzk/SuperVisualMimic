"""Domain randomization functions for site fields.

空间参考标记点领域随机化模块 (Site Domain Randomization)
------------------------------------------------------
提供 MuJoCo 标记点 (Site) 的空间位姿参数随机化：
1. `site_pos`: 标记点局部三维位置 $(x, y, z)$ 随机化 (常用于末端传感器挂载点、足端触地点扰动)
2. `site_quat`: 标记点局部朝向四元数随机化 (通过 RPY 欧拉角扰动合成单位四元数)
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
  _randomize_quat_field,
)
from ._types import Distribution, Operation

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@requires_model_fields("site_pos")
def site_pos(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize site positions.

  标记点 (Site) 局部安装位置三维空间坐标 $(x, y, z)$ 随机化。
  """
  _randomize_model_field(
    env,
    env_ids,
    "site_pos",
    entity_type="site",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
    default_axes=[0, 1, 2],
  )


@requires_model_fields("site_quat")
def site_quat(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  roll_range: tuple[float, float] = (0.0, 0.0),
  pitch_range: tuple[float, float] = (0.0, 0.0),
  yaw_range: tuple[float, float] = (0.0, 0.0),
  distribution: Distribution | str = "uniform",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Randomize site orientation by composing an RPY perturbation.

  标记点 (Site) 局部朝向四元数随机化：
  采样 RPY 扰动角并与默认四元数复合，保持单位四元数约束。
  Ranges are in radians. The sampled perturbation is composed with the default
  quaternion (not the current one), so repeated calls do not accumulate. The result is
  always a valid unit quaternion.
  """
  _randomize_quat_field(
    env,
    env_ids,
    "site_quat",
    entity_type="site",
    roll_range=roll_range,
    pitch_range=pitch_range,
    yaw_range=yaw_range,
    distribution=distribution,
    asset_cfg=asset_cfg,
  )
