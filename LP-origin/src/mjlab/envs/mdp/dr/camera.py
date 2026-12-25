"""Domain randomization functions for camera fields.

视觉相机参数领域随机化模块 (Camera Domain Randomization)
------------------------------------------------------
提供用于视觉强化学习与感知 Sim-to-Real 的相机参数随机化接口：
1. `cam_fovy`: 垂直视场角 (Field of View vertical, 单位度 deg)
2. `cam_pos`: 相机外参三维安装位置 $(x, y, z)$ 扰动
3. `cam_quat`: 相机外参安装姿态四元数旋转摄动 (通过 RPY 欧拉角扰动合成单位四元数)
4. `cam_intrinsic`: 相机内参矩阵参数扰动 (焦距与主点坐标 $[f_x, f_y, c_x, c_y]$)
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


@requires_model_fields("cam_fovy")
def cam_fovy(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize camera field-of-view (vertical, degrees).

  相机垂直视场角 FOV 随机化 (单位：度)。
  """
  _randomize_model_field(
    env,
    env_ids,
    "cam_fovy",
    entity_type="camera",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
  )


@requires_model_fields("cam_pos")
def cam_pos(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize camera positions.

  相机外参三维安装空间位置随机化。
  """
  _randomize_model_field(
    env,
    env_ids,
    "cam_pos",
    entity_type="camera",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
    default_axes=[0, 1, 2],
  )


@requires_model_fields("cam_quat")
def cam_quat(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  roll_range: tuple[float, float] = (0.0, 0.0),
  pitch_range: tuple[float, float] = (0.0, 0.0),
  yaw_range: tuple[float, float] = (0.0, 0.0),
  distribution: Distribution | str = "uniform",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Randomize camera orientation by composing an RPY perturbation.

  相机外参安装朝向四元数随机化：
  采样 RPY 扰动角并与默认相机四元数进行乘法复合，确保四元数单位模长约束。
  Ranges are in radians. The sampled perturbation is composed with the default
  quaternion (not the current one), so repeated calls do not accumulate. The result is
  always a valid unit quaternion.
  """
  _randomize_quat_field(
    env,
    env_ids,
    "cam_quat",
    entity_type="camera",
    roll_range=roll_range,
    pitch_range=pitch_range,
    yaw_range=yaw_range,
    distribution=distribution,
    asset_cfg=asset_cfg,
  )


@requires_model_fields("cam_intrinsic")
def cam_intrinsic(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """Randomize camera intrinsic parameters.

  相机内参参数随机化 (焦距 $f_x, f_y$ 与光心偏置 $c_x, c_y$)。
  """
  _randomize_model_field(
    env,
    env_ids,
    "cam_intrinsic",
    entity_type="camera",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
    default_axes=[0, 1, 2, 3],
  )
