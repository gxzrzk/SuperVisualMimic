"""Domain randomization functions for material fields.

材质与纹理颜色领域随机化模块 (Material Domain Randomization)
------------------------------------------------------------
提供 MuJoCo 材质属性的领域随机化接口：
- `mat_rgba`: 材质 RGBA 颜色调制系数随机化。
  有纹理时作为乘法衰减调制因子 ($C_{render} = C_{tex} \odot C_{mat}$)；
  无纹理时直接决定表面反光基色。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from ._core import _DEFAULT_ASSET_CFG, _randomize_model_field
from ._types import Distribution, Operation

if TYPE_CHECKING:
  import torch

  from mjlab.envs import ManagerBasedRlEnv


@requires_model_fields("mat_rgba")
def mat_rgba(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: tuple[float, float] | dict[int, tuple[float, float]],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
) -> None:
  """Randomize material RGBA color.

  材质颜色 RGBA 随机化。

  在 MuJoCo 渲染管线中，材质的 RGBA 起到如下双重作用：
  - **存在贴图纹理**: ``mat_rgba`` 作为通道乘法调制因子：$C_{render} = C_{tex} \cdot \mathrm{mat\_rgba}$。
    值为 (1, 1, 1, 1) 时保持原贴图；小于 1 时呈现加权暗化。
  - **无贴图纹理**: ``mat_rgba`` 直接作为材质表面漫反射底色。

  Args:
    env: The environment instance. RL 环境实例。
    env_ids: Environment indices to randomize. ``None`` means all. 待随机化的环境索引。
    ranges: Value range(s) for sampling. 采样上下限区间。
    asset_cfg: Entity and material selection. Use
      ``SceneEntityCfg("entity", material_names=(...))`` to target specific materials.
      目标实体及材质名称配置。
    distribution: Sampling distribution. 采样分布类型。
    operation: How to combine sampled values with the base. 算子结合方式。
    axes: Which RGBA channels to randomize. Defaults to ``[0, 1, 2, 3]``. 随机化的通道轴。
  """
  _randomize_model_field(
    env,
    env_ids,
    "mat_rgba",
    entity_type="material",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    default_axes=[0, 1, 2, 3],
  )
