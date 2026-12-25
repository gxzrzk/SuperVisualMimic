# Copyright (c) 2026, DeepMind Technologies Limited
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Terrain procedural generation and simulation entities.

地形程序化生成与仿真实体模块。
导出高度场 (Heightfield) 与几何图元 (Primitive Box) 地形生成配置：
- 高度场地形：离散障碍物 (Discrete Obstacles)、柏林噪声 (Perlin Noise)、金字塔斜坡 (Pyramid Sloped)、随机均匀 (Random Uniform)、正弦波动 (Wave)；
- 图元地形：平坦地面 (Flat)、倒金字塔台阶 (Inverted Pyramid)、窄平衡木 (Narrow Beams)、同心圆环 (Nested Rings)、开放楼梯 (Open Stairs)、金字塔楼梯 (Pyramid Stairs)、随机网格高低柱 (Random Grid)、梅花桩踩石 (Stepping Stones)、倾斜平台 (Tilted Grid)；
- 地形实体与生成器：TerrainEntity、TerrainGenerator、FlatPatchSamplingCfg。
"""

from mjlab.terrains.heightfield_terrains import (
  HfDiscreteObstaclesTerrainCfg as HfDiscreteObstaclesTerrainCfg,
)
from mjlab.terrains.heightfield_terrains import (
  HfPerlinNoiseTerrainCfg as HfPerlinNoiseTerrainCfg,
)
from mjlab.terrains.heightfield_terrains import (
  HfPyramidSlopedTerrainCfg as HfPyramidSlopedTerrainCfg,
)
from mjlab.terrains.heightfield_terrains import (
  HfRandomUniformTerrainCfg as HfRandomUniformTerrainCfg,
)
from mjlab.terrains.heightfield_terrains import HfWaveTerrainCfg as HfWaveTerrainCfg
from mjlab.terrains.primitive_terrains import BoxFlatTerrainCfg as BoxFlatTerrainCfg
from mjlab.terrains.primitive_terrains import (
  BoxInvertedPyramidStairsTerrainCfg as BoxInvertedPyramidStairsTerrainCfg,
)
from mjlab.terrains.primitive_terrains import (
  BoxNarrowBeamsTerrainCfg as BoxNarrowBeamsTerrainCfg,
)
from mjlab.terrains.primitive_terrains import (
  BoxNestedRingsTerrainCfg as BoxNestedRingsTerrainCfg,
)
from mjlab.terrains.primitive_terrains import (
  BoxOpenStairsTerrainCfg as BoxOpenStairsTerrainCfg,
)
from mjlab.terrains.primitive_terrains import (
  BoxPyramidStairsTerrainCfg as BoxPyramidStairsTerrainCfg,
)
from mjlab.terrains.primitive_terrains import (
  BoxRandomGridTerrainCfg as BoxRandomGridTerrainCfg,
)
from mjlab.terrains.primitive_terrains import (
  BoxRandomSpreadTerrainCfg as BoxRandomSpreadTerrainCfg,
)
from mjlab.terrains.primitive_terrains import (
  BoxRandomStairsTerrainCfg as BoxRandomStairsTerrainCfg,
)
from mjlab.terrains.primitive_terrains import (
  BoxSteppingStonesTerrainCfg as BoxSteppingStonesTerrainCfg,
)
from mjlab.terrains.primitive_terrains import (
  BoxTiltedGridTerrainCfg as BoxTiltedGridTerrainCfg,
)
from mjlab.terrains.terrain_entity import TerrainEntity as TerrainEntity
from mjlab.terrains.terrain_entity import TerrainEntityCfg as TerrainEntityCfg
from mjlab.terrains.terrain_generator import (
  FlatPatchSamplingCfg as FlatPatchSamplingCfg,
)
from mjlab.terrains.terrain_generator import SubTerrainCfg as SubTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGenerator as TerrainGenerator
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg as TerrainGeneratorCfg

# Backwards compatibility aliases (deprecated) / 向后兼容的已弃用别名
_DEPRECATED_ALIASES = {
  "TerrainImporter": "TerrainEntity",
  "TerrainImporterCfg": "TerrainEntityCfg",
}


def __getattr__(name: str):
  if name in _DEPRECATED_ALIASES:
    import warnings

    new_name = _DEPRECATED_ALIASES[name]
    warnings.warn(
      f"{name} is deprecated and will be removed in a future version. Use {new_name} instead.",
      DeprecationWarning,
      stacklevel=2,
    )
    return globals()[new_name]
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
