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

"""Terrain entity for simulation environments.

仿真实体地形管理模块。
作为场景核心实体之一，支持平坦地面 (plane) 与基于网格地块的程序化地形生成器 (generator)。
在多环境强化学习中，维护网格二维地形矩阵（行：课程学习难度等级；列：地形成分类型），
负责多并行智能体出生原点 (env_origins) 的空间排布、课程难度升降级迁移 (update_env_origins) 与平坦地块位姿索引。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import mujoco
import numpy as np
import torch

from mjlab.entity import Entity, EntityCfg
from mjlab.terrains.terrain_generator import TerrainGenerator, TerrainGeneratorCfg
from mjlab.utils import spec_config as spec_cfg

# Default lighting and ground appearance / 默认场景光照与地面外观配置
_DEFAULT_SUN_LIGHT = spec_cfg.LightCfg(
  name="sun", pos=(0.0, 0.0, 1.5), type="directional"
)

_DEFAULT_PLANE_TEXTURE = spec_cfg.TextureCfg(
  name="groundplane",
  type="2d",
  builtin="checker",
  mark="edge",
  rgb1=(0.2, 0.3, 0.4),
  rgb2=(0.1, 0.2, 0.3),
  markrgb=(0.8, 0.8, 0.8),
  width=300,
  height=300,
)

_DEFAULT_PLANE_MATERIAL = spec_cfg.MaterialCfg(
  name="groundplane",
  texuniform=True,
  texrepeat=(4.0, 4.0),
  reflectance=0.2,
  texture="groundplane",
  geom_names_expr=("terrain$",),
)


@dataclass
class TerrainEntityCfg(EntityCfg):
  """Configuration for terrain as an entity.

  地形实体配置数据类。
  定义地形生成类型（程序化生成器或平坦基准面）、子地形网格尺寸、环境间距及材质光照。
  """

  terrain_type: Literal["generator", "plane"] = "plane"
  """Type of terrain to generate. "generator" uses procedural terrain with
  sub-terrain grid, "plane" creates a flat ground plane.
  地形生成模式："generator" 为基于网格的程序化崎岖地形，"plane" 为平坦无限地面。
  """

  terrain_generator: TerrainGeneratorCfg | None = None
  """Configuration for procedural terrain generation. Required when terrain_type is "generator".
  程序化地形生成器配置。当 terrain_type 为 "generator" 时必填。
  """

  env_spacing: float | None = 2.0
  """Distance between environment origins when using grid layout. Required for
  "plane" terrain or when no sub-terrain origins exist.
  平坦地面网格布局下各环境原点之间的几何间距（米）。
  """

  max_init_terrain_level: int | None = None
  """Maximum initial difficulty level (row index) for environment placement in
  curriculum mode. None uses all available rows.
  课程学习模式下初始允许放置的最大难度行索引。若为 None 则随机分布在所有可用行中。
  """

  num_envs: int = 1
  """Number of parallel environments to create. This will get overridden by the
  scene configuration if specified there.
  并行仿真环境数量（通常由顶层 SceneCfg 统一指定并覆盖）。
  """

  textures: tuple[spec_cfg.TextureCfg, ...] = field(
    default_factory=lambda: (_DEFAULT_PLANE_TEXTURE,)
  )
  """Textures for the ground plane. Defaults to a checker pattern. Set to
  ``()`` to disable textures (e.g. when using ``dr.geom_rgba``).
  地面纹理元组。默认为黑白棋盘格纹理。设为 () 可禁用（例如在启用颜色随机化时）。
  """

  materials: tuple[spec_cfg.MaterialCfg, ...] = field(
    default_factory=lambda: (_DEFAULT_PLANE_MATERIAL,)
  )
  """Materials for the ground plane. Defaults to the checker material. Set to
  ``()`` to disable materials (e.g. when using ``dr.geom_rgba``).
  地面材质元组。
  """

  lights: tuple[spec_cfg.LightCfg, ...] = field(
    default_factory=lambda: (_DEFAULT_SUN_LIGHT,)
  )
  """Lights for the scene. Defaults to a directional sun light. / 场景平行太阳光照配置。"""

  def build(self) -> TerrainEntity:
    """Build terrain entity. Requires explicit device parameter.

    构建地形实体实例。由于需要指定设备，请直接使用 ``TerrainEntity(cfg, device=...)``。
    """
    raise TypeError(
      "TerrainEntityCfg.build() requires a device argument. "
      "Use TerrainEntity(cfg, device=...) directly."
    )


class TerrainEntity(Entity):
  """Terrain entity.

  仿真实体地形管理核心类。
  将多环境强化学习地形组织为一个二维子地块网格矩阵 $(\text{num\_rows} \times \text{num\_cols})$：
  - 列 (Columns)：对应不同的地形类型（如平地、金字塔斜坡、楼梯、梅花桩等），所有环境在各列上均匀平摊分配；
  - 行 (Rows)：对应课程学习难度等级（从低到高递增）；
  根据智能体训练中的成功率与存活步数，动态调整其所在行索引，从而改变下一次重置出生时的地面崎岖度。

  The terrain is a grid of sub-terrain patches (num_rows x num_cols), each with
  a spawn origin. When num_envs exceeds the number of patches, environment
  origins are sampled from the sub-terrain origins.

  .. note::
    Environment allocation for procedural terrain: Columns (terrain types) are
    evenly distributed across environments, but rows (difficulty levels) are
    randomly sampled. This means multiple environments can spawn on the same
    (row, col) patch, leaving others unoccupied, even when num_envs > num_patches.

  See FAQ: "How does env_origins determine robot layout?"
  """

  cfg: TerrainEntityCfg

  def __init__(self, cfg: TerrainEntityCfg, device: str) -> None:
    """Initialize terrain entity.

    初始化地形实体。

    Args:
      cfg: Terrain entity configuration. / 地形实体配置。
      device: Compute device string. / 计算设备标识字符串。
    """
    self._device = device
    super().__init__(cfg)

  def _build_spec(self) -> None:
    """Build the terrain MjSpec definition.

    构建地形的 MjSpec 规范：
    1. 若为 "generator"，调用 TerrainGenerator 编译地形几何体并计算课程环境原点与平坦地块；
    2. 若为 "plane"，添加平坦无限平面并计算正交网格原点；
    3. 在世界坐标系下添加可视化标记点 (Sites) 以便调试检查。
    """
    self._spec = mujoco.MjSpec()

    if self.cfg.terrain_type == "generator":
      if self.cfg.terrain_generator is None:
        raise ValueError(
          "terrain_generator must be specified for terrain_type 'generator'"
        )
      terrain_generator = TerrainGenerator(
        self.cfg.terrain_generator, device=self._device
      )
      terrain_generator.compile(self._spec)
      self._configure_env_origins(terrain_generator.terrain_origins)
      self._flat_patches: dict[str, torch.Tensor] = {
        name: torch.from_numpy(arr).to(device=self._device, dtype=torch.float)
        for name, arr in terrain_generator.flat_patches.items()
      }
      self._flat_patch_radii: dict[str, float] = dict(
        terrain_generator.flat_patch_radii
      )
    elif self.cfg.terrain_type == "plane":
      self._import_ground_plane("terrain")
      self._configure_env_origins()
      self._flat_patches: dict[str, torch.Tensor] = {}
      self._flat_patch_radii: dict[str, float] = {}
    else:
      raise ValueError(f"Unknown terrain type: {self.cfg.terrain_type}")

    self._add_env_origin_sites()
    self._add_terrain_origin_sites()
    self._add_flat_patch_sites()

  def _add_initial_state_keyframe(self) -> None:
    """Terrain has no kinematic joints; skip initial state keyframe creation.

    地形为静态非铰接环境，无关节自由度，跳过关键帧创建。
    """
    pass  # No joints, no keyframe / 无关节，无关键帧

  # Terrain-specific properties.

  @property
  def flat_patches(self) -> dict[str, torch.Tensor]:
    """Flat patches sampled on the terrain, mapping name to tensor of shape (rows, cols, patches, 3).

    平坦无障碍安全采样区域字典，将名称映射至形状为 (num_rows, num_cols, num_patches, 3) 的张量。
    """
    return self._flat_patches

  @property
  def flat_patch_radii(self) -> dict[str, float]:
    """Radii of sampled flat patches. / 平坦地块的半径字典。"""
    return self._flat_patch_radii

  # Terrain origin management.

  def configure_env_origins(
    self, origins: np.ndarray | torch.Tensor | None = None
  ) -> None:
    """Configure the origins of the environments based on the terrain.

    根据地形网格配置各环境的初始原点。

    Args:
      origins: Optional explicit terrain sub-patch origins array. / 可选的地形子地块网格原点数组。
    """
    self._configure_env_origins(origins)

  def _configure_env_origins(
    self, origins: np.ndarray | torch.Tensor | None = None
  ) -> None:
    """Internal helper to allocate environment origin coordinates.

    内部原点计算：若存在地形网格则按课程分配，否则按等间距网格排列。
    """
    if origins is not None:
      if isinstance(origins, np.ndarray):
        origins = torch.from_numpy(origins)
      else:
        assert isinstance(origins, torch.Tensor)
      self.terrain_origins = origins.to(self._device, dtype=torch.float)
      self.env_origins = self._compute_env_origins_curriculum(
        self.cfg.num_envs, self.terrain_origins
      )
    else:
      self.terrain_origins = None
      if self.cfg.env_spacing is None:
        raise ValueError(
          "Environment spacing must be specified for configuring grid-like origins."
        )
      self.env_origins = self._compute_env_origins_grid(
        self.cfg.num_envs, self.cfg.env_spacing
      )

  def update_env_origins(
    self,
    env_ids: torch.Tensor,
    move_up: torch.Tensor,
    move_down: torch.Tensor,
  ) -> None:
    """Update the environment origins based on curriculum promotion or demotion.

    根据智能体表现进行课程难度升级或降级：
    $\text{level} \leftarrow \text{level} + \text{move\_up} - \text{move\_down}$。
    若达到最高难度并继续成功，则随机重置为其他难度行以防灾难性遗忘。

    Args:
      env_ids: Indices of environments undergoing update. / 参与难度调整的环境索引。
      move_up: Boolean tensor indicating difficulty promotion. / 晋升至更难地形的布尔掩码。
      move_down: Boolean tensor indicating difficulty demotion. / 降级至更易地形的布尔掩码。
    """
    if self.terrain_origins is None:
      return
    assert self.env_origins is not None
    self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
    self.terrain_levels[env_ids] = torch.where(
      self.terrain_levels[env_ids] >= self.max_terrain_level,
      torch.randint_like(self.terrain_levels[env_ids], self.max_terrain_level),
      torch.clip(self.terrain_levels[env_ids], 0),
    )
    self.env_origins[env_ids] = self.terrain_origins[
      self.terrain_levels[env_ids], self.terrain_types[env_ids]
    ]

  def randomize_env_origins(self, env_ids: torch.Tensor) -> None:
    """Randomize the environment origins to random sub-terrains.

    随机重置指定环境的所在难度行与类型列。

    Args:
      env_ids: Environment indices to randomize. / 需要随机化的环境索引。
    """
    if self.terrain_origins is None:
      return
    assert self.env_origins is not None
    num_rows, num_cols = self.terrain_origins.shape[:2]
    num_envs = len(env_ids)
    self.terrain_levels[env_ids] = torch.randint(
      0, num_rows, (num_envs,), device=self._device
    )
    self.terrain_types[env_ids] = torch.randint(
      0, num_cols, (num_envs,), device=self._device
    )
    self.env_origins[env_ids] = self.terrain_origins[
      self.terrain_levels[env_ids], self.terrain_types[env_ids]
    ]

  # Private methods.

  def _import_ground_plane(self, name: str) -> None:
    """Add a flat planar ground to the spec. / 向 spec 添加平坦地面几何体。"""
    self._spec.worldbody.add_body(name=name).add_geom(
      name=name,
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=(0, 0, 0.01),
    )

  def _add_env_origin_sites(self) -> None:
    """Add debug visualization sites for each environment origin.

    在每个环境的坐标原点添加绿色半透明标记球体（group=4）。
    """
    if self.env_origins is None:
      return
    origin_site_radius: float = 0.3
    origin_site_color = (0.2, 0.6, 0.2, 0.3)
    if isinstance(self.env_origins, torch.Tensor):
      env_origins_np = self.env_origins.cpu().numpy()
    else:
      env_origins_np = self.env_origins
    for env_id, origin in enumerate(env_origins_np):
      self._spec.worldbody.add_site(
        name=f"env_origin_{env_id}",
        pos=origin,
        size=(origin_site_radius,) * 3,
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        rgba=origin_site_color,
        group=4,
      )

  def _add_terrain_origin_sites(self) -> None:
    """Add debug visualization sites for each sub-terrain cell origin.

    在网格中每个子地形块的原点添加蓝色半透明标记球体（group=5）。
    """
    if self.terrain_origins is None:
      return
    if isinstance(self.terrain_origins, torch.Tensor):
      terrain_origins_np = self.terrain_origins.cpu().numpy()
    else:
      terrain_origins_np = self.terrain_origins
    terrain_origin_site_radius: float = 0.5
    terrain_origin_site_color = (0.2, 0.2, 0.6, 0.3)
    num_rows, num_cols = terrain_origins_np.shape[:2]
    for row in range(num_rows):
      for col in range(num_cols):
        origin = terrain_origins_np[row, col]
        self._spec.worldbody.add_site(
          name=f"terrain_origin_{row}_{col}",
          pos=origin,
          size=(terrain_origin_site_radius,) * 3,
          type=mujoco.mjtGeom.mjGEOM_SPHERE,
          rgba=terrain_origin_site_color,
          group=5,
        )

  def _add_flat_patch_sites(self) -> None:
    """Add debug visualization sites for sampled flat patches.

    为采样的平坦安全地块添加黄色半透明方块标记（group=3）。
    """
    if not self._flat_patches:
      return
    site_thickness = 0.02
    site_color = (0.9, 0.6, 0.1, 0.1)
    for name, patches_tensor in self._flat_patches.items():
      radius = self._flat_patch_radii.get(name, 0.5)
      patches_np = patches_tensor.cpu().numpy()
      num_rows, num_cols, num_patches, _ = patches_np.shape
      for row in range(num_rows):
        for col in range(num_cols):
          for p in range(num_patches):
            pos = patches_np[row, col, p]
            self._spec.worldbody.add_site(
              name=f"flat_patch_{name}_{row}_{col}_{p}",
              pos=pos,
              size=(radius, radius, site_thickness),
              type=mujoco.mjtGeom.mjGEOM_BOX,
              rgba=site_color,
              group=3,
            )

  def _compute_env_origins_curriculum(
    self, num_envs: int, origins: torch.Tensor
  ) -> torch.Tensor:
    """Compute environment origins based on curriculum difficulty and terrain type distribution.

    基于课程难度分布计算各并行环境的原点：
    列按环境数平均划分，行在初始允许最大等级内均匀采样。
    """
    num_rows, num_cols = origins.shape[:2]
    if self.cfg.max_init_terrain_level is None:
      max_init_level = num_rows - 1
    else:
      max_init_level = min(self.cfg.max_init_terrain_level, num_rows - 1)
    self.max_terrain_level = num_rows
    self.terrain_levels = torch.randint(
      0, max_init_level + 1, (num_envs,), device=self._device
    )
    self.terrain_types = torch.div(
      torch.arange(num_envs, device=self._device),
      (num_envs / num_cols),
      rounding_mode="floor",
    ).to(torch.long)
    env_origins = torch.zeros(num_envs, 3, device=self._device)
    env_origins[:] = origins[self.terrain_levels, self.terrain_types]
    return env_origins

  def _compute_env_origins_grid(
    self, num_envs: int, env_spacing: float
  ) -> torch.Tensor:
    """Compute 2D grid coordinates for planar terrains.

    在无限平坦地面上按等间距对称网格计算环境原点坐标。
    """
    env_origins = torch.zeros(num_envs, 3, device=self._device)
    num_rows = np.ceil(num_envs / int(np.sqrt(num_envs)))
    num_cols = np.ceil(num_envs / num_rows)
    ii, jj = torch.meshgrid(
      torch.arange(num_rows, device=self._device),
      torch.arange(num_cols, device=self._device),
      indexing="ij",
    )
    env_origins[:, 0] = -(ii.flatten()[:num_envs] - (num_rows - 1) / 2) * env_spacing
    env_origins[:, 1] = (jj.flatten()[:num_envs] - (num_cols - 1) / 2) * env_spacing
    env_origins[:, 2] = 0.0
    return env_origins
