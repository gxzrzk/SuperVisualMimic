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

"""Utility functions for procedural terrain generation.

程序化地形生成数学与几何工具库。
提供：
- 形态学滤波平坦地块搜索算法 (find_flat_patches_from_heightfield)：基于圆形足印核通过膨胀/腐蚀 (maximum/minimum filter) 寻找落差极小的安全平坦地块；
- 有限尺寸厚度平面构建 (make_plane)：使用带厚度的 Box 替代无限 Plane，杜绝多网格穿模；
- 矩形边框护栏构建 (make_border)：基于四个长方体几何体闭合生成中空围栏。

References:
  IsaacLab terrain utilities:
  https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/terrains/trimesh/utils.py
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np
from scipy import ndimage

if TYPE_CHECKING:
  from mjlab.terrains.terrain_generator import FlatPatchSamplingCfg


def find_flat_patches_from_heightfield(
  heights: np.ndarray,
  horizontal_scale: float,
  z_offset: float,
  cfg: FlatPatchSamplingCfg,
  rng: np.random.Generator,
) -> np.ndarray:
  """Find flat patches on a heightfield surface using morphological filtering.

  利用形态学滤波器在高度场网格上搜索平坦安全地块。
  在每个像素周围滑动一个半径为 ``patch_radius`` 的圆形足印掩模 (Circular Footprint)，
  通过局部最大值滤波与最小值滤波计算足印内的最大高度落差 $\Delta h = h_{\max} - h_{\min}$。
  筛选出 $\Delta h \le \text{max\_height\_diff}$ 且满足边界安全与空间范围约束的候选点，
  并从中均匀随机抽取样本。

  Slides a circular footprint over every pixel and keeps those where the
  height variation is within tolerance. Randomly samples from the valid set.

  Args:
    heights: 2D array of physical heights (meters), shape (num_rows, num_cols).
             物理高程二维数组（米），形状为 (num_rows, num_cols)。
    horizontal_scale: Physical size of each pixel in meters.
                      每个像素网格的水平物理跨度（米）。
    z_offset: Vertical offset of the heightfield origin.
              高度场原点的垂直高度偏置。
    cfg: Flat patch sampling configuration.
         平坦地块采样参数配置。
    rng: Random number generator.
         随机数发生器。

  Returns:
    Array of shape (num_patches, 3) with (x, y, z) positions in sub-terrain local frame.
    形状为 (num_patches, 3) 的二维坐标数组，表示子地形局部坐标系下的平坦中心点 (x, y, z)。
  """
  # Optionally upsample to a finer grid for higher-precision boundary detection
  # 可选：插值重采样至更高精度的中间网格以提升边界平滑度
  if cfg.grid_resolution is not None and cfg.grid_resolution < horizontal_scale:
    zoom_factor = horizontal_scale / cfg.grid_resolution
    heights = np.asarray(ndimage.zoom(heights, zoom_factor, order=1))
    horizontal_scale = cfg.grid_resolution

  num_rows, num_cols = heights.shape

  # Build circular footprint / 构建圆形足印核
  radius_pixels = int(np.ceil(cfg.patch_radius / horizontal_scale))
  y_grid, x_grid = np.ogrid[
    -radius_pixels : radius_pixels + 1, -radius_pixels : radius_pixels + 1
  ]
  footprint = (x_grid**2 + y_grid**2) <= radius_pixels**2

  # Morphological max/min filter to find height variation within footprint.
  # Use constant padding so edge pixels where the footprint extends outside
  # the data are not incorrectly marked flat (default 'reflect' hides edges).
  # 形态学最大/最小值滤波：计算足印内的局部起伏高差
  max_h = ndimage.maximum_filter(
    heights, footprint=footprint, mode="constant", cval=-np.inf
  )
  min_h = ndimage.minimum_filter(
    heights, footprint=footprint, mode="constant", cval=np.inf
  )
  valid_mask = (max_h - min_h) <= cfg.max_height_diff

  # Exclude pixels whose footprint would extend outside the array. This
  # ensures the full patch circle lies within the heightfield bounds.
  # 剔除足印超出网格边界的边缘像素，保证完整圆形地块完全容纳在地形内
  valid_mask[:radius_pixels, :] = False
  valid_mask[-radius_pixels:, :] = False
  valid_mask[:, :radius_pixels] = False
  valid_mask[:, -radius_pixels:] = False

  # Apply spatial range constraints.
  # MuJoCo hfield convention: columns map to the x-axis, rows map to the
  # y-axis (see engine_ray.c vertex: {dx*c - size[0], dy*r - size[1], ...}).
  # 施加空间坐标过滤（MuJoCo 约定：列对应 x 轴，行对应 y 轴）
  x_coords = np.arange(num_cols) * horizontal_scale
  y_coords = np.arange(num_rows) * horizontal_scale

  x_valid = (x_coords >= cfg.x_range[0]) & (x_coords <= cfg.x_range[1])
  y_valid = (y_coords >= cfg.y_range[0]) & (y_coords <= cfg.y_range[1])
  valid_mask &= y_valid[:, None] & x_valid[None, :]

  # Apply z range constraint / 施加高度 z 范围约束
  z_values = heights + z_offset
  z_valid = (z_values >= cfg.z_range[0]) & (z_values <= cfg.z_range[1])
  valid_mask &= z_valid

  valid_indices = np.argwhere(valid_mask)

  if len(valid_indices) == 0:
    # Fallback: return sub-terrain center repeated
    # 降级备用分支：若未找到满足严格平整度的区域，则重复返回地形中心点
    center_x = num_cols * horizontal_scale / 2.0
    center_y = num_rows * horizontal_scale / 2.0
    center_row = min(num_rows // 2, num_rows - 1)
    center_col = min(num_cols // 2, num_cols - 1)
    center_z = heights[center_row, center_col] + z_offset
    return np.tile([center_x, center_y, center_z], (cfg.num_patches, 1))

  replace = len(valid_indices) < cfg.num_patches
  chosen = rng.choice(len(valid_indices), size=cfg.num_patches, replace=replace)
  selected = valid_indices[chosen]

  x = selected[:, 1] * horizontal_scale
  y = selected[:, 0] * horizontal_scale
  z = heights[selected[:, 0], selected[:, 1]] + z_offset

  return np.stack([x, y, z], axis=-1)


def make_plane(
  body: mujoco.MjsBody,
  size: tuple[float, float],
  height: float,
  center_zero: bool = True,
  plane_thickness: float = 1.0,
):
  """Create finite plane using box geometry.

  利用有限长方体 (Box) 创建局部平坦地面。
  避免使用 MuJoCo 原生无限平面 (Plane) 导致跨子网格几何体相互穿透的问题，
  带厚度设计防止高速碰撞穿模。

  Uses box instead of MuJoCo plane to avoid infinite extent in terrain grids.
  Thickness prevents penetration issues.

  Args:
    body: Parent MuJoCo MjsBody element. / 挂载的父刚体。
    size: (width, length) in meters. / 地面平面长宽（米）。
    height: Surface elevation level z in meters. / 表面绝对高度。
    center_zero: If True, centered at local origin; else placed from (0,0). / 是否以 (0,0) 为几何中心。
    plane_thickness: Downward extrusion thickness in meters. / 向下的物理厚度（米）。

  Returns:
    List containing created geom spec. / 生成的几何体列表。
  """
  if center_zero:
    pos = (0, 0, height - plane_thickness / 2.0)
  else:
    pos = (size[0] / 2.0, size[1] / 2.0, height - plane_thickness / 2.0)

  box = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(size[0] / 2.0, size[1] / 2.0, plane_thickness / 2.0),
    pos=pos,
  )
  return [box]


def make_border(
  body: mujoco.MjsBody,
  size: tuple[float, float],
  inner_size: tuple[float, float],
  height: float,
  position: tuple[float, float, float],
):
  """Create rectangular border using four box geometries.

  利用四个长方体几何体闭合构建中空的矩形围栏边界。
  依次生成上、下、左、右四个护栏，包围在内部区域外侧。

  Returns top, bottom, left, right boxes forming a hollow rectangle.

  Args:
    body: Parent MuJoCo MjsBody element. / 目标刚体对象。
    size: Outer (width, length) of the border. / 围栏外边缘长宽。
    inner_size: Inner (width, length) of the clear hollow area. / 围栏内孔中空区域长宽。
    height: Vertical height of the border walls. / 围墙高度（米）。
    position: Center position (x, y, z) of the entire border assembly. / 围墙整体中心三维坐标。

  Returns:
    List of 4 box geom specs. / 包含四个几何体长方体的列表。
  """
  boxes = []

  thickness_x = (size[0] - inner_size[0]) / 2.0
  thickness_y = (size[1] - inner_size[1]) / 2.0

  box_dims = (size[0], thickness_y, height)

  # Top / 上方护栏
  box_pos = (
    position[0],
    position[1] + inner_size[1] / 2.0 + thickness_y / 2.0,
    position[2],
  )
  box = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(box_dims[0] / 2.0, box_dims[1] / 2.0, box_dims[2] / 2.0),
    pos=box_pos,
  )
  boxes.append(box)

  # Bottom / 下方护栏
  box_pos = (
    position[0],
    position[1] - inner_size[1] / 2.0 - thickness_y / 2.0,
    position[2],
  )
  box = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(box_dims[0] / 2.0, box_dims[1] / 2.0, box_dims[2] / 2.0),
    pos=box_pos,
  )
  boxes.append(box)

  box_dims = (thickness_x, inner_size[1], height)

  # Left / 左侧护栏
  box_pos = (
    position[0] - inner_size[0] / 2.0 - thickness_x / 2.0,
    position[1],
    position[2],
  )
  box = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(box_dims[0] / 2.0, box_dims[1] / 2.0, box_dims[2] / 2.0),
    pos=box_pos,
  )
  boxes.append(box)

  # Right / 右侧护栏
  box_pos = (
    position[0] + inner_size[0] / 2.0 + thickness_x / 2.0,
    position[1],
    position[2],
  )
  box = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(box_dims[0] / 2.0, box_dims[1] / 2.0, box_dims[2] / 2.0),
    pos=box_pos,
  )
  boxes.append(box)

  return boxes
