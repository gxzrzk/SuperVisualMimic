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

"""Terrains composed of heightfields.

高度场程序化地形生成模块。
利用 MuJoCo 的高度场 (mjGEOM_HFIELD) 几何体构建连续或离散的地形网格，参考 IsaacLab 地形生成系统。
支持：
- 基于高程的自动彩色贴图与材质绑定 (color_by_height)；
- 二维分形柏林噪声 (_fractal_perlin_noise_2d)；
- 机器人安全着陆平坦地块采样 (_compute_flat_patches)；
- 五种高度场地形配置：金字塔斜坡 (HfPyramidSlopedTerrainCfg)、随机均匀噪声 (HfRandomUniformTerrainCfg)、
  连续正弦波浪 (HfWaveTerrainCfg)、离散凸起与凹坑障碍 (HfDiscreteObstaclesTerrainCfg)、多倍频柏林噪声 (HfPerlinNoiseTerrainCfg)。

References:
  IsaacLab mesh terrain implementation:
  https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/terrains/height_field/hf_terrains.py
"""

import uuid
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np
import scipy.interpolate as interpolate
from scipy import ndimage

from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeometry,
  TerrainOutput,
)
from mjlab.terrains.utils import find_flat_patches_from_heightfield


def color_by_height(
  spec: mujoco.MjSpec,
  noise: np.ndarray,
  unique_id: str,
  normalized_elevation: np.ndarray,
  texture_size: int = 128,
) -> str:
  """Generate height-based HSV color texture and add material to MjSpec.

  根据高度场归一化高程生成彩色 HSV 纹理，并向 MjSpec 注册材质与贴图。

  Args:
    spec: MuJoCo MjSpec specification. / 场景规范对象。
    noise: Raw heightfield grid array. / 原始高度场数组。
    unique_id: Unique hash identifier for naming. / 唯一命名前缀。
    normalized_elevation: Array of heights normalized to [0, 1]. / 归一化高程数组 [0, 1]。
    texture_size: Resolution of square RGB texture. / 生成纹理贴图的分辨率。

  Returns:
    Name of registered material in spec. / 在 spec 中注册的材质名称。
  """
  texture_name = f"hf_texture_{unique_id}"
  texture = spec.add_texture(
    name=texture_name,
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    width=texture_size,
    height=texture_size,
  )

  # Resample elevation to texture resolution / 将高程插值重采样至贴图分辨率
  texture_elevation = ndimage.zoom(
    normalized_elevation,
    (texture_size / noise.shape[0], texture_size / noise.shape[1]),
    order=1,
  )
  texture_elevation = np.asarray(texture_elevation)

  # Map height to HSV colorspace / 高度到 HSV 色彩空间映射
  hue = 0.5 - texture_elevation * 0.45
  saturation = 0.6 - texture_elevation * 0.2
  value = 0.4 + texture_elevation * 0.3

  c = value * saturation
  x = c * (1 - np.abs((hue * 6) % 2 - 1))
  m = value - c

  hue_sector = (hue * 6).astype(int) % 6

  r = np.zeros_like(hue)
  g = np.zeros_like(hue)
  b = np.zeros_like(hue)

  mask = hue_sector == 0
  r[mask] = c[mask]
  g[mask] = x[mask]

  mask = hue_sector == 1
  r[mask] = x[mask]
  g[mask] = c[mask]

  mask = hue_sector == 2
  g[mask] = c[mask]
  b[mask] = x[mask]

  mask = hue_sector == 3
  g[mask] = x[mask]
  b[mask] = c[mask]

  mask = hue_sector == 4
  r[mask] = x[mask]
  b[mask] = c[mask]

  mask = hue_sector == 5
  r[mask] = c[mask]
  b[mask] = x[mask]

  r += m
  g += m
  b += m

  rgb_data = np.stack([r, g, b], axis=-1)
  rgb_data = (rgb_data * 255).astype(np.uint8)

  rgb_data = np.flipud(rgb_data)
  texture.data = rgb_data.tobytes()

  material_name = f"hf_material_{unique_id}"
  material = spec.add_material(name=material_name)
  material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture_name

  return material_name


def _fractal_perlin_noise_2d(
  x_size: int,
  y_size: int,
  rng: np.random.Generator,
  octaves: int = 4,
  persistence: float = 0.5,
  lacunarity: float = 2.0,
  scale: float = 1.0,
) -> np.ndarray:
  """Generate 2D fractal Perlin noise.

  生成多倍频 (Fractal/Octaves) 二维柏林噪声。

  Args:
    x_size: Grid width in pixels. / 宽方向网格格数。
    y_size: Grid length in pixels. / 长方向网格格数。
    rng: Random number generator. / 随机数发生器。
    octaves: Number of frequency layers. / 倍频层数。
    persistence: Amplitude multiplier per octave. / 持续度（每层振幅缩放比）。
    lacunarity: Frequency multiplier per octave. / 间隙度（每层频率缩放比）。
    scale: Base spatial scale. / 基底空间尺度。

  Returns:
    Normalized noise array of shape (x_size, y_size). / 归一化二维噪声数组。
  """

  def lerp(a, b, x):
    return a + x * (b - a)

  def fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)

  def gradient(h, x, y):
    h = h % 4
    return np.where(
      h == 0,
      x + y,
      np.where(h == 1, x - y, np.where(h == 2, -x + y, -x - y)),
    )

  def perlin(x, y, p):
    xi = x.astype(int) % 256
    yi = y.astype(int) % 256
    xf = x - x.astype(int)
    yf = y - y.astype(int)
    u = fade(xf)
    v = fade(yf)

    n00 = gradient(p[p[xi] + yi], xf, yf)
    n01 = gradient(p[p[xi] + yi + 1], xf, yf - 1)
    n11 = gradient(p[p[xi + 1] + yi + 1], xf - 1, yf - 1)
    n10 = gradient(p[p[xi + 1] + yi], xf - 1, yf)

    x1 = lerp(n00, n10, u)
    x2 = lerp(n01, n11, u)
    return lerp(x1, x2, v)

  p = np.arange(256, dtype=int)
  rng.shuffle(p)
  p = np.stack([p, p]).flatten()

  noise = np.zeros((x_size, y_size))
  amplitude = 1.0
  frequency = scale
  total_amplitude = 0.0

  x = np.linspace(0, x_size, x_size, endpoint=False)
  y = np.linspace(0, y_size, y_size, endpoint=False)
  xx, yy = np.meshgrid(x, y, indexing="ij")

  for _ in range(octaves):
    noise += amplitude * perlin(xx * frequency / x_size, yy * frequency / y_size, p)
    total_amplitude += amplitude
    amplitude *= persistence
    frequency *= lacunarity

  return noise / total_amplitude


def _compute_flat_patches(
  noise: np.ndarray,
  vertical_scale: float,
  horizontal_scale: float,
  z_offset: float,
  flat_patch_sampling: dict | None,
  rng: np.random.Generator,
) -> dict[str, np.ndarray] | None:
  """Compute flat patches for a heightfield terrain if configured.

  在高度场中检索满足平整度阈值的位置，生成平坦采样地块供机器人出生点或航点使用。
  """
  if flat_patch_sampling is None:
    return None
  physical_heights = (noise.astype(np.float64) - noise.min()) * vertical_scale
  flat_patches: dict[str, np.ndarray] = {}
  for name, patch_cfg in flat_patch_sampling.items():
    flat_patches[name] = find_flat_patches_from_heightfield(
      heights=physical_heights,
      horizontal_scale=horizontal_scale,
      z_offset=z_offset,
      cfg=patch_cfg,
      rng=rng,
    )
  return flat_patches


@dataclass(kw_only=True)
class HfPyramidSlopedTerrainCfg(SubTerrainCfg):
  """Configuration for a pyramid-sloped heightfield sub-terrain.

  金字塔斜坡高度场子地形配置。
  四周为倾斜斜坡，中央保留平坦的正方形站立平台，坡度随课程难度动态插值增大。
  """

  slope_range: tuple[float, float]
  """Range of slope gradients (rise / run), interpolated by difficulty.
  斜坡坡度范围（垂直提升 / 水平位移），随难度在区间内线性插值。
  """

  platform_width: float = 1.0
  """Side length of the flat square platform at the terrain center, in meters.
  地形中心平坦正方形平台的边长（米）。
  """

  inverted: bool = False
  """If True, the pyramid is inverted so the platform is at the bottom.
  若为 True，金字塔倒置，使中心平坦平台位于漏斗底部。
  """

  border_width: float = 0.0
  """Width of the flat border around the terrain edges, in meters. Must be >=
  horizontal_scale if non-zero.
  地形边界平坦外框宽度（米）。
  """

  horizontal_scale: float = 0.1
  """Heightfield grid resolution along x and y, in meters per cell.
  高度场 x 和 y 方向的水平网格分辨率（米/单元格）。
  """

  vertical_scale: float = 0.005
  """Heightfield height resolution, in meters per integer unit of the noise array.
  高度场垂直高度分辨率（米/整数单位）。
  """

  base_thickness_ratio: float = 1.0
  """Ratio of the heightfield base thickness to its maximum surface height.
  高度场地基厚度与最大表面高度的比例系数。
  """

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Generate pyramid sloped heightfield geom in MjSpec.

    在 MjSpec 中生成金字塔斜坡高度场几何体。
    """
    body = spec.body("terrain")

    if self.inverted:
      slope = -self.slope_range[0] - difficulty * (
        self.slope_range[1] - self.slope_range[0]
      )
    else:
      slope = self.slope_range[0] + difficulty * (
        self.slope_range[1] - self.slope_range[0]
      )

    if self.border_width > 0 and self.border_width < self.horizontal_scale:
      raise ValueError(
        f"Border width ({self.border_width}) must be >= horizontal scale "
        f"({self.horizontal_scale})"
      )

    border_pixels = int(self.border_width / self.horizontal_scale)
    width_pixels = int(self.size[0] / self.horizontal_scale)
    length_pixels = int(self.size[1] / self.horizontal_scale)

    inner_width_pixels = width_pixels - 2 * border_pixels
    inner_length_pixels = length_pixels - 2 * border_pixels

    noise = np.zeros((width_pixels, length_pixels), dtype=np.int16)

    if border_pixels > 0:
      height_max = int(
        slope * (inner_width_pixels * self.horizontal_scale) / 2 / self.vertical_scale
      )

      center_x = int(inner_width_pixels / 2)
      center_y = int(inner_length_pixels / 2)

      x = np.arange(0, inner_width_pixels)
      y = np.arange(0, inner_length_pixels)
      xx, yy = np.meshgrid(x, y, sparse=True)

      xx = (center_x - np.abs(center_x - xx)) / center_x
      yy = (center_y - np.abs(center_y - yy)) / center_y

      xx = xx.reshape(inner_width_pixels, 1)
      yy = yy.reshape(1, inner_length_pixels)

      hf_raw = height_max * xx * yy

      platform_width = int(self.platform_width / self.horizontal_scale / 2)
      x_pf = inner_width_pixels // 2 - platform_width
      y_pf = inner_length_pixels // 2 - platform_width
      z_pf = hf_raw[x_pf, y_pf] if x_pf >= 0 and y_pf >= 0 else 0
      hf_raw = np.clip(hf_raw, min(0, z_pf), max(0, z_pf))

      noise[
        border_pixels : -border_pixels if border_pixels else width_pixels,
        border_pixels : -border_pixels if border_pixels else length_pixels,
      ] = np.rint(hf_raw).astype(np.int16)
    else:
      height_max = int(slope * self.size[0] / 2 / self.vertical_scale)

      center_x = int(width_pixels / 2)
      center_y = int(length_pixels / 2)

      x = np.arange(0, width_pixels)
      y = np.arange(0, length_pixels)
      xx, yy = np.meshgrid(x, y, sparse=True)

      xx = (center_x - np.abs(center_x - xx)) / center_x
      yy = (center_y - np.abs(center_y - yy)) / center_y

      xx = xx.reshape(width_pixels, 1)
      yy = yy.reshape(1, length_pixels)

      hf_raw = height_max * xx * yy

      platform_width = int(self.platform_width / self.horizontal_scale / 2)
      x_pf = width_pixels // 2 - platform_width
      y_pf = length_pixels // 2 - platform_width
      z_pf = hf_raw[x_pf, y_pf]
      hf_raw = np.clip(hf_raw, min(0, z_pf), max(0, z_pf))

      noise = np.rint(hf_raw).astype(np.int16)

    elevation_min = np.min(noise)
    elevation_max = np.max(noise)
    elevation_range = (
      elevation_max - elevation_min if elevation_max != elevation_min else 1
    )

    max_physical_height = elevation_range * self.vertical_scale
    base_thickness = max_physical_height * self.base_thickness_ratio

    if elevation_range > 0:
      normalized_elevation = (noise - elevation_min) / elevation_range
    else:
      normalized_elevation = np.zeros_like(noise)

    unique_id = uuid.uuid4().hex
    field = spec.add_hfield(
      name=f"hfield_{unique_id}",
      size=[
        self.size[0] / 2,
        self.size[1] / 2,
        max_physical_height,
        base_thickness,
      ],
      nrow=noise.shape[0],
      ncol=noise.shape[1],
      userdata=normalized_elevation.flatten().astype(np.float32).tolist(),
    )

    if self.inverted:
      hfield_z_offset = -max_physical_height
    else:
      hfield_z_offset = 0

    material_name = color_by_height(spec, noise, unique_id, normalized_elevation)

    hfield_geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_HFIELD,
      hfieldname=field.name,
      pos=[
        self.size[0] / 2,
        self.size[1] / 2,
        hfield_z_offset,
      ],
      material=material_name,
    )

    if self.inverted:
      spawn_height = hfield_z_offset
    else:
      spawn_height = max_physical_height

    origin = np.array([self.size[0] / 2, self.size[1] / 2, spawn_height])

    flat_patches = _compute_flat_patches(
      noise,
      self.vertical_scale,
      self.horizontal_scale,
      hfield_z_offset,
      self.flat_patch_sampling,
      rng,
    )

    geom = TerrainGeometry(geom=hfield_geom, hfield=field)
    return TerrainOutput(origin=origin, geometries=[geom], flat_patches=flat_patches)


@dataclass(kw_only=True)
class HfRandomUniformTerrainCfg(SubTerrainCfg):
  """Configuration for a randomly sampled uniform noise heightfield sub-terrain.

  随机均匀噪声高度场子地形配置。
  采样低频网格并使用双三次样条 (RectBivariateSpline) 上采样平滑插值，模拟真实泥泞与凸凹崎岖地面。
  """

  noise_range: tuple[float, float]
  """Min and max height noise, in meters. / 随机高程噪声上下限（米）。"""

  noise_step: float = 0.005
  """Height quantization step, in meters. Sampled heights are multiples of this value within noise_range.
  高程离散采样量化步长（米）。
  """

  downsampled_scale: float | None = None
  """Spacing between randomly sampled height points before interpolation, in meters.
  样条插值前低频随机采样点的间距（米）。若为 None 则等于水平分辨率。
  """

  horizontal_scale: float = 0.1
  """Heightfield grid resolution along x and y, in meters per cell. / 水平网格分辨率（米/单元格）。"""

  vertical_scale: float = 0.005
  """Heightfield height resolution, in meters per integer unit of the noise array. / 垂直高程量化分辨率。"""

  base_thickness_ratio: float = 1.0
  """Ratio of the heightfield base thickness to its maximum surface height. / 地基厚度比例。"""

  border_width: float = 0.0
  """Width of the flat border around the terrain edges, in meters. / 边界平坦过渡带宽度（米）。"""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Generate smooth random uniform noise heightfield.

    生成样条平滑后的随机均匀噪声高度场。
    """
    del difficulty  # Unused / 该地形未受难度系数缩放

    body = spec.body("terrain")

    if self.border_width > 0 and self.border_width < self.horizontal_scale:
      raise ValueError(
        f"Border width ({self.border_width}) must be >= horizontal scale "
        f"({self.horizontal_scale})"
      )

    if self.downsampled_scale is None:
      downsampled_scale = self.horizontal_scale
    elif self.downsampled_scale < self.horizontal_scale:
      raise ValueError(
        f"Downsampled scale must be >= horizontal scale: "
        f"{self.downsampled_scale} < {self.horizontal_scale}"
      )
    else:
      downsampled_scale = self.downsampled_scale

    border_pixels = int(self.border_width / self.horizontal_scale)
    width_pixels = int(self.size[0] / self.horizontal_scale)
    length_pixels = int(self.size[1] / self.horizontal_scale)

    noise = np.zeros((width_pixels, length_pixels), dtype=np.int16)

    if border_pixels > 0:
      inner_width_pixels = width_pixels - 2 * border_pixels
      inner_length_pixels = length_pixels - 2 * border_pixels
      inner_size = (
        inner_width_pixels * self.horizontal_scale,
        inner_length_pixels * self.horizontal_scale,
      )

      width_downsampled = int(inner_size[0] / downsampled_scale)
      length_downsampled = int(inner_size[1] / downsampled_scale)

      height_min = int(self.noise_range[0] / self.vertical_scale)
      height_max = int(self.noise_range[1] / self.vertical_scale)
      height_step = int(self.noise_step / self.vertical_scale)

      height_range = np.arange(height_min, height_max + height_step, height_step)
      height_field_downsampled = rng.choice(
        height_range, size=(width_downsampled, length_downsampled)
      )

      x = np.linspace(0, inner_size[0], width_downsampled)
      y = np.linspace(0, inner_size[1], length_downsampled)
      func = interpolate.RectBivariateSpline(x, y, height_field_downsampled)

      x_upsampled = np.linspace(0, inner_size[0], inner_width_pixels)
      y_upsampled = np.linspace(0, inner_size[1], inner_length_pixels)
      z_upsampled = func(x_upsampled, y_upsampled)

      noise[
        border_pixels : -border_pixels if border_pixels else width_pixels,
        border_pixels : -border_pixels if border_pixels else length_pixels,
      ] = np.rint(z_upsampled).astype(np.int16)
    else:
      width_downsampled = int(self.size[0] / downsampled_scale)
      length_downsampled = int(self.size[1] / downsampled_scale)
      height_min = int(self.noise_range[0] / self.vertical_scale)
      height_max = int(self.noise_range[1] / self.vertical_scale)
      height_step = int(self.noise_step / self.vertical_scale)

      height_range = np.arange(height_min, height_max + height_step, height_step)
      height_field_downsampled = rng.choice(
        height_range, size=(width_downsampled, length_downsampled)
      )

      x = np.linspace(0, self.size[0], width_downsampled)
      y = np.linspace(0, self.size[1], length_downsampled)
      func = interpolate.RectBivariateSpline(x, y, height_field_downsampled)

      x_upsampled = np.linspace(0, self.size[0], width_pixels)
      y_upsampled = np.linspace(0, self.size[1], length_pixels)
      z_upsampled = func(x_upsampled, y_upsampled)
      noise = np.rint(z_upsampled).astype(np.int16)

    elevation_min = np.min(noise)
    elevation_max = np.max(noise)
    elevation_range = (
      elevation_max - elevation_min if elevation_max != elevation_min else 1
    )

    max_physical_height = elevation_range * self.vertical_scale
    base_thickness = max_physical_height * self.base_thickness_ratio

    if elevation_range > 0:
      normalized_elevation = (noise - elevation_min) / elevation_range
    else:
      normalized_elevation = np.zeros_like(noise)

    unique_id = uuid.uuid4().hex
    field = spec.add_hfield(
      name=f"hfield_{unique_id}",
      size=[
        self.size[0] / 2,
        self.size[1] / 2,
        max_physical_height,
        base_thickness,
      ],
      nrow=noise.shape[0],
      ncol=noise.shape[1],
      userdata=normalized_elevation.flatten().astype(np.float32).tolist(),
    )

    material_name = color_by_height(spec, noise, unique_id, normalized_elevation)

    hfield_geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_HFIELD,
      hfieldname=field.name,
      pos=[self.size[0] / 2, self.size[1] / 2, 0],
      material=material_name,
    )

    spawn_height = (self.noise_range[0] + self.noise_range[1]) / 2
    origin = np.array([self.size[0] / 2, self.size[1] / 2, spawn_height])

    flat_patches = _compute_flat_patches(
      noise,
      self.vertical_scale,
      self.horizontal_scale,
      0,
      self.flat_patch_sampling,
      rng,
    )

    geom = TerrainGeometry(geom=hfield_geom, hfield=field)
    return TerrainOutput(origin=origin, geometries=[geom], flat_patches=flat_patches)


@dataclass(kw_only=True)
class HfWaveTerrainCfg(SubTerrainCfg):
  """Configuration for a sinusoidal wave heightfield sub-terrain.

  连续正弦波浪高度场子地形配置。
  在水平 x 和 y 方向叠加周期性余弦与正弦波：
  $$z(x, y) = A \cdot (\cos(k y) + \sin(k x))$$
  """

  amplitude_range: tuple[float, float]
  """Min and max wave amplitude, in meters. Interpolated by difficulty.
  波浪振幅范围（米），随难度动态插值。
  """

  num_waves: int = 1
  """Number of complete wave cycles along the terrain length. / 地形长度范围内的完整波浪周期数。"""

  horizontal_scale: float = 0.1
  """Heightfield grid resolution along x and y, in meters per cell. / 水平网格分辨率。"""

  vertical_scale: float = 0.005
  """Heightfield height resolution, in meters per integer unit of the noise array. / 垂直量化分辨率。"""

  base_thickness_ratio: float = 0.25
  """Ratio of the heightfield base thickness to its maximum surface height. / 地基厚度比例。"""

  border_width: float = 0.0
  """Width of the flat border around the terrain edges, in meters. / 边缘平坦边界宽度。"""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Generate wave heightfield geom. / 生成正弦波浪高度场几何体。"""
    body = spec.body("terrain")

    if self.num_waves <= 0:
      raise ValueError(f"Number of waves must be positive. Got: {self.num_waves}")

    if self.border_width > 0 and self.border_width < self.horizontal_scale:
      raise ValueError(
        f"Border width ({self.border_width}) must be >= horizontal scale "
        f"({self.horizontal_scale})"
      )

    amplitude = self.amplitude_range[0] + difficulty * (
      self.amplitude_range[1] - self.amplitude_range[0]
    )

    border_pixels = int(self.border_width / self.horizontal_scale)
    width_pixels = int(self.size[0] / self.horizontal_scale)
    length_pixels = int(self.size[1] / self.horizontal_scale)

    noise = np.zeros((width_pixels, length_pixels), dtype=np.int16)

    if border_pixels > 0:
      inner_width_pixels = width_pixels - 2 * border_pixels
      inner_length_pixels = length_pixels - 2 * border_pixels

      amplitude_pixels = int(0.5 * amplitude / self.vertical_scale)
      wave_length = inner_length_pixels / self.num_waves
      wave_number = 2 * np.pi / wave_length

      x = np.arange(0, inner_width_pixels)
      y = np.arange(0, inner_length_pixels)
      xx, yy = np.meshgrid(x, y, sparse=True)
      xx = xx.reshape(inner_width_pixels, 1)
      yy = yy.reshape(1, inner_length_pixels)

      hf_raw = amplitude_pixels * (np.cos(yy * wave_number) + np.sin(xx * wave_number))

      noise[
        border_pixels : -border_pixels if border_pixels else width_pixels,
        border_pixels : -border_pixels if border_pixels else length_pixels,
      ] = np.rint(hf_raw).astype(np.int16)
    else:
      amplitude_pixels = int(0.5 * amplitude / self.vertical_scale)
      wave_length = length_pixels / self.num_waves
      wave_number = 2 * np.pi / wave_length

      x = np.arange(0, width_pixels)
      y = np.arange(0, length_pixels)
      xx, yy = np.meshgrid(x, y, sparse=True)
      xx = xx.reshape(width_pixels, 1)
      yy = yy.reshape(1, length_pixels)

      hf_raw = amplitude_pixels * (np.cos(yy * wave_number) + np.sin(xx * wave_number))
      noise = np.rint(hf_raw).astype(np.int16)

    elevation_min = np.min(noise)
    elevation_max = np.max(noise)
    elevation_range = (
      elevation_max - elevation_min if elevation_max != elevation_min else 1
    )

    max_physical_height = elevation_range * self.vertical_scale
    base_thickness = max_physical_height * self.base_thickness_ratio

    if elevation_range > 0:
      normalized_elevation = (noise - elevation_min) / elevation_range
    else:
      normalized_elevation = np.zeros_like(noise)

    unique_id = uuid.uuid4().hex
    field = spec.add_hfield(
      name=f"hfield_{unique_id}",
      size=[
        self.size[0] / 2,
        self.size[1] / 2,
        max_physical_height,
        base_thickness,
      ],
      nrow=noise.shape[0],
      ncol=noise.shape[1],
      userdata=normalized_elevation.flatten().astype(np.float32).tolist(),
    )

    material_name = color_by_height(spec, noise, unique_id, normalized_elevation)

    hfield_geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_HFIELD,
      hfieldname=field.name,
      pos=[self.size[0] / 2, self.size[1] / 2, -max_physical_height / 2],
      material=material_name,
    )

    spawn_height = 0.0
    origin = np.array([self.size[0] / 2, self.size[1] / 2, spawn_height])

    flat_patches = _compute_flat_patches(
      noise,
      self.vertical_scale,
      self.horizontal_scale,
      -max_physical_height / 2,
      self.flat_patch_sampling,
      rng,
    )

    geom = TerrainGeometry(geom=hfield_geom, hfield=field)
    return TerrainOutput(origin=origin, geometries=[geom], flat_patches=flat_patches)


@dataclass(kw_only=True)
class HfDiscreteObstaclesTerrainCfg(SubTerrainCfg):
  """Configuration for discrete obstacle pits and bumps on a heightfield.

  离散障碍物高度场子地形配置。
  在平坦表面上随机布设凸起石块（Bumps）与下沉凹坑（Pits），用于足式机器人避障越障导航训练。
  """

  obstacle_height_mode: Literal["choice", "fixed"] = "choice"
  """How obstacle heights are chosen. "choice" randomly picks from [-h, -h/2,
  h/2, h] (mix of pits and bumps); "fixed" uses h for all obstacles.
  障碍物高度采样模式："choice" 随机混合正向凸起与负向下凹坑；"fixed" 仅生成正向凸起。
  """

  obstacle_width_range: tuple[float, float]
  """Min and max obstacle width, in meters. / 障碍物水平宽度范围（米）。"""

  obstacle_height_range: tuple[float, float]
  """Min and max obstacle height, in meters. Interpolated by difficulty. / 障碍物高度范围（米）。"""

  num_obstacles: int
  """Number of obstacles to place on the terrain. / 生成的障碍物总数量。"""

  platform_width: float = 1.0
  """Side length of the obstacle-free flat square at the terrain center, in meters. / 中心无障碍安全平台边长（米）。"""

  horizontal_scale: float = 0.1
  """Heightfield grid resolution along x and y, in meters per cell. / 水平网格分辨率。"""

  vertical_scale: float = 0.005
  """Heightfield height resolution, in meters per integer unit of the noise array. / 垂直量化分辨率。"""

  base_thickness_ratio: float = 1.0
  """Ratio of the heightfield base thickness to its maximum surface height. / 地基厚度比例。"""

  border_width: float = 0.0
  """Width of the flat border around the terrain edges, in meters. / 边界外框宽度（米）。"""

  square_obstacles: bool = False
  """If True, obstacles have equal width and length. If False, each dimension is sampled independently.
  若为 True 强制生成正方形障碍；若为 False 长宽独立随机采样。
  """

  origin_z_offset: float = 0.0
  """Vertical offset added to spawn origin height (meters).
  出生点高度垂直偏置（米），防止刚体机器人在生成时足底嵌入地面。
  """

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Generate discrete obstacles heightfield geom. / 生成离散障碍物高度场几何体。"""
    body = spec.body("terrain")

    if self.border_width > 0 and self.border_width < self.horizontal_scale:
      raise ValueError(
        f"Border width ({self.border_width}) must be >= horizontal scale "
        f"({self.horizontal_scale})"
      )

    obs_height = self.obstacle_height_range[0] + difficulty * (
      self.obstacle_height_range[1] - self.obstacle_height_range[0]
    )

    border_pixels = int(self.border_width / self.horizontal_scale)
    width_pixels = int(self.size[0] / self.horizontal_scale)
    length_pixels = int(self.size[1] / self.horizontal_scale)

    obs_h = int(obs_height / self.vertical_scale)
    obs_width_min = int(self.obstacle_width_range[0] / self.horizontal_scale)
    obs_width_max = int(self.obstacle_width_range[1] / self.horizontal_scale)
    platform_pixels = int(self.platform_width / self.horizontal_scale)

    if border_pixels > 0:
      inner_width_pixels = width_pixels - 2 * border_pixels
      inner_length_pixels = length_pixels - 2 * border_pixels
    else:
      inner_width_pixels = width_pixels
      inner_length_pixels = length_pixels

    noise = np.zeros((inner_width_pixels, inner_length_pixels), dtype=np.int16)

    obs_width_range = np.arange(obs_width_min, obs_width_max + 1, 4)
    if len(obs_width_range) == 0:
      obs_width_range = np.array([obs_width_min])

    # Stamp obstacles onto the height grid / 将障碍物随机烙印到高度图上
    for _ in range(self.num_obstacles):
      if self.obstacle_height_mode == "choice":
        h = rng.choice(np.array([-obs_h, -obs_h // 2, obs_h // 2, obs_h]))
      else:
        h = obs_h

      w = rng.choice(obs_width_range)
      obs_len = w if self.square_obstacles else rng.choice(obs_width_range)

      x_range = np.arange(0, inner_width_pixels, 4)
      y_range = np.arange(0, inner_length_pixels, 4)
      if len(x_range) == 0 or len(y_range) == 0:
        continue
      x = rng.choice(x_range)
      y = rng.choice(y_range)

      x_end = min(x + w, inner_width_pixels)
      y_end = min(y + obs_len, inner_length_pixels)
      noise[x:x_end, y:y_end] = h

    # Clear center platform / 清空中央出生安全平台
    cx = inner_width_pixels // 2
    cy = inner_length_pixels // 2
    half_pf = platform_pixels // 2
    x0 = max(cx - half_pf, 0)
    x1 = min(cx + half_pf, inner_width_pixels)
    y0 = max(cy - half_pf, 0)
    y1 = min(cy + half_pf, inner_length_pixels)
    noise[x0:x1, y0:y1] = 0

    if border_pixels > 0:
      outer_noise = np.zeros((width_pixels, length_pixels), dtype=np.int16)
      outer_noise[
        border_pixels : border_pixels + inner_width_pixels,
        border_pixels : border_pixels + inner_length_pixels,
      ] = noise
      noise = outer_noise

    elevation_min = np.min(noise)
    elevation_max = np.max(noise)
    elevation_range = (
      elevation_max - elevation_min if elevation_max != elevation_min else 1
    )

    max_physical_height = elevation_range * self.vertical_scale
    base_thickness = max_physical_height * self.base_thickness_ratio

    if elevation_range > 0:
      normalized_elevation = (noise - elevation_min) / elevation_range
    else:
      normalized_elevation = np.zeros_like(noise)

    unique_id = uuid.uuid4().hex
    field = spec.add_hfield(
      name=f"hfield_{unique_id}",
      size=[
        self.size[0] / 2,
        self.size[1] / 2,
        max_physical_height,
        base_thickness,
      ],
      nrow=noise.shape[0],
      ncol=noise.shape[1],
      userdata=normalized_elevation.flatten().astype(np.float32).tolist(),
    )

    # For "choice" mode, obstacles can be negative (pits), so offset the
    # geom down so that the zero-level of the noise aligns with z=0.
    # 若存在负向凹坑，则将 geom 下移使零位对齐 z=0
    if self.obstacle_height_mode == "choice":
      hfield_z_offset = elevation_min * self.vertical_scale
    else:
      hfield_z_offset = 0

    material_name = color_by_height(spec, noise, unique_id, normalized_elevation)

    hfield_geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_HFIELD,
      hfieldname=field.name,
      pos=[
        self.size[0] / 2,
        self.size[1] / 2,
        hfield_z_offset,
      ],
      material=material_name,
    )

    spawn_height = self.origin_z_offset
    origin = np.array([self.size[0] / 2, self.size[1] / 2, spawn_height])

    flat_patches = _compute_flat_patches(
      noise,
      self.vertical_scale,
      self.horizontal_scale,
      hfield_z_offset,
      self.flat_patch_sampling,
      rng,
    )

    geom = TerrainGeometry(geom=hfield_geom, hfield=field)
    return TerrainOutput(origin=origin, geometries=[geom], flat_patches=flat_patches)


@dataclass(kw_only=True)
class HfPerlinNoiseTerrainCfg(SubTerrainCfg):
  """Configuration for a multi-octave fractal Perlin noise heightfield sub-terrain.

  多频段分形柏林噪声高度场子地形配置。
  模拟真实野外天然起伏山地与丘陵地表。
  """

  height_range: tuple[float, float]
  """Min and max target peak height (meters), scaled with curriculum difficulty. / 目标山峰起伏最大落差范围（米）。"""

  octaves: int = 4
  """Number of frequency octaves. / 柏林分形倍频层数。"""

  persistence: float = 0.5
  """Amplitude decay ratio per octave. / 高频衰减持久度。"""

  lacunarity: float = 2.0
  """Frequency multiplier per octave. / 间隙度倍数。"""

  scale: float = 10.0
  """Feature spatial frequency scale. / 特征空间尺度。"""

  horizontal_scale: float = 0.1
  """Horizontal grid resolution in meters per cell. / 水平网格间距。"""

  resolution: float = 0.05
  """Pixel size / distance between grid points. / 采样像素物理分辨率。"""

  base_thickness_ratio: float = 1.0
  """Ratio of base thickness to max surface height. / 地基厚度比例。"""

  border_width: float = 0.0
  """Flat border width in meters. / 边缘平坦边界宽度。"""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Generate fractal Perlin noise heightfield. / 生成分形柏林噪声高度场。"""
    body = spec.body("terrain")

    if self.border_width > 0 and self.border_width < self.horizontal_scale:
      raise ValueError(
        f"Border width ({self.border_width}) must be >= "
        f"horizontal_scale ({self.horizontal_scale})"
      )

    target_height = self.height_range[0] + difficulty * (
      self.height_range[1] - self.height_range[0]
    )

    grid_spacing = self.resolution
    effective_scale = self.scale * (self.resolution / self.horizontal_scale)

    border_pixels = int(self.border_width / grid_spacing)
    width_pixels = int(self.size[0] / grid_spacing)
    length_pixels = int(self.size[1] / grid_spacing)

    if border_pixels > 0:
      inner_width_pixels = width_pixels - 2 * border_pixels
      inner_length_pixels = length_pixels - 2 * border_pixels
      noise_raw = _fractal_perlin_noise_2d(
        inner_width_pixels,
        inner_length_pixels,
        rng,
        octaves=self.octaves,
        persistence=self.persistence,
        lacunarity=self.lacunarity,
        scale=effective_scale,
      )
      # Normalize to [0, 1] / 归一化至 [0, 1]
      noise_min, noise_max = noise_raw.min(), noise_raw.max()
      noise_range = noise_max - noise_min if noise_max > noise_min else 1.0
      inner_normalized = (noise_raw - noise_min) / noise_range

      normalized_elevation = np.zeros((width_pixels, length_pixels), dtype=np.float32)
      normalized_elevation[
        border_pixels:-border_pixels,
        border_pixels:-border_pixels,
      ] = inner_normalized
    else:
      noise_raw = _fractal_perlin_noise_2d(
        width_pixels,
        length_pixels,
        rng,
        octaves=self.octaves,
        persistence=self.persistence,
        lacunarity=self.lacunarity,
        scale=effective_scale,
      )
      noise_min, noise_max = noise_raw.min(), noise_raw.max()
      noise_range = noise_max - noise_min if noise_max > noise_min else 1.0
      normalized_elevation = ((noise_raw - noise_min) / noise_range).astype(np.float32)

    max_physical_height = target_height
    base_thickness = max_physical_height * self.base_thickness_ratio

    unique_id = uuid.uuid4().hex
    field = spec.add_hfield(
      name=f"hfield_{unique_id}",
      size=[
        self.size[0] / 2,
        self.size[1] / 2,
        max_physical_height,
        base_thickness,
      ],
      nrow=normalized_elevation.shape[0],
      ncol=normalized_elevation.shape[1],
      userdata=normalized_elevation.flatten().tolist(),
    )

    material_name = color_by_height(
      spec, normalized_elevation, unique_id, normalized_elevation
    )

    hfield_geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_HFIELD,
      hfieldname=field.name,
      pos=[
        self.size[0] / 2,
        self.size[1] / 2,
        0,
      ],
      material=material_name,
    )

    spawn_height = max_physical_height
    origin = np.array([self.size[0] / 2, self.size[1] / 2, spawn_height])

    # For flat patches, we pass the absolute physical heights.
    flat_patches = _compute_flat_patches(
      normalized_elevation * max_physical_height,
      1.0,  # vertical_scale is 1.0 because we already have physical heights
      grid_spacing,
      0,
      self.flat_patch_sampling,
      rng,
    )

    geom = TerrainGeometry(geom=hfield_geom, hfield=field)
    return TerrainOutput(origin=origin, geometries=[geom], flat_patches=flat_patches)
