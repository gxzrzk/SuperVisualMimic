"""Tests for Perlin noise terrain generation / 柏林噪声（Perlin Noise）高度场地形生成测试.

本测试模块验证基于多频多分形柏林噪声的高度场地形（HfPerlinNoiseTerrainCfg）生成器：
- 地形几何结构输出（TerrainOutput）：验证 MuJoCo 规格（MjSpec）中的 hfield 几何体与尺寸边界；
- 高度场归一化范围：验证网格数据位于 $[0, 1]$ 区间且呈现连续平滑的非平庸起伏；
- 网格分辨率与像元密度（Resolution & Pixel Count）：验证采样点数随几何尺寸与网格精度严格匹配；
- 边缘平坦边界缓冲区（Border Width）：验证外围保护边框区域平整一致，确保多块子地形在拼接时接缝平滑过渡。
"""

import mujoco
import numpy as np
import pytest

from mjlab.terrains.heightfield_terrains import HfPerlinNoiseTerrainCfg


@pytest.fixture
def rng() -> np.random.Generator:
  """Random number generator fixture / 随机数生成器 Fixture."""
  return np.random.default_rng(42)


def test_perlin_terrain_generation(rng: np.random.Generator):
  """Verify that Perlin noise terrain generates a valid TerrainOutput.
  
  测试柏林噪声地形生成有效的 TerrainOutput 对象，且高度场尺寸、数据范围归一化合法。
  """
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")

  cfg = HfPerlinNoiseTerrainCfg(
    proportion=1.0,
    size=(10.0, 10.0),
    height_range=(0.1, 0.5),
    octaves=4,
    persistence=0.5,
    lacunarity=2.0,
    scale=10.0,
    horizontal_scale=0.1,
    resolution=0.1,
  )

  output = cfg.function(difficulty=0.5, spec=spec, rng=rng)

  # Basic checks for TerrainOutput / 检查基础输出结构
  assert output.origin.shape == (3,)
  assert len(output.geometries) == 1
  assert output.geometries[0].geom is not None
  assert output.geometries[0].hfield is not None

  # Check hfield size / 检查高度场几何包围盒尺寸 [x/2, y/2, max_height, base_thickness]
  hfield = output.geometries[0].hfield
  assert hfield.size[0] == 5.0
  assert hfield.size[1] == 5.0
  assert hfield.size[2] > 0  # max height should be positive / 最大高度大于 0

  # Check hfield data / 检查网格数据点数与数值区间
  data = np.asarray(hfield.userdata)
  assert len(data) == 100 * 100  # (10.0/0.1) * (10.0/0.1)
  assert np.all(data >= 0.0)
  assert np.all(data <= 1.0)
  assert np.max(data) > 0.0  # it should not be flat 0 / 不为纯平全零

  # Check if height variation is present / 验证存在起伏落差
  assert np.min(data) < np.max(data)


def test_perlin_terrain_resolution(rng: np.random.Generator):
  """Verify that higher resolution increases pixel count.
  
  测试更细粒度的网格分辨率（如 0.05m）正确按比例放大高度场行数与列数（200x200）。
  """
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")

  cfg = HfPerlinNoiseTerrainCfg(
    proportion=1.0,
    size=(10.0, 10.0),
    height_range=(0.1, 0.5),
    horizontal_scale=0.1,
    resolution=0.05,  # 200 pixels
  )

  output = cfg.function(difficulty=0.5, spec=spec, rng=rng)
  hfield = output.geometries[0].hfield
  assert hfield is not None
  # (10.0 / 0.05) = 200
  assert hfield.nrow == 200
  assert hfield.ncol == 200
  assert len(hfield.userdata) == 200 * 200


def test_perlin_terrain_with_border(rng: np.random.Generator):
  """Verify Perlin noise terrain with a border.
  
  测试外围平坦边框保护区（border_width=2.0）的各边界像元高度恒定一致。
  """
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")

  cfg = HfPerlinNoiseTerrainCfg(
    proportion=1.0,
    size=(10.0, 10.0),
    height_range=(0.1, 0.5),
    border_width=2.0,
    horizontal_scale=0.1,
    resolution=0.1,
  )

  output = cfg.function(difficulty=0.5, spec=spec, rng=rng)
  hfield = output.geometries[0].hfield
  assert hfield is not None
  data = np.asarray(hfield.userdata).reshape(100, 100)

  # Border pixels: 2.0 / 0.1 = 20 / 边界像素宽度为 20
  border_pixels = 20
  top_border = data[:border_pixels, :]
  bottom_border = data[-border_pixels:, :]
  left_border = data[:, :border_pixels]
  right_border = data[:, -border_pixels:]

  # Check that each border segment is completely flat
  # 验证上下左右边界各自完全平整
  assert np.all(top_border == top_border[0, 0])
  assert np.all(bottom_border == bottom_border[0, 0])
  assert np.all(left_border == left_border[0, 0])
  assert np.all(right_border == right_border[0, 0])
