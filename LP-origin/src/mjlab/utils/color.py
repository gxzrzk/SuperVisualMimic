"""Color manipulation utilities for RGB/HSV conversions and transformations.

颜色空间转换与色彩操作工具模块 (Color Utilities)
------------------------------------------------
提供面向 3D 渲染与可视化界面的 RGB/RGBA/HSV 色彩转换与梯度插值：
1. 数据结构: `RGB`, `RGBA`, `HSV` 具名元组
2. 颜色空间转换: `rgb_to_hsv`, `hsv_to_rgb`
3. 色彩变换与调色板:
   - `brand_ramp`: 基于饱和度与亮度的渐变色板生成
   - `darken_rgba`: 颜色按比例暗化
   - `lighten_rgba`: 颜色向白色插值亮化
   - `adjust_saturation`: 饱和度增强/衰减调整
"""

from typing import NamedTuple, Tuple

import numpy as np


class RGB(NamedTuple):
  """RGB color with values in range [0, 1].

  归一化 RGB 颜色元组，分量取值在 [0, 1] 区间。
  """

  r: float
  g: float
  b: float

  def to_tuple(self) -> Tuple[float, float, float]:
    """Convert to tuple representation. 转换为标准三元组。"""
    return (self.r, self.g, self.b)

  @staticmethod
  def random(rng: np.random.Generator) -> "RGB":
    """Generate a random RGB color. 随机生成 RGB 颜色。"""
    return RGB(rng.random(), rng.random(), rng.random())


class RGBA(NamedTuple):
  """RGBA color with values in range [0, 1].

  带透明度 Alpha 通道的 RGBA 颜色元组。
  """

  r: float
  g: float
  b: float
  a: float

  @classmethod
  def from_rgb(cls, rgb: RGB, alpha: float = 1.0) -> "RGBA":
    """Create RGBA from RGB with specified alpha. 从 RGB 生成指定透明度的 RGBA。"""
    return cls(rgb.r, rgb.g, rgb.b, alpha)

  @staticmethod
  def random(rng: np.random.Generator, alpha: float = 1.0) -> "RGBA":
    """Generate a random RGBA color with specified alpha. 随机生成 RGBA 颜色。"""
    rgb = RGB.random(rng)
    return RGBA(rgb.r, rgb.g, rgb.b, alpha)


class HSV(NamedTuple):
  """HSV color representation.

  HSV 柱面颜色空间表示（色相 H、饱和度 S、明度 V 均归一化至 [0, 1]）。
  """

  h: float  # Hue in range [0, 1]. (色相)
  s: float  # Saturation in range [0, 1]. (饱和度)
  v: float  # Value in range [0, 1]. (明度)


def rgb_to_hsv(rgb: Tuple[float, float, float]) -> HSV:
  """Convert RGB to HSV color space.

  将归一化 RGB 转换为 HSV 色彩空间。

  Args:
    rgb: RGB color tuple with values in range [0, 1].

  Returns:
    HSV color representation.
  """
  r, g, b = rgb
  max_val = max(r, g, b)
  min_val = min(r, g, b)
  delta = max_val - min_val

  # Calculate Value. (计算明度)
  v = max_val

  # Calculate Saturation. (计算饱和度)
  s = 0.0 if max_val == 0 else delta / max_val

  # Calculate Hue. (计算色相)
  if delta == 0:
    h = 0.0
  elif max_val == r:
    h = ((g - b) / delta) % 6
  elif max_val == g:
    h = (b - r) / delta + 2
  else:
    h = (r - g) / delta + 4

  h /= 6.0  # Normalize to [0, 1].

  return HSV(h, s, v)


def hsv_to_rgb(hsv: HSV) -> Tuple[float, float, float]:
  """Convert HSV to RGB color space.

  将 HSV 色彩空间转换回 RGB。

  Args:
    hsv: HSV color representation.

  Returns:
    RGB color tuple with values in range [0, 1].
  """
  h, s, v = hsv.h, hsv.s, hsv.v

  i = int(h * 6)
  f = h * 6 - i
  p = v * (1 - s)
  q = v * (1 - f * s)
  t = v * (1 - (1 - f) * s)

  i %= 6

  if i == 0:
    return (v, t, p)
  elif i == 1:
    return (q, v, p)
  elif i == 2:
    return (p, v, t)
  elif i == 3:
    return (p, q, v)
  elif i == 4:
    return (t, p, v)
  else:
    return (v, p, q)


def clamp(value: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
  """Clamp a value between min and max. 数值范围截断。"""
  return max(min_val, min(value, max_val))


def brand_ramp(
  base_rgb: Tuple[float, float, float], t: float, alpha: float = 1.0
) -> Tuple[float, float, float, float]:
  """Create a color ramp from a base RGB color using parameter t.

  基于基准 RGB 颜色和参数 t 生成明暗与饱和度渐变色：
  t 从 0 到 1 线性调节明度 (0.75 -> 1.0) 和饱和度 (0.85 -> 1.10)。

  Args:
    base_rgb: Base RGB color tuple with values in range [0, 1]. 基准 RGB。
    t: Ramp parameter in range [0, 1], where 0 is darkest and 1 is brightest. 渐变参数。
    alpha: Alpha transparency value in range [0, 1]. 透明度。

  Returns:
    RGBA color tuple representing the ramped color. 目标 RGBA。
  """
  if not 0 <= t <= 1:
    raise ValueError(f"Parameter t must be in range [0, 1], got {t}")

  hsv = rgb_to_hsv(base_rgb)

  # Ramp value: interpolate from 0.75 to 1.0 based on t.
  new_v = 0.75 + 0.25 * t

  # Ramp saturation: scale from 85% to 110% of original based on t.
  saturation_factor = 0.85 + 0.25 * t
  new_s = clamp(hsv.s * saturation_factor)

  new_hsv = HSV(hsv.h, new_s, new_v)
  r, g, b = hsv_to_rgb(new_hsv)

  return (r, g, b, alpha)


def darken_rgba(
  rgba: Tuple[float, float, float, float], factor: float = 0.85
) -> Tuple[float, float, float, float]:
  """Darken an RGBA color by a given factor.

  按比例变暗 RGBA 颜色 (factor 取值在 [0, 1])。
  """
  if not 0 <= factor <= 1:
    raise ValueError(f"Factor must be in range [0, 1], got {factor}")

  r, g, b, a = rgba
  return (r * factor, g * factor, b * factor, a)


def lighten_rgba(
  rgba: Tuple[float, float, float, float], factor: float = 0.15
) -> Tuple[float, float, float, float]:
  """Lighten an RGBA color by interpolating towards white.

  通过向纯白色线性插值使 RGBA 颜色变亮。
  """
  if not 0 <= factor <= 1:
    raise ValueError(f"Factor must be in range [0, 1], got {factor}")

  r, g, b, a = rgba
  return (r + (1 - r) * factor, g + (1 - g) * factor, b + (1 - b) * factor, a)


def adjust_saturation(
  rgb: Tuple[float, float, float], factor: float
) -> Tuple[float, float, float]:
  """Adjust the saturation of an RGB color.

  调节 RGB 颜色的饱和度 (factor=0 为纯灰度，1 为原图，>1 提升艳丽度)。
  """
  hsv = rgb_to_hsv(rgb)
  new_s = clamp(hsv.s * factor)
  new_hsv = HSV(hsv.h, new_s, hsv.v)
  return hsv_to_rgb(new_hsv)
