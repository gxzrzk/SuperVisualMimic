"""Lightweight space definitions for environment observations and actions.

动作与观测空间轻量化抽象模块 (Spaces Definition)
-----------------------------------------------
专为高性能并行向量化强化学习打造的轻量级空间定义，替代沉重的 gymnasium.spaces：
1. `Space`: 基础空间结构（包含 shape 和 dtype 描述）
2. `Box`: 连续有界/无界欧氏空间（包含 low 与 high 上下限）
3. `Dict`: 包含多具名子空间的字典复合空间
4. `batch_space`: 将单个空间在最前侧扩展批处理维度 (batch_size)，生成向量化环境空间
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, overload

from typing_extensions import assert_never


@dataclass
class Space:
  """Base space class with shape and dtype information.

  状态空间基础数据类。
  """

  shape: tuple[int, ...] = ()
  """空间张量维度形状。"""
  dtype: Literal["float32", "int32", "int64", "uint8"] = "float32"
  """数据类型。"""


@dataclass
class Box(Space):
  """Continuous space with optional bounds.

  连续有界/无界多维张量空间 (类似 gym.spaces.Box)。
  """

  low: float | tuple[float, ...] = -math.inf
  """取值下界。"""
  high: float | tuple[float, ...] = math.inf
  """取值上界。"""


@dataclass
class Dict(Space):
  """Dictionary space containing multiple named subspaces.

  字典复合空间 (类似 gym.spaces.Dict)，包含多个命名子空间。
  """

  spaces: dict[str, Space] = field(default_factory=dict)
  """子空间映射字典。"""


@overload
def batch_space(space: Dict, batch_size: int) -> Dict: ...


@overload
def batch_space(space: Box, batch_size: int) -> Box: ...


@overload
def batch_space(space: Space, batch_size: int) -> Space: ...


def batch_space(space: Space, batch_size: int) -> Space:
  """Create a batched version of a space.

  创建包含批大小 (batch_size) 的向量化空间定义，在首维注入环境数量。

  Prepends batch_size dimension to the space's shape.

  Args:
      space: The space to batch. 基础单环境空间。
      batch_size: Number of parallel environments. 并行环境数量。

  Returns:
      New space with batched shape. 注入批维度后的新空间。
  """
  if isinstance(space, Dict):
    # For Dict spaces, batch each subspace.
    return Dict(
      spaces={
        key: batch_space(subspace, batch_size) for key, subspace in space.spaces.items()
      },
      shape=(batch_size,),
      dtype=space.dtype,
    )
  elif isinstance(space, Box):
    # For Box spaces, prepend batch dimension.
    batched_shape = (batch_size,) + space.shape
    return Box(
      shape=batched_shape,
      low=space.low,
      high=space.high,
      dtype=space.dtype,
    )
  elif isinstance(space, Space):
    # For generic Space, prepend batch dimension.
    batched_shape = (batch_size,) + space.shape
    return Space(shape=batched_shape, dtype=space.dtype)
  else:
    assert_never(space)
