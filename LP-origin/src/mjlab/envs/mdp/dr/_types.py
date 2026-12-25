"""Extensible Operation and Distribution types for domain randomization.

领域随机化操作算子与分布类型定义 (Domain Randomization Types)
------------------------------------------------------------
定义领域随机化 (DR) 引擎中的核心算子 (Operation) 与采样分布 (Distribution)：
1. 算子类型 (Operation):
   - `abs`: 绝对值赋值操作 ($x_{new} = x_{rand}$)
   - `scale`: 比例缩放操作 ($x_{new} = x_{base} \cdot x_{rand}$)
   - `add`: 偏移相加操作 ($x_{new} = x_{base} + x_{rand}$)
2. 采样分布 (Distribution):
   - `uniform`: 均匀分布采样 $\mathcal{U}(a, b)$
   - `log_uniform`: 对数均匀分布采样 $\exp(\mathcal{U}(\ln a, \ln b))$
   - `gaussian`: 高斯分布采样 $\mathcal{N}(\mu, \sigma^2)$
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from mjlab.utils.lab_api.math import (
  sample_gaussian,
  sample_log_uniform,
  sample_uniform,
)


@dataclass(frozen=True)
class Operation:
  """A domain randomization operation.

  领域随机化算子 (Domain Randomization Operation)。

  Built-in operations (``abs``, ``scale``, ``add``) are provided as module-level
  instances. Users can create custom operations by instantiating this class directly
  and passing them wherever an operation string is accepted.

  The DR engine samples random values for each target axis, then writes the final
  result as:
  $$x_{new} = \mathrm{combine}(x_{base}, x_{rand})$$

  where ``base`` is either the compile-time default or the current model value,
  depending on ``uses_defaults``.

  Args:
    name: Human-readable identifier (used in error messages). 算子名称。
    initialize: Called once per randomization call to create the result tensor that
      gets filled axis by axis with sampled values. Receives the base values and
      returns a tensor of the same shape.
      初始化随机张量缓冲区的方法。例如 scale 初始化为 1，add 初始化为 0。
    combine: Called after all axes have been sampled. Receives the base values and the
      random values and returns the final tensor to write into the model field.
      组合函数，结合基准值与采样值计算最终写入模型的值。
    uses_defaults: When ``True``, the engine reads the original default field values
      captured at model compile time (preventing accumulation across repeated calls).
      When ``False``, the engine reads the current model values instead.
      是否基于编译期初始默认值（为 True 可防止多次重置时随机化累积发散）。
  """

  name: str
  initialize: Callable[[torch.Tensor], torch.Tensor]
  combine: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
  uses_defaults: bool

  def __repr__(self) -> str:
    return f"Operation({self.name!r})"


@dataclass(frozen=True)
class Distribution:
  """A domain randomization sampling distribution.

  领域随机化概率分布 (Domain Randomization Sampling Distribution)。

  Built-in distributions (``uniform``, ``log_uniform``, ``gaussian``) are provided as
  module-level instances. Users can create custom distributions by instantiating this
  class directly.

  Args:
    name: Human-readable identifier (used in error messages). 分布名称。
    sample: Called for each target axis. Receives ``(lower, upper, shape, device)`` and
      returns a tensor of random samples with the given shape on the given device.
      采样函数，接收区间上下界、形状与设备，返回采样生成的随机张量。
  """

  name: str
  sample: Callable[[torch.Tensor, torch.Tensor, tuple[int, ...], str], torch.Tensor]

  def __repr__(self) -> str:
    return f"Distribution({self.name!r})"


# Built-in operations. (内置预设算子)

abs = Operation(
  name="abs",
  initialize=torch.Tensor.clone,
  combine=lambda base, random: random,
  uses_defaults=False,
)
"""直接赋值算子：x_new = x_rand"""

scale = Operation(
  name="scale",
  initialize=torch.ones_like,
  combine=torch.mul,
  uses_defaults=True,
)
"""缩放乘法算子：x_new = x_base * x_rand"""

add = Operation(
  name="add",
  initialize=torch.zeros_like,
  combine=torch.add,
  uses_defaults=True,
)
"""偏置加法算子：x_new = x_base + x_rand"""

# Built-in distributions. (内置预设采样分布)

uniform = Distribution(
  name="uniform",
  sample=lambda lo, hi, shape, device: sample_uniform(lo, hi, shape, device=device),
)
"""均匀分布采样：U(lo, hi)"""

log_uniform = Distribution(
  name="log_uniform",
  sample=lambda lo, hi, shape, device: sample_log_uniform(lo, hi, shape, device=device),
)
"""对数均匀分布采样：exp(U(ln lo, ln hi))"""

gaussian = Distribution(
  name="gaussian",
  sample=lambda lo, hi, shape, device: sample_gaussian(lo, hi, shape, device=device),
)
"""高斯分布采样：N(mean=lo, std=hi)"""

# Resolution helpers. (注册表与解析辅助字典)

_OPERATION_REGISTRY: dict[str, Operation] = {
  "abs": abs,
  "scale": scale,
  "add": add,
}

_DISTRIBUTION_REGISTRY: dict[str, Distribution] = {
  "uniform": uniform,
  "log_uniform": log_uniform,
  "gaussian": gaussian,
}


def resolve_operation(op: Operation | str) -> Operation:
  """Resolve a string or Operation instance to an Operation.

  解析字符串名称或 Operation 实例为标准 Operation 对象。

  Args:
    op: 算子名称字符串或 Operation 对象。

  Returns:
    Operation 实例。

  Raises:
    ValueError: If the string does not match a built-in operation name.
  """
  if isinstance(op, Operation):
    return op
  try:
    return _OPERATION_REGISTRY[op]
  except KeyError:
    raise ValueError(
      f"Unknown operation: {op!r}. "
      f"Built-in operations: {list(_OPERATION_REGISTRY)}. "
      f"Pass an Operation instance for custom operations."
    ) from None


def resolve_distribution(dist: Distribution | str) -> Distribution:
  """Resolve a string or Distribution instance to a Distribution.

  解析字符串名称或 Distribution 实例为标准 Distribution 对象。

  Args:
    dist: 分布名称字符串或 Distribution 对象。

  Returns:
    Distribution 实例。

  Raises:
    ValueError: If the string does not match a built-in distribution name.
  """
  if isinstance(dist, Distribution):
    return dist
  try:
    return _DISTRIBUTION_REGISTRY[dist]
  except KeyError:
    raise ValueError(
      f"Unknown distribution: {dist!r}. "
      f"Built-in distributions: {list(_DISTRIBUTION_REGISTRY)}. "
      f"Pass a Distribution instance for custom distributions."
    ) from None
