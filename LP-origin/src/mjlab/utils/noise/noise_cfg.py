"""Noise configurations and parameter definitions.

噪声项配置基类与派生配置模块 (Noise Configurations)
--------------------------------------------------
定义注入到观测项中的基础随机扰动类型及数学结合模式：
1. 算子模式 (operation):
   - "add": 加性噪声 ($x_{noisy} = x + \epsilon$)
   - "scale": 乘性噪声 ($x_{noisy} = x \cdot \epsilon$)
   - "abs": 绝对替换噪声 ($x_{noisy} = \epsilon$)
2. 具体分布类型:
   - `ConstantNoiseCfg`: 恒定偏置扰动
   - `UniformNoiseCfg`: 均匀分布噪声 $\epsilon \sim \mathcal{U}(n_{min}, n_{max})$
   - `GaussianNoiseCfg`: 高斯分布噪声 $\epsilon \sim \mathcal{N}(\mu, \sigma^2)$
3. 噪声模型包装配置:
   - `NoiseModelCfg`: 基础噪声模型配置
   - `NoiseModelWithAdditiveBiasCfg`: 带回合固定零点偏置的高阶噪声模型配置
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import ClassVar, Literal

import torch
from typing_extensions import override

from mjlab.utils.noise import noise_model

# Type alias for noise parameters: scalar or per-dimension values.
# 噪声参数类型别名：标量或按维度指定的元组
NoiseParam = float | tuple[float, ...]


@dataclass(kw_only=True)
class NoiseCfg(abc.ABC):
  """Base configuration for a noise term.

  噪声项基础抽象配置类。
  """

  operation: Literal["add", "scale", "abs"] = "add"
  """噪声结合算子类型："add" 加性、"scale" 乘性、"abs" 绝对赋值。"""

  # Cache for converted tensors, keyed by device string.
  # 跨设备张量缓存，避免每次前向调用重复将标量/元组转换为 PyTorch Tensor
  _tensor_cache: dict[str, dict[str, torch.Tensor]] = field(
    default_factory=dict, init=False, repr=False
  )

  def _get_cached_tensor(
    self, name: str, value: NoiseParam, device: torch.device
  ) -> torch.Tensor:
    """Get a cached tensor for the given parameter on the specified device.

    获取指定设备上缓存的参数张量。
    """
    device_key = str(device)
    if device_key not in self._tensor_cache:
      self._tensor_cache[device_key] = {}
    if name not in self._tensor_cache[device_key]:
      self._tensor_cache[device_key][name] = torch.tensor(value, device=device)
    return self._tensor_cache[device_key][name]

  @abc.abstractmethod
  def apply(self, data: torch.Tensor) -> torch.Tensor:
    """Apply noise to the input data.

    将噪声施加到输入张量上。
    """


@dataclass
class ConstantNoiseCfg(NoiseCfg):
  """Constant noise configuration. 恒定偏置噪声配置。"""

  bias: NoiseParam = 0.0
  """偏置量数值。"""

  @override
  def apply(self, data: torch.Tensor) -> torch.Tensor:
    bias = self._get_cached_tensor("bias", self.bias, data.device)

    if self.operation == "add":
      return data + bias
    elif self.operation == "scale":
      return data * bias
    elif self.operation == "abs":
      return torch.zeros_like(data) + bias
    else:
      raise ValueError(f"Unsupported noise operation: {self.operation}")


@dataclass
class UniformNoiseCfg(NoiseCfg):
  """Uniform noise configuration. 均匀分布噪声配置：U(n_min, n_max)。"""

  n_min: NoiseParam = -1.0
  """均匀噪声下界。"""
  n_max: NoiseParam = 1.0
  """均匀噪声上界。"""

  def __post_init__(self):
    if isinstance(self.n_min, float) and isinstance(self.n_max, float):
      if self.n_min >= self.n_max:
        raise ValueError(f"n_min ({self.n_min}) must be less than n_max ({self.n_max})")

  @override
  def apply(self, data: torch.Tensor) -> torch.Tensor:
    n_min = self._get_cached_tensor("n_min", self.n_min, data.device)
    n_max = self._get_cached_tensor("n_max", self.n_max, data.device)

    # Generate uniform noise in [0, 1) and scale to [n_min, n_max).
    noise = torch.rand_like(data) * (n_max - n_min) + n_min

    if self.operation == "add":
      return data + noise
    elif self.operation == "scale":
      return data * noise
    elif self.operation == "abs":
      return noise
    else:
      raise ValueError(f"Unsupported noise operation: {self.operation}")


@dataclass
class GaussianNoiseCfg(NoiseCfg):
  """Gaussian noise configuration. 高斯正态分布噪声配置：N(mean, std^2)。"""

  mean: NoiseParam = 0.0
  """高斯均值。"""
  std: NoiseParam = 1.0
  """高斯标准差。"""

  def __post_init__(self):
    if isinstance(self.std, float) and self.std <= 0:
      raise ValueError(f"std ({self.std}) must be positive")

  @override
  def apply(self, data: torch.Tensor) -> torch.Tensor:
    mean = self._get_cached_tensor("mean", self.mean, data.device)
    std = self._get_cached_tensor("std", self.std, data.device)

    # Generate standard normal noise and scale.
    noise = mean + std * torch.randn_like(data)

    if self.operation == "add":
      return data + noise
    elif self.operation == "scale":
      return data * noise
    elif self.operation == "abs":
      return noise
    else:
      raise ValueError(f"Unsupported noise operation: {self.operation}")


##
# Noise models. (噪声模型配置)
##


@dataclass(kw_only=True)
class NoiseModelCfg:
  """Configuration for a noise model.

  噪声模型基础配置类。
  """

  noise_cfg: NoiseCfg
  """具体噪声生成项配置。"""

  class_type: ClassVar[type[noise_model.NoiseModel]] = noise_model.NoiseModel
  """绑定的噪声模型实现类。"""

  def __init_subclass__(cls, class_type: type[noise_model.NoiseModel]):
    cls.class_type = class_type


@dataclass(kw_only=True)
class NoiseModelWithAdditiveBiasCfg(
  NoiseModelCfg, class_type=noise_model.NoiseModelWithAdditiveBias
):
  """Configuration for an additive Gaussian noise with bias model.

  带回合恒定加性偏置的高阶噪声模型配置（模拟传感器上电校准零漂 + 高斯抖动）。
  """

  bias_noise_cfg: NoiseCfg | None = None
  """回合初采样初始偏置的噪声项配置。"""
  sample_bias_per_component: bool = True
  """是否按多维分量独立采样偏置。"""

  def __post_init__(self):
    if self.bias_noise_cfg is None:
      raise ValueError(
        "bias_noise_cfg must be specified for NoiseModelWithAdditiveBiasCfg"
      )
