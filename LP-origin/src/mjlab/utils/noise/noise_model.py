"""Noise models for observation terms.

噪声执行模型模块 (Noise Models)
-------------------------------
定义对环境状态与传感器观测执行噪声注入的计算类：
1. `NoiseModel`: 基础噪声模型，每个时间步无状态地对输入张量执行瞬时噪声采样。
2. `NoiseModelWithAdditiveBias`: 带回合恒定加性偏置的噪声模型：
   - 在 `reset()` 时为每个环境采样并锁定一个固定的硬件漂移偏置 $b \sim \mathcal{D}_{bias}$；
   - 在整个回合内，持续输出 $x_{noisy} = x + \epsilon_t + b$；
   - 极其逼真地建模了 IMU 加速度计/陀螺仪的长期零漂 (Run-to-run bias) 与高频测量白噪声。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from typing_extensions import override

if TYPE_CHECKING:
  from mjlab.utils.noise import noise_cfg


class NoiseModel:
  """Base class for noise models.

  噪声模型抽象基类。
  """

  def __init__(
    self, noise_model_cfg: noise_cfg.NoiseModelCfg, num_envs: int, device: str
  ):
    self._noise_model_cfg = noise_model_cfg
    self._num_envs = num_envs
    self._device = device

    # Validate configuration.
    if not hasattr(noise_model_cfg, "noise_cfg") or noise_model_cfg.noise_cfg is None:
      raise ValueError("NoiseModelCfg must have a valid noise_cfg")

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Reset noise model state. Override in subclasses if needed.

    重置噪声内部状态（基类无内部记忆）。
    """

  def __call__(self, data: torch.Tensor) -> torch.Tensor:
    """Apply noise to input data.

    对输入数据张量执行噪声变换。
    """
    assert self._noise_model_cfg.noise_cfg is not None
    return self._noise_model_cfg.noise_cfg.apply(data)


class NoiseModelWithAdditiveBias(NoiseModel):
  """Noise model with additional additive bias that is constant for the duration
  of the entire episode.

  带回合恒定加性偏置的噪声模型：
  在回合开始时为各环境采样专属零偏并在整个回合中保持恒定，每步额外叠加瞬时时步噪声。
  """

  def __init__(
    self,
    noise_model_cfg: noise_cfg.NoiseModelWithAdditiveBiasCfg,
    num_envs: int,
    device: str,
  ):
    super().__init__(noise_model_cfg, num_envs, device)

    # Validate bias configuration.
    if (
      not hasattr(noise_model_cfg, "bias_noise_cfg")
      or noise_model_cfg.bias_noise_cfg is None
    ):
      raise ValueError("NoiseModelWithAdditiveBiasCfg must have a valid bias_noise_cfg")

    self._bias_noise_cfg = noise_model_cfg.bias_noise_cfg
    self._sample_bias_per_component = noise_model_cfg.sample_bias_per_component

    # Initialize bias tensor.
    self._bias = torch.zeros((num_envs, 1), device=self._device)
    self._num_components: int | None = None
    self._bias_initialized = False

  @override
  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Reset bias values for specified environments.

    为指定环境重新采样回合恒定偏置。
    """
    indices = slice(None) if env_ids is None else env_ids
    # Sample new bias values.
    self._bias[indices] = self._bias_noise_cfg.apply(self._bias[indices])

  def _initialize_bias_shape(self, data_shape: torch.Size) -> None:
    """Initialize bias tensor shape based on data and configuration.

    根据输入观测张量实际维度动态初始化偏置张量形状。
    """
    if self._sample_bias_per_component and not self._bias_initialized:
      *_, self._num_components = data_shape
      # Expand bias to match number of components.
      self._bias = self._bias.repeat(1, self._num_components)
      self._bias_initialized = True
      # Resample bias with new shape.
      self.reset()

  @override
  def __call__(self, data: torch.Tensor) -> torch.Tensor:
    """Apply noise and additive bias to input data.

    施加瞬时噪声与回合加性偏置：x_noisy = Noise(x) + bias。
    """
    self._initialize_bias_shape(data.shape)
    noisy_data = super().__call__(data)
    return noisy_data + self._bias
