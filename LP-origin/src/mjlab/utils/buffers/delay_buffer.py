"""Delay buffer for stochastically delayed observations.

随机时延观测缓冲区模块 (Stochastic Delay Buffer)
----------------------------------------------
用于模拟机器人实机传感器采集传输、CAN 总线及控制循环中客观存在的时变通信延迟：
1. 核心时延机制：
   封装 `CircularBuffer`，每步根据采样生成的离散时延步数 $\tau \sim [\tau_{min}, \tau_{max}]$，
   从滚动历史中提取 $T - \tau$ 时刻的历史帧作为当前观测输入。
2. 时延更新策略 (Lag Update Policy)：
   - 单步更新 (update_period=0): 每一时间步皆可独立采样新时延
   - 周期性更新 (update_period=N): 每隔 N 步才重新刷新采样
   - 错峰相位更新 (per_env_phase=True): 各并行环境随机分配 $[0, N)$ 相位偏置，避免全体环境同时跳变
   - 保持概率 (hold_prob): 允许以一定概率维持上一时刻时延，建模延迟的时间相关性 (temporal correlation)
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from mjlab.utils.buffers import CircularBuffer


class DelayBuffer:
  """Serve stochastically delayed observations from a rolling history.

  随机延迟观测服务组件：
  基于环形历史缓冲区，向智能体输出经过随机延迟模拟后的历史传感器数据。

  Wraps a CircularBuffer to simulate observation delays by returning frames from T-lag
  timesteps ago, where lag is sampled from [min_lag, max_lag].

  Core Behavior
  =============

  At each timestep:
    1. Append new observation to history
    2. Sample or hold lag value (0 = no delay, 3 = 3 timesteps old)
    3. Return observation from T-lag

  Example with lag=2:
    t=0: append obs_0 → return obs_0 (not enough history)
    t=1: append obs_1 → return obs_0 (clamped to available history)
    t=2: append obs_2 → return obs_0 (lag=2, so T-2 = 0)
    t=3: append obs_3 → return obs_1 (lag=2, so T-2 = 1)

  Lag Update Policy
  =================

  Lags can be refreshed every step or periodically:

    **Every-step updates (update_period=0)**
      Each timestep may sample a new lag (subject to hold_prob).

    **Periodic updates (update_period=N)**
      Lags refresh only every N steps per environment:
        if (step_count + phase_offset) % N == 0:
            sample new lag
        else:
            keep previous lag

    **Staggered updates (per_env_phase=True)**
      Each environment gets a random phase_offset ∈ [0, N), causing
      lag updates to occur on different timesteps:
        Env 0: updates at t=0, N, 2N, ...
        Env 1: updates at t=3, N+3, 2N+3, ...
        Env 2: updates at t=7, N+7, 2N+7, ...

    **Hold probability (hold_prob=0.2)**
      Even when an update would occur, keep previous lag with 20% chance.
      Creates temporal correlation in delay patterns.

  Per-Environment vs Shared Lags
  ==============================

    **per_env=True** (default)
      Each environment has independent lag:
        Batch 0: lag=1 → returns obs from t-1
        Batch 1: lag=3 → returns obs from t-3
        Batch 2: lag=0 → returns current obs

    **per_env=False**
      All environments share one sampled lag:
        All batches: lag=2 → all return obs from t-2

  Reset Behavior
  ==============

    reset(batch_ids=[1]) clears history for specified environments:
      - Sets lag and step counter to zero
      - Clears circular buffer for those rows
      - Next append backfills their history with first new value
      - Until that append, compute() returns zeros for reset rows

  Args:
    min_lag (int, optional): Minimum lag (inclusive). Must be >= 0. 最小延迟步数。
    max_lag (int, optional): Maximum lag (inclusive). Must be >= `min_lag`. 最大延迟步数。
    batch_size (int, optional): Number of parallel environments (leading
      dimension of inputs). 并行环境批大小。
    device (str, optional): Torch device for storage and RNG. 显存设备。
    per_env (bool, optional): If True, sample a separate lag per environment;
      otherwise sample one lag and share it across environments. 是否分环境独立采样时延。
    hold_prob (float, optional): Probability in `[0.0, 1.0]` to keep the previous
      lag when an update would occur. Creates temporal correlation in delays. 保持上一延迟的概率。
    update_period (int, optional): If > 0, refresh lags every N steps per
      environment; if 0, consider updating every step. 延迟刷新更新周期。
    per_env_phase (bool, optional): If True and `update_period > 0`, each
      environment uses a different phase offset in `[0, update_period)`, causing
      staggered refresh steps across the batch. 是否错峰打散不同环境的刷新步数。
    generator (torch.Generator | None, optional): Optional RNG for sampling lags. 随机数生成器。
  """

  def __init__(
    self,
    min_lag: int = 0,
    max_lag: int = 3,
    batch_size: int = 1,
    device: str = "cpu",
    per_env: bool = True,
    hold_prob: float = 0.0,
    update_period: int = 0,
    per_env_phase: bool = True,
    generator: torch.Generator | None = None,
  ) -> None:
    if min_lag < 0:
      raise ValueError(f"min_lag must be >= 0, got {min_lag}")
    if max_lag < min_lag:
      raise ValueError(f"max_lag ({max_lag}) must be >= min_lag ({min_lag})")
    if not 0.0 <= hold_prob <= 1.0:
      raise ValueError(f"hold_prob must be in [0, 1], got {hold_prob}")
    if update_period < 0:
      raise ValueError(f"update_period must be >= 0, got {update_period}")

    self.min_lag = min_lag
    self.max_lag = max_lag
    self.batch_size = batch_size
    self.device = device
    self.per_env = per_env
    self.hold_prob = hold_prob
    self.update_period = update_period
    self.per_env_phase = per_env_phase
    self.generator = generator

    buffer_size = max_lag + 1 if max_lag > 0 else 1
    self._buffer = CircularBuffer(
      max_len=buffer_size, batch_size=batch_size, device=device
    )
    self._current_lags = torch.zeros(batch_size, dtype=torch.long, device=device)
    self._step_count = torch.zeros(batch_size, dtype=torch.long, device=device)

    if update_period > 0 and per_env_phase:
      self._phase_offsets = torch.randint(
        0,
        update_period,
        (batch_size,),
        dtype=torch.long,
        device=device,
        generator=generator,
      )
    else:
      self._phase_offsets = torch.zeros(batch_size, dtype=torch.long, device=device)

  @property
  def is_initialized(self) -> bool:
    """Check if buffer has been initialized with at least one append. 缓冲区是否已初始化。"""
    return self._buffer.is_initialized

  @property
  def current_lags(self) -> torch.Tensor:
    """Current lag per environment. Shape: (batch_size,). 各环境当前生效的延迟步数。"""
    return self._current_lags

  def set_lags(
    self,
    lags: torch.Tensor,
    batch_ids: Sequence[int] | torch.Tensor | slice | None = None,
  ) -> None:
    """Set lag values for specified environments.

    显式指定设定目标环境的时延步数。

    Args:
      lags: Lag values to set. Shape: (num_batch_ids,) or scalar.
      batch_ids: Batch indices to set, or None to set all.
    """
    idx = slice(None) if batch_ids is None else batch_ids
    self._current_lags[idx] = lags.clamp(self.min_lag, self.max_lag)

  def reset(
    self, batch_ids: Sequence[int] | torch.Tensor | slice | None = None
  ) -> None:
    """Reset specified environments to initial state.

    重置目标环境的时延状态与时钟偏置。

    Args:
      batch_ids: Batch indices to reset, or None to reset all.
    """
    if isinstance(batch_ids, slice):
      indices = range(*batch_ids.indices(self.batch_size))
      batch_ids = list(indices)

    self._buffer.reset(batch_ids=batch_ids)
    idx = slice(None) if batch_ids is None else batch_ids
    self._current_lags[idx] = 0
    self._step_count[idx] = 0
    if self.update_period > 0 and self.per_env_phase:
      new_phases = torch.randint(
        0,
        self.update_period,
        (self.batch_size,),
        dtype=torch.long,
        device=self.device,
        generator=self.generator,
      )
      self._phase_offsets[idx] = new_phases[idx]

  def append(self, data: torch.Tensor) -> None:
    """Append new observation to buffer.

    推入最新时刻的无延迟原始观测张量。

    Args:
      data: Observation tensor of shape (batch_size, ...).
    """
    self._buffer.append(data)

  def compute(self) -> torch.Tensor:
    """Compute delayed observation for current step.

    更新时延状态，并提取返回经延迟处理后的当前观测张量。

    Returns:
      Delayed observation with shape (batch_size, ...). 延迟观测张量。
    """
    if not self.is_initialized:
      raise RuntimeError("Buffer not initialized. Call append() first.")

    self._update_lags()

    # Clamp lags to valid range [0, buffer_length - 1].
    # Buffer may not be full yet (e.g., only 2 frames but sampled lag=3).
    # 限制时延不超过当前有效帧数，避免索引溢出
    valid_lags = torch.minimum(self._current_lags, self._buffer.current_length - 1)
    valid_lags = valid_lags.clamp_min(0)

    return self._buffer[valid_lags]

  def _update_lags(self) -> None:
    """Update current lags according to configured policy.

    依据周期性策略与错峰相位更新各环境当前延迟步数。
    """
    if self.update_period > 0:
      phase_adjusted_count = (self._step_count + self._phase_offsets) % (
        self.update_period
      )
      should_update = phase_adjusted_count == 0
    else:
      should_update = torch.ones(self.batch_size, dtype=torch.bool, device=self.device)
    new_lags = self._sample_lags(should_update)
    self._current_lags = torch.where(should_update, new_lags, self._current_lags)
    self._step_count += 1

  def _sample_lags(self, mask: torch.Tensor) -> torch.Tensor:
    """Sample new lags for specified environments.

    为标记需要刷新的环境采样新的时延候选值，并结合 hold_prob 保持概率计算最终值。

    Args:
      mask: Boolean mask of shape (batch_size,) indicating which envs to sample.

    Returns:
      New lags with shape (batch_size,).
    """
    if self.per_env:
      candidate_lags = torch.randint(
        self.min_lag,
        self.max_lag + 1,
        (self.batch_size,),
        dtype=torch.long,
        device=self.device,
        generator=self.generator,
      )
    else:
      shared_lag = torch.randint(
        self.min_lag,
        self.max_lag + 1,
        (1,),
        dtype=torch.long,
        device=self.device,
        generator=self.generator,
      )
      candidate_lags = shared_lag.expand(self.batch_size)

    if self.hold_prob > 0.0:
      should_sample = (
        torch.rand(
          self.batch_size,
          dtype=torch.float32,
          device=self.device,
          generator=self.generator,
        )
        >= self.hold_prob
      )
      update_mask = mask & should_sample
    else:
      update_mask = mask

    return torch.where(update_mask, candidate_lags, self._current_lags)
