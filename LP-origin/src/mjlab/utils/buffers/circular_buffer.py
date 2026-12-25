"""Circular buffer for storing a history of batched tensor data.

批量张量时序环形缓冲区模块 (Circular Buffer)
--------------------------------------------
专为强化学习时序观测设计的高性能 PyTorch GPU 环形队列：
1. 存储维度与外部视图转换：
   - 内部存储形态: (max_len, batch_size, ...) [时间优先，便于指针索引写入 self._buffer[pointer] = data]
   - 外部访问视图: (batch_size, max_len, ...) [环境优先，按时间严格正序从旧到新排列]
2. 历史回填机制 (Backfill Behavior):
   当新环境初次写入或刚重置完毕时，将首帧数据复制填满该行所有历史槽位，确保策略网络输入维度立即可用无空洞。
3. 独立分环境重置 (Per-Batch Reset):
   支持传入特定 batch_ids 局部清空与重置计数器，其余并行环境不受干扰。
4. LIFO 后进先出延迟索引:
   通过 `buffer[lag]` 快速获取任意离散延迟帧 (lag=0 最新帧，lag=1 上一帧)。
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


class CircularBuffer:
  """Fixed-length circular buffer for batched tensor history.

  定长批量张量环形缓冲区：
  内部采用循环指针维护时间切片，支持极低显存搬运开销下的历史轨迹缓存与回放。

  Stores history with shape (max_len, batch_size, ...) internally.
  The `buffer` property returns chronologically ordered data (oldest to newest)
  with shape (batch_size, max_len, ...).

  Storage and Retrieval
  ---------------------
  Internal storage (circular):
    ┌─────┬─────┬─────┐
    │  2  │  3  │  1  │  <- pointer at index 1 (newest = 3)
    └─────┴─────┴─────┘
     idx:0  idx:1  idx:2

  buffer property returns (chronological, oldest→newest):
    ┌─────┬─────┬─────┐
    │  1  │  2  │  3  │
    └─────┴─────┴─────┘

  LIFO Retrieval via __getitem__
  -------------------------------
  Given buffer with [1, 2, 3] (oldest to newest):
    buffer[lag=0] -> 3  (most recent)
    buffer[lag=1] -> 2  (one step back)
    buffer[lag=2] -> 1  (oldest)

  Per-Batch Reset
  ---------------
  After reset(batch_ids=[1]):
    Batch 0: [1, 2, 3]  (unchanged)
    Batch 1: [0, 0, 0]  (zeroed, current_length=0)
    Batch 2: [1, 2, 3]  (unchanged)

  Next append backfills reset rows with first value.

  Args:
    max_len: Maximum number of historical frames to retain. 最大保存的历史帧数。
    batch_size: Size of the batch dimension. 并行环境数量（批大小）。
    device: Torch device for storage. 存储设备 ("cuda:0" 或 "cpu")。
  """

  def __init__(self, max_len: int, batch_size: int, device: str) -> None:
    if max_len < 1:
      raise ValueError(f"Buffer size must be >= 1, got {max_len}")

    self._max_len = max_len
    self._batch_size = batch_size
    self._device = device
    self._pointer: int = -1
    self._buffer: torch.Tensor | None = None
    self._all_indices = torch.arange(batch_size, device=device)
    self._num_pushes = torch.zeros(batch_size, dtype=torch.long, device=device)
    self._max_len_tensor = torch.full(
      (batch_size,), max_len, dtype=torch.long, device=device
    )

  @property
  def batch_size(self) -> int:
    """环境批大小。"""
    return self._batch_size

  @property
  def device(self) -> str:
    """张量存储设备。"""
    return self._device

  @property
  def max_length(self) -> int:
    """缓冲区最大保留帧数。"""
    return self._max_len

  @property
  def current_length(self) -> torch.Tensor:
    """Per-batch count of valid frames. Shape: (batch_size,).

    各环境当前有效帧数张量 [batch_size]。
    """
    return torch.minimum(self._num_pushes, self._max_len_tensor)

  @property
  def is_initialized(self) -> bool:
    """Check if the buffer has been initialized with at least one append.

    缓冲区是否已经经过至少一次写入初始化。
    """
    return self._buffer is not None

  @property
  def buffer(self) -> torch.Tensor:
    """History in chronological order (oldest to newest).

    按时间严格正序重构的历史张量（从最旧到最新）。

    Returns:
      Tensor of shape (batch_size, max_len, ...) where index 0 is oldest
      and index -1 is newest.
    """
    if self._buffer is None:
      raise RuntimeError("Buffer not initialized. Call append() first.")

    start = (self._pointer + 1) % self._max_len
    idx = (torch.arange(self._max_len, device=self._device) + start) % self._max_len
    buf = self._buffer.index_select(0, idx)  # (max_len, batch, ...)
    return buf.transpose(0, 1)  # (batch, max_len, ...)

  def reset(self, batch_ids: Sequence[int] | torch.Tensor | None = None) -> None:
    """Zero out values and counters for specified batch rows.

    重置指定环境的历史数据与推送计数器。

    Args:
      batch_ids: Batch indices to reset, or None to reset all. 待重置的环境索引。
    """
    ids: Sequence[int] | torch.Tensor | slice = (
      slice(None) if batch_ids is None else batch_ids
    )
    self._num_pushes[ids] = 0
    if self._buffer is not None:
      self._buffer[:, ids] = 0.0

  def append(self, data: torch.Tensor) -> None:
    """Append a new frame for all batch elements.

    向所有环境推入当前最新时步的数据帧。

    Args:
      data: Tensor of shape (batch_size, ...). 当前帧张量。
    """
    if data.shape[0] != self._batch_size:
      raise ValueError(f"Expected batch size {self._batch_size}, got {data.shape[0]}")

    data = data.to(self._device)

    # 首次写入时动态推断维度并分配张量显存
    if self._buffer is None:
      self._pointer = -1
      self._buffer = torch.empty(
        (self._max_len, *data.shape), dtype=data.dtype, device=self._device
      )

    self._pointer = (self._pointer + 1) % self._max_len
    self._buffer[self._pointer] = data

    # Backfill entire history with first frame for newly initialized batches.
    # 针对新初始化的环境，使用首帧回填填满全部历史槽位
    is_first_push = self._num_pushes == 0
    if torch.any(is_first_push):
      self._buffer[:, is_first_push] = data[is_first_push]

    self._num_pushes += 1

  def __getitem__(self, key: torch.Tensor | int) -> torch.Tensor:
    """Retrieve lagged frames per batch (LIFO).

    后进先出 (LIFO) 延迟索引获取数据：
    key=0 表示最新观测，key=1 表示上一时刻观测，依此类推。

    Args:
      key: Per-batch lags (Tensor) or shared lag (int). Shape (batch_size,) or scalar.
           延迟步数张量或共享整型标量。
    """
    if self._buffer is None:
      raise RuntimeError("Buffer not initialized. Call append() first.")

    if isinstance(key, int):
      key = torch.full((self._batch_size,), key, dtype=torch.long, device=self._device)
    else:
      if key.ndim == 0:
        key = key.expand(self._batch_size)
      key = key.to(device=self._device, dtype=torch.long)

    if key.numel() != self._batch_size:
      raise ValueError(f"Expected {self._batch_size} lags, got {key.numel()}")

    pushes = self._num_pushes.clamp_min(1)
    valid = torch.minimum(key, pushes - 1).clamp_min(0)

    if torch.all(valid == 0):
      return self._buffer[self._pointer]

    idx = torch.remainder(self._pointer - valid, self._max_len)
    return self._buffer[idx, self._all_indices]
