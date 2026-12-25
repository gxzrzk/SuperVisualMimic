"""Utilities for GPU selection and management.

GPU 物理显卡选择与环境管理工具模块 (GPU Utilities)
--------------------------------------------------
提供依据环境变量 `CUDA_VISIBLE_DEVICES` 与用户命令行入参解析指定物理 GPU 序号与数量：
- `select_gpus`: 处理列表索引、"all" 模式与 None (CPU 模式) 的动态显卡映射解析
"""

import os
from typing import Literal


def select_gpus(
  gpu_ids: list[int] | Literal["all"] | None,
) -> tuple[list[int] | None, int]:
  """Select GPUs based on CUDA_VISIBLE_DEVICES and user specification.

  根据当前 CUDA_VISIBLE_DEVICES 环境变量和用户传入参数解析目标物理显卡列表。

  This function treats the `gpu_ids` parameter as indices into the existing
  CUDA_VISIBLE_DEVICES environment variable. If CUDA_VISIBLE_DEVICES is not set,
  it defaults to all available GPUs.

  Args:
    gpu_ids: Either a list of GPU indices (into CUDA_VISIBLE_DEVICES), "all", or None
    for CPU. GPU 索引列表、"all"（使用全部可见 GPU）或 None（纯 CPU 模式）。

  Returns:
    A tuple of (selected_gpu_ids, num_gpus) where:
    - selected_gpu_ids: List of physical GPU IDs to use, or None for CPU mode
    - num_gpus: Number of GPUs selected (0 for CPU mode)
    (选中的 GPU 列表, GPU 数量) 二元组。

  Examples:
    >>> os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    >>> select_gpus([0, 1])
    ([0, 1], 2)

    >>> os.environ["CUDA_VISIBLE_DEVICES"] = "1,3"
    >>> select_gpus([0])  # Selects physical GPU 1
    ([1], 1)

    >>> select_gpus("all")  # Selects all GPUs in CUDA_VISIBLE_DEVICES
    ([1, 3], 2)

    >>> select_gpus(None)  # CPU mode
    (None, 0)

    >>> os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Empty CUDA_VISIBLE_DEVICES
    >>> select_gpus([0])
    (None, 0)
  """
  # CPU mode requested explicitly. (显式指定 CPU 模式)
  if gpu_ids is None:
    return None, 0

  # Get existing CUDA_VISIBLE_DEVICES or default to all GPUs.
  # 获取已有的 CUDA_VISIBLE_DEVICES 环境变量，若未设置则默认枚举所有 GPU
  existing_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", None)

  if existing_visible_devices is not None:
    # Parse existing CUDA_VISIBLE_DEVICES.
    available_gpus = [
      int(x.strip()) for x in existing_visible_devices.split(",") if x.strip()
    ]
    # Empty CUDA_VISIBLE_DEVICES means CPU mode.
    if not available_gpus:
      return None, 0
  else:
    # If not set, default to all available GPUs.
    import torch.cuda

    available_gpus = list(range(torch.cuda.device_count()))

  # Map gpu_ids indices to actual GPU IDs.
  # 映射 gpu_ids 逻辑索引到物理 GPU ID
  if gpu_ids == "all":
    selected_gpus = available_gpus
  else:
    # gpu_ids are indices into available_gpus.
    selected_gpus = [available_gpus[i] for i in gpu_ids]

  num_gpus = len(selected_gpus)

  return selected_gpus, num_gpus
