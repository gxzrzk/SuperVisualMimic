"""Random number generator seeding utilities for reproducibility.

全局随机数种子初始化与可复现性工具模块 (Random Utilities)
-------------------------------------------------------
统一设定各个子系统的随机数种子，保障强化学习训练与环境重置的可复现性：
- `seed_rng`: 同步设置 Python 原生、NumPy、NVIDIA Warp、PyTorch CPU/CUDA 种子，
  并支持开启 PyTorch 确定性算法。
"""

import os
import random

import numpy as np
import torch
import warp as wp


def seed_rng(seed: int, torch_deterministic: bool = False) -> None:
  """Seed all random number generators for reproducibility.

  统一设定全栈随机数种子以最大化实验可复现性。

  Note: MuJoCo Warp is not fully deterministic yet.
  See: https://github.com/google-deepmind/mujoco_warp/issues/562

  Args:
    seed: 整数随机种子。
    torch_deterministic: 是否强制要求 PyTorch 启用确定性算法 (CUBLAS/CUDNN)。
  """
  os.environ["PYTHONHASHSEED"] = str(seed)

  random.seed(seed)
  np.random.seed(seed)

  wp.rand_init(wp.int32(seed))

  # Ref: https://docs.pytorch.org/docs/stable/notes/randomness.html
  torch.manual_seed(seed)  # Seed RNG for all devices.
  # Use deterministic algorithms when possible.
  if torch_deterministic:
    torch.use_deterministic_algorithms(True, warn_only=True)
