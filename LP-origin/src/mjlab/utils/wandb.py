"""WandB utilities for experiment tracking.

Weights & Biases (W&B) 实验追踪扩展工具模块 (WandB Utilities)
------------------------------------------------------------
提供强化学习实验运行标签与元数据的便捷注入：
- `add_wandb_tags`: 向当前 W&B 运行实例动态添加标签 (Tags)；若尚未初始化 run，
  则自动暂存入 `WANDB_TAGS` 环境变量，解决 rsl-rl 惰性初始化时的时序依赖问题。
"""

from __future__ import annotations

import os
from typing import Sequence


def add_wandb_tags(tags: Sequence[str]) -> None:
  """Add tags to the current wandb run.

  向当前正在运行的 Weights & Biases 实验会话追加标签。

  Note: This function stores tags in wandb.config._wandb_tags if the run is not yet
  initialized, allowing them to be retrieved later. If the run is already initialized,
  tags are added directly.
  """
  if not tags:
    return

  try:
    import wandb

    if wandb.run is not None:
      existing_tags = list(wandb.run.tags) if wandb.run.tags else []
      new_tags = list(set(existing_tags + list(tags)))
      wandb.run.tags = new_tags
    else:
      # Store tags to be added when run is initialized.
      # This is a workaround for lazy wandb initialization in rsl_rl 3.1.0.
      current_tags = os.environ.get("WANDB_TAGS", "")
      all_tags = set(current_tags.split(",") if current_tags else [])
      all_tags.update(tags)
      os.environ["WANDB_TAGS"] = ",".join(sorted(all_tags))
  except ImportError:
    pass
