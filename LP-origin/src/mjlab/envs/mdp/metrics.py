# Copyright (c) 2026, DeepMind Technologies Limited
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Custom metrics terms for evaluation and monitoring.

自定义训练监控指标算子模块。
用于在训练与评估过程中计算并记录环境控制性能的单步指标（如动作平滑度、加速度波动）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def mean_action_acc(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Mean absolute action acceleration.

  平均绝对动作加速度指标。
  通过动作历史的离散二阶差分衡量策略输出的平滑度：
  $$\Delta^2 a_t = a_t - 2 a_{t-1} + a_{t-2}$$
  数值越低表示控制指令变化越平顺，电机抖动与机械磨损越小。

  Lower values indicate smoother actions.

  Args:
    env: Reinforcement learning environment. / 强化学习环境实例。

  Returns:
    Per-environment scalar tensor of shape ``(B,)``.
    每个环境的平均动作加速度绝对值，形状为 (B,)。
  """
  # Discrete second derivative: a_t - 2 * a_{t-1} + a_{t-2}. (B, N)
  # 离散二阶差分：当前动作 - 2 * 上步动作 + 前步动作
  action_acc = (
    env.action_manager.action
    - 2 * env.action_manager.prev_action
    + env.action_manager.prev_prev_action
  )
  return torch.mean(torch.abs(action_acc), dim=-1)  # (B,)
