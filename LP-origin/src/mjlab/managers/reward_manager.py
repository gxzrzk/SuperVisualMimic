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

"""Reward manager for computing reward signals.

奖励管理器模块。
负责聚合、加权和计算多任务强化学习环境中的奖励与惩罚信号。
提供基于物理步长的时间尺度归一化 ($r_t = \sum_i w_i \cdot f_i(s, a) \cdot \Delta t$)，
防止控制频率改变造成累计回报失衡，并内置 NaN/Inf 脏数据自动熔断清零机制。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from prettytable import PrettyTable

from mjlab.managers.manager_base import ManagerBase, ManagerTermBaseCfg

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


@dataclass(kw_only=True)
class RewardTermCfg(ManagerTermBaseCfg):
  """Configuration for a reward term.

  奖励子项配置数据类。
  定义单个奖励/惩罚算子的计算函数句柄及其加权权重。
  """

  func: Any
  """The callable that computes this reward term's value. / 计算该奖励子项数值的可调用对象（函数或类）。"""

  weight: float
  """Weight multiplier for this reward term. / 该奖励项的权重系数（正数表示奖励，负数表示惩罚）。"""


class RewardManager(ManagerBase):
  """Manages reward computation by aggregating weighted reward terms.

  奖励管理器核心类。
  聚合所有激活的加权奖励子项，并在每个决策时间步计算总标量奖励：
  $$R_t = \sum_{i} w_i \cdot \text{clip}(\text{term}_i(s_t, a_t)) \cdot \Delta t$$

  Reward Scaling Behavior:
    By default, rewards are scaled by the environment step duration (dt). This
    normalizes cumulative episodic rewards across different simulation frequencies.
    The scaling can be disabled via the ``scale_by_dt`` parameter.

    默认情况下，奖励项会乘以环境时间步长 $\Delta t$。
    这确保了在更改控制频率（例如从 50Hz 调整为 100Hz）时，回合总累计回报保持物理尺度的一致性。

    When ``scale_by_dt=True`` (default):
      - ``reward_buf`` (returned by ``compute()``) = raw_value * weight * dt
      - ``_episode_sums`` (cumulative rewards) are scaled by dt
      - ``Episode_Reward/*`` logged metrics are scaled by dt
      - compute() 返回的奖励缓冲区与累加和均乘以 dt。

    When ``scale_by_dt=False``:
      - ``reward_buf`` = raw_value * weight (no dt scaling)
      - 不进行 dt 缩放，直接输出瞬时离散奖励。

    Regardless of the scaling setting:
      - ``_step_reward`` (via ``get_active_iterable_terms()``) always contains
        the unscaled reward rate (raw_value * weight)
      - 无论如何设置，调试监视器中的 ``_step_reward`` 始终保留未乘 dt 的原始奖励速率（raw_value * weight）。
  """

  _env: ManagerBasedRlEnv

  def __init__(
    self,
    cfg: dict[str, RewardTermCfg],
    env: ManagerBasedRlEnv,
    *,
    scale_by_dt: bool = True,
  ):
    """Initialize reward manager.

    初始化奖励管理器。

    Args:
      cfg: Mapping of term names to RewardTermCfg configs. / 奖励子项配置字典。
      env: Reinforcement learning environment. / 强化学习环境。
      scale_by_dt: Whether to scale rewards by dt. / 是否按环境时间步长 dt 缩放奖励。
    """
    self._term_names: list[str] = list()
    self._term_cfgs: list[RewardTermCfg] = list()
    self._class_term_cfgs: list[RewardTermCfg] = list()
    self._scale_by_dt = scale_by_dt

    self.cfg = deepcopy(cfg)
    super().__init__(env=env)
    self._episode_sums = dict()
    for term_name in self._term_names:
      self._episode_sums[term_name] = torch.zeros(
        self.num_envs, dtype=torch.float, device=self.device
      )
    self._reward_buf = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
    self._step_reward = torch.zeros(
      (self.num_envs, len(self._term_names)), dtype=torch.float, device=self.device
    )

  def __str__(self) -> str:
    """Pretty-printed table of active reward terms and weights.

    格式化打印当前激活的奖励子项及其权重系数表格。
    """
    msg = f"<RewardManager> contains {len(self._term_names)} active terms.\n"
    table = PrettyTable()
    table.title = "Active Reward Terms"
    table.field_names = ["Index", "Name", "Weight"]
    table.align["Name"] = "l"
    table.align["Weight"] = "r"
    for index, (name, term_cfg) in enumerate(
      zip(self._term_names, self._term_cfgs, strict=False)
    ):
      table.add_row([index, name, term_cfg.weight])
    msg += table.get_string()
    msg += "\n"
    return msg

  # Properties.

  @property
  def active_terms(self) -> list[str]:
    """Names of active reward terms. / 激活的奖励项名称列表。"""
    return self._term_names

  # Methods.

  def reset(
    self, env_ids: torch.Tensor | slice | None = None
  ) -> dict[str, torch.Tensor]:
    """Compute normalized episode rewards for resetting environments and clear buffers.

    为触发重置的环境计算按回合最大时长归一化的平均奖励回报，并清零累加和。

    Args:
      env_ids: Environment indices undergoing reset; None resets all.
               重置的环境索引；None 表示全选。

    Returns:
      Dictionary of logged rewards under 'Episode_Reward/<term_name>'.
      记录的回合奖励字典。
    """
    if env_ids is None:
      env_ids = slice(None)
    extras = {}
    for key in self._episode_sums.keys():
      episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
      extras["Episode_Reward/" + key] = (
        episodic_sum_avg / self._env.max_episode_length_s
      )
      self._episode_sums[key][env_ids] = 0.0
    for term_cfg in self._class_term_cfgs:
      term_cfg.func.reset(env_ids=env_ids)
    return extras

  def compute(self, dt: float) -> torch.Tensor:
    """Compute total step reward summed across all terms.

    计算当前时间步所有激活项的加权奖励总和：
    1. 清零缓冲区 `_reward_buf`；
    2. 计算加权项值并执行 dt 缩放；
    3. 数值安全熔断：自动过滤 NaN/Inf 替换为 0.0，防止因仿真穿模发散引发策略梯度崩溃；
    4. 累加到回合总和 `_episode_sums` 并更新单步监控矩阵 `_step_reward`。

    Args:
      dt: Environment step duration in seconds. / 时间步长（秒）。

    Returns:
      Total step reward tensor of shape (num_envs,). / 单步总奖励张量，形状为 (num_envs,)。
    """
    self._reward_buf[:] = 0.0
    scale = dt if self._scale_by_dt else 1.0
    for term_idx, (name, term_cfg) in enumerate(
      zip(self._term_names, self._term_cfgs, strict=False)
    ):
      if term_cfg.weight == 0.0:
        self._step_reward[:, term_idx] = 0.0
        continue
      value = term_cfg.func(self._env, **term_cfg.params) * term_cfg.weight * scale
      # NaN/Inf can occur from corrupted physics state; zero them to avoid policy crash.
      # 当物理发散异常产生 NaN/Inf 时静默置零，确保算法进程不崩溃
      value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
      self._reward_buf += value
      self._episode_sums[name] += value
      self._step_reward[:, term_idx] = value / scale
    return self._reward_buf

  def get_active_iterable_terms(self, env_idx: int):
    """Get unscaled reward rates for a single environment index.

    获取指定单个环境的各子项未乘 dt 的瞬时奖励速率列表。

    Args:
      env_idx: Specific environment index. / 目标环境标量索引。
    """
    terms = []
    for idx, name in enumerate(self._term_names):
      terms.append((name, [self._step_reward[env_idx, idx].cpu().item()]))
    return terms

  def get_term_cfg(self, term_name: str) -> RewardTermCfg:
    """Get the configuration object for a specific reward term.

    获取指定奖励项的配置对象。

    Args:
      term_name: Name of the reward term. / 奖励项名称。

    Returns:
      Matching RewardTermCfg object. / 匹配的奖励项配置。
    """
    if term_name not in self._term_names:
      raise ValueError(f"Term '{term_name}' not found in active terms.")
    return self._term_cfgs[self._term_names.index(term_name)]

  def _prepare_terms(self):
    """Resolve configurations and initialize active reward terms.

    解析配置字典，处理通用配置项并建立类重置钩子列表。
    """
    for term_name, term_cfg in self.cfg.items():
      term_cfg: RewardTermCfg | None
      if term_cfg is None:
        print(f"term: {term_name} set to None, skipping...")
        continue
      self._resolve_common_term_cfg(term_name, term_cfg)
      self._term_names.append(term_name)
      self._term_cfgs.append(term_cfg)
      if hasattr(term_cfg.func, "reset") and callable(term_cfg.func.reset):
        self._class_term_cfgs.append(term_cfg)
