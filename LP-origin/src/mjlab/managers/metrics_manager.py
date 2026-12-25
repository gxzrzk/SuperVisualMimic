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

"""Metrics manager for logging custom per-step metrics during training.

指标管理器模块。
负责在训练期间累计逐单步自定义物理或算法指标（例如跟踪误差、动作平滑度、功耗），
并在环境 Episode 结束重置时计算真均值（总和除以步数 $\frac{1}{N}\sum m_t$）上报给日志系统。
与奖励项不同，指标不施加权重系数，也不乘以仿真步长 dt，严格保留原始物理尺度。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import torch
from prettytable import PrettyTable

from mjlab.managers.manager_base import ManagerBase, ManagerTermBaseCfg

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


@dataclass(kw_only=True)
class MetricsTermCfg(ManagerTermBaseCfg):
  """Configuration for a metrics term.

  指标子项配置类。
  继承自 ManagerTermBaseCfg，用于指定用于计算指标的可调用对象及入参字典。
  """

  pass


class MetricsManager(ManagerBase):
  """Accumulates per-step metric values, reports episode averages.

  指标管理器核心类。
  逐时间步累加指标数值，并在回合结束时输出回合平均值。

  Unlike rewards, metrics have no weight, no dt scaling, and no
  normalization by episode length. Episode values are true per-step
  averages (sum / step_count), so a metric in [0,1] stays in [0,1]
  in the logger.
  与奖励不同，指标项不设权重系数、不乘以时间步长 dt，
  在回合重置时通过 $\bar{m} = \frac{\sum_{t=1}^N m_t}{\max(N, 1)}$ 计算真实单步均值，
  使得原本处于 $[0, 1]$ 范围的指标在日志记录器中依然严格保持在 $[0, 1]$ 尺度内。
  """

  _env: ManagerBasedRlEnv

  def __init__(self, cfg: dict[str, MetricsTermCfg], env: ManagerBasedRlEnv):
    """Initialize metrics manager.

    初始化指标管理器并分配累加和与单步暂存张量。

    Args:
      cfg: Mapping of term names to MetricsTermCfg configurations. / 指标项配置字典。
      env: Reinforcement learning environment. / 强化学习环境实例。
    """
    self._term_names: list[str] = list()
    self._term_cfgs: list[MetricsTermCfg] = list()
    self._class_term_cfgs: list[MetricsTermCfg] = list()

    self.cfg = deepcopy(cfg)
    super().__init__(env=env)

    # Episode cumulative sums per term / 每个指标项的回合累加和张量
    self._episode_sums: dict[str, torch.Tensor] = {}
    for term_name in self._term_names:
      self._episode_sums[term_name] = torch.zeros(
        self.num_envs, dtype=torch.float, device=self.device
      )
    self._step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self._step_values = torch.zeros(
      (self.num_envs, len(self._term_names)), dtype=torch.float, device=self.device
    )

  def __str__(self) -> str:
    """Pretty-printed string representation of metrics terms.

    打印当前注册的所有激活指标项表格。
    """
    msg = f"<MetricsManager> contains {len(self._term_names)} active terms.\n"
    table = PrettyTable()
    table.title = "Active Metrics Terms"
    table.field_names = ["Index", "Name"]
    table.align["Name"] = "l"
    for index, name in enumerate(self._term_names):
      table.add_row([index, name])
    msg += table.get_string()
    msg += "\n"
    return msg

  # Properties.

  @property
  def active_terms(self) -> list[str]:
    """List of active metrics term names. / 激活的指标项名称列表。"""
    return self._term_names

  # Methods.

  def reset(
    self, env_ids: torch.Tensor | slice | None = None
  ) -> dict[str, torch.Tensor]:
    """Compute episode average metrics for resetting environments and clear buffers.

    为触发重置的环境计算本回合指标均值，并清空累加和与步数统计。

    Args:
      env_ids: Environment indices undergoing reset. / 触发重置的环境索引。

    Returns:
      Dictionary of logged metrics under 'Episode_Metrics/<term_name>'.
      指标均值字典。
    """
    if env_ids is None:
      env_ids = slice(None)
    extras = {}
    counts = self._step_count[env_ids].float()
    # Avoid division by zero for envs that haven't stepped / 步数下限截断为 1.0 防止除零
    safe_counts = torch.clamp(counts, min=1.0)
    for key in self._episode_sums:
      episode_avg = torch.mean(self._episode_sums[key][env_ids] / safe_counts)
      extras["Episode_Metrics/" + key] = episode_avg
      self._episode_sums[key][env_ids] = 0.0
    self._step_count[env_ids] = 0
    for term_cfg in self._class_term_cfgs:
      term_cfg.func.reset(env_ids=env_ids)
    return extras

  def compute(self) -> None:
    """Evaluate all metrics terms for the current step and accumulate episode sums.

    计算当前时间步的所有指标项并累加至回合总和。
    """
    self._step_count += 1
    for term_idx, (name, term_cfg) in enumerate(
      zip(self._term_names, self._term_cfgs, strict=False)
    ):
      value = term_cfg.func(self._env, **term_cfg.params)
      self._episode_sums[name] += value
      self._step_values[:, term_idx] = value

  def get_active_iterable_terms(
    self, env_idx: int
  ) -> Sequence[tuple[str, Sequence[float]]]:
    """Retrieve current-step metric values for a single environment index.

    获取指定环境当前的各指标单步测量值。

    Args:
      env_idx: Environment index. / 目标环境标量索引。
    """
    terms = []
    for idx, name in enumerate(self._term_names):
      terms.append((name, [self._step_values[env_idx, idx].cpu().item()]))
    return terms

  def _prepare_terms(self):
    """Resolve and register metrics terms from configuration.

    解析配置字典，处理通用配置项并建立类重置钩子列表。
    """
    for term_name, term_cfg in self.cfg.items():
      term_cfg: MetricsTermCfg | None
      if term_cfg is None:
        print(f"term: {term_name} set to None, skipping...")
        continue
      self._resolve_common_term_cfg(term_name, term_cfg)
      self._term_names.append(term_name)
      self._term_cfgs.append(term_cfg)
      if hasattr(term_cfg.func, "reset") and callable(term_cfg.func.reset):
        self._class_term_cfgs.append(term_cfg)


class NullMetricsManager:
  """Placeholder for absent metrics manager that safely no-ops all operations.

  空对象指标管理器。
  在未配置自定义指标监控的任务中充当安全空操作占位符。
  """

  def __init__(self):
    self.active_terms: list[str] = []
    self.cfg = None

  def __str__(self) -> str:
    return "<NullMetricsManager> (inactive)"

  def __repr__(self) -> str:
    return "NullMetricsManager()"

  def get_active_iterable_terms(
    self, env_idx: int
  ) -> Sequence[tuple[str, Sequence[float]]]:
    return []

  def reset(self, env_ids: torch.Tensor | None = None) -> dict[str, float]:
    return {}

  def compute(self) -> None:
    pass
