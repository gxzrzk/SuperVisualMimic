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

"""Termination manager for computing done signals.

终止判定管理器模块。
负责在每个仿真时间步评估强化学习环境的终止与截断条件。
严格区分两类结束信号：
1. 真实终止/失败 (Terminated, ``time_out=False``)：如摔倒、机体碰撞、关节越界，此时贝尔曼方程截断未来价值自举（$V(s')=0$）；
2. 时间超时/截断 (Truncated, ``time_out=True``)：如达到环境最大步数限制，不破坏 MDP 马尔可夫性，仍允许自举（$V(s') \ne 0$）。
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


@dataclass
class TerminationTermCfg(ManagerTermBaseCfg):
  """Configuration for a termination term.

  终止判定子项配置数据类。
  继承自 ManagerTermBaseCfg，指定终止计算函数及是否属于超时截断。
  """

  time_out: bool = False
  """Whether the term contributes towards episodic timeouts (truncation) rather than failure.
  该项是否属于回合超时（截断）；若为 False 则视为物理任务失败（终止）。
  """


class TerminationManager(ManagerBase):
  """Manages termination conditions for the environment.

  终止判定管理器核心类。
  聚合所有激活的终止与截断子项，计算环境的总完成标志 (dones)、超时标志 (time_outs)
  和失败标志 (terminated)，并在回合结束时统计并上报各类终止原因的触发计数。

  The termination manager aggregates multiple termination terms to compute
  episode done signals. Terms can be either truncations (time-based) or
  terminations (failure conditions).
  """

  _env: ManagerBasedRlEnv

  def __init__(self, cfg: dict[str, TerminationTermCfg], env: ManagerBasedRlEnv):
    """Initialize termination manager and allocate boolean mask buffers.

    初始化终止管理器并分配布尔掩码缓冲区。

    Args:
      cfg: Mapping of term names to TerminationTermCfg configs. / 终止项配置字典。
      env: Reinforcement learning environment. / 强化学习环境实例。
    """
    self._term_names: list[str] = list()
    self._term_cfgs: list[TerminationTermCfg] = list()
    self._class_term_cfgs: list[TerminationTermCfg] = list()

    self.cfg = deepcopy(cfg)
    super().__init__(env)

    # Boolean buffers tracking terminations per term and aggregates
    # 逐子项终止布尔张量与聚合缓冲区
    self._term_dones = dict()
    for term_name in self._term_names:
      self._term_dones[term_name] = torch.zeros(
        self.num_envs, device=self.device, dtype=torch.bool
      )
    self._truncated_buf = torch.zeros(
      self.num_envs, device=self.device, dtype=torch.bool
    )
    self._terminated_buf = torch.zeros_like(self._truncated_buf)

  def __str__(self) -> str:
    """Pretty-printed table of active termination terms and timeout flags.

    格式化打印所有激活的终止条件及其是否属于超时的表格。
    """
    msg = f"<TerminationManager> contains {len(self._term_names)} active terms.\n"
    table = PrettyTable()
    table.title = "Active Termination Terms"
    table.field_names = ["Index", "Name", "Time Out"]
    table.align["Name"] = "l"
    for index, (name, term_cfg) in enumerate(
      zip(self._term_names, self._term_cfgs, strict=False)
    ):
      table.add_row([index, name, term_cfg.time_out])
    msg += table.get_string()
    msg += "\n"
    return msg

  # Properties.

  @property
  def active_terms(self) -> list[str]:
    """Names of all active termination terms. / 所有激活的终止项名称列表。"""
    return self._term_names

  @property
  def dones(self) -> torch.Tensor:
    """Combined episode termination signal: truncated OR terminated, shape: (num_envs,).

    综合回合结束布尔张量：超时截断与失败终止的逻辑或（truncated | terminated），形状为 (num_envs,)。
    """
    return self._truncated_buf | self._terminated_buf

  @property
  def time_outs(self) -> torch.Tensor:
    """Episodic timeout (truncation) boolean mask, shape: (num_envs,).

    回合超时截断布尔掩码张量，形状为 (num_envs,)。
    """
    return self._truncated_buf

  @property
  def terminated(self) -> torch.Tensor:
    """Task failure termination boolean mask, shape: (num_envs,).

    任务失败终止布尔掩码张量，形状为 (num_envs,)。
    """
    return self._terminated_buf

  # Methods.

  def reset(
    self, env_ids: torch.Tensor | slice | None = None
  ) -> dict[str, torch.Tensor]:
    """Report termination reasons count for resetting environments and clear buffers.

    统计并上报当前批次重置环境中由各子项触发终止的样本数量。

    Args:
      env_ids: Environment indices undergoing reset; None resets all.
               重置的环境索引；None 表示全选。

    Returns:
      Dictionary of termination trigger counts under 'Episode_Termination/<term_name>'.
      终止触发统计字典。
    """
    if env_ids is None:
      env_ids = slice(None)
    extras = {}
    for key in self._term_dones.keys():
      extras["Episode_Termination/" + key] = torch.count_nonzero(
        self._term_dones[key][env_ids]
      ).item()
    for term_cfg in self._class_term_cfgs:
      term_cfg.func.reset(env_ids=env_ids)
    return extras

  def compute(self) -> torch.Tensor:
    """Evaluate all termination conditions for the current step.

    计算当前时间步的所有终止与截断条件：
    1. 清零 ``_truncated_buf`` 与 ``_terminated_buf``；
    2. 遍历各子项计算布尔掩码，根据 ``time_out`` 属性分别归并到截断或终止缓冲；
    3. 记录逐项布尔值至 ``_term_dones`` 用于诊断与重置统计；
    4. 返回聚合的 ``dones`` 张量。

    Returns:
      Aggregated done mask tensor of shape (num_envs,). / 聚合后的回合结束布尔张量。
    """
    self._truncated_buf[:] = False
    self._terminated_buf[:] = False
    for name, term_cfg in zip(self._term_names, self._term_cfgs, strict=False):
      value = term_cfg.func(self._env, **term_cfg.params)
      if term_cfg.time_out:
        self._truncated_buf |= value
      else:
        self._terminated_buf |= value
      self._term_dones[name][:] = value
    return self._truncated_buf | self._terminated_buf

  def get_term(self, name: str) -> torch.Tensor:
    """Retrieve the boolean mask tensor for a specific termination term.

    获取指定终止子项的布尔掩码张量。

    Args:
      name: Name of the termination term. / 终止项名称。

    Returns:
      Tensor of shape (num_envs,). / 目标终止项布尔张量。
    """
    return self._term_dones[name]

  def get_term_cfg(self, term_name: str) -> TerminationTermCfg:
    """Retrieve configuration for a specific termination term.

    获取指定终止项的配置对象。

    Args:
      term_name: Name of the termination term. / 终止项名称。

    Returns:
      Matching TerminationTermCfg object. / 匹配的配置对象。
    """
    if term_name not in self._term_names:
      raise ValueError(f"Term '{term_name}' not found in active terms.")
    return self._term_cfgs[self._term_names.index(term_name)]

  def get_active_iterable_terms(
    self, env_idx: int
  ) -> Sequence[tuple[str, Sequence[float]]]:
    """Retrieve termination states for a single environment index.

    获取指定单个环境在各终止项上的触发状态（0.0 或 1.0）。

    Args:
      env_idx: Specific environment index. / 目标环境标量索引。
    """
    terms = []
    for key in self._term_dones.keys():
      terms.append((key, [self._term_dones[key][env_idx].float().cpu().item()]))
    return terms

  def _prepare_terms(self):
    """Resolve configurations and initialize active termination terms.

    解析配置字典，处理通用配置项并建立类重置钩子列表。
    """
    for term_name, term_cfg in self.cfg.items():
      term_cfg: TerminationTermCfg | None
      if term_cfg is None:
        print(f"term: {term_name} set to None, skipping...")
        continue
      self._resolve_common_term_cfg(term_name, term_cfg)
      self._term_names.append(term_name)
      self._term_cfgs.append(term_cfg)
      if hasattr(term_cfg.func, "reset") and callable(term_cfg.func.reset):
        self._class_term_cfgs.append(term_cfg)
