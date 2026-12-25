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

"""Curriculum manager for updating environment quantities subject to a training curriculum.

课程学习管理器模块。
负责在强化学习训练过程中根据智能体的当前表现动态调整环境难度与物理参数
（如地形崎岖度、线/角速度目标分布范围、障碍物生成密度、外力扰动幅度等），
实现渐进式策略训练与课程学习进阶。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import torch
from prettytable import PrettyTable

from mjlab.managers.manager_base import ManagerBase, ManagerTermBaseCfg

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


@dataclass(kw_only=True)
class CurriculumTermCfg(ManagerTermBaseCfg):
  """Configuration for a curriculum term.

  课程学习子项配置类。
  继承自 ManagerTermBaseCfg，用于指定控制课程难度的函数或类及其入参。

  Curriculum terms modify environment parameters during training to implement
  curriculum learning strategies (e.g., gradually increasing task difficulty).
  """

  pass


class CurriculumManager(ManagerBase):
  """Manages curriculum learning for the environment.

  课程学习管理器核心类。
  聚合所有激活的课程调整子项，在每个回合或指定训练步调用子项更新环境参数，
  并将当前的课程难度指标（如地形等级、最大速度限制等）记录并上报给训练器日志。

  The curriculum manager updates environment parameters during training based
  on agent performance. Each term can modify different aspects of the task
  difficulty (e.g., terrain complexity, command ranges).
  """

  _env: ManagerBasedRlEnv

  def __init__(self, cfg: dict[str, CurriculumTermCfg], env: ManagerBasedRlEnv):
    """Initialize curriculum manager.

    初始化课程管理器并缓存配置副本。

    Args:
      cfg: Mapping of term names to CurriculumTermCfg objects. / 课程项配置字典。
      env: Reinforcement learning environment. / 强化学习环境。
    """
    self._term_names: list[str] = list()
    self._term_cfgs: list[CurriculumTermCfg] = list()
    self._class_term_cfgs: list[CurriculumTermCfg] = list()

    self.cfg = deepcopy(cfg)
    super().__init__(env)

    # State tracking dictionary for logging / 用于日志记录的状态追踪字典
    self._curriculum_state = dict()
    for term_name in self._term_names:
      self._curriculum_state[term_name] = None

  def __str__(self) -> str:
    """Pretty-printed string representation of curriculum terms.

    打印当前注册的所有激活课程项列表表格。
    """
    msg = f"<CurriculumManager> contains {len(self._term_names)} active terms.\n"
    table = PrettyTable()
    table.title = "Active Curriculum Terms"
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
    """Names of all active curriculum terms. / 所有激活的课程项名称列表。"""
    return self._term_names

  # Methods.

  def get_term_cfg(self, term_name: str) -> CurriculumTermCfg:
    """Retrieve the configuration object for a specific curriculum term.

    根据名称获取特定课程子项的配置对象。

    Args:
      term_name: Name of the curriculum term. / 课程项名称。

    Returns:
      Matching CurriculumTermCfg. / 匹配的课程项配置。
    """
    if term_name not in self._term_names:
      raise ValueError(f"Term '{term_name}' not found in active terms.")
    return self._term_cfgs[self._term_names.index(term_name)]

  def get_active_iterable_terms(
    self, env_idx: int
  ) -> Sequence[tuple[str, Sequence[float]]]:
    """Get active curriculum terms for a single environment index.

    获取指定单个环境的课程状态值序列。

    Args:
      env_idx: Target environment index. / 目标环境标量索引。
    """
    terms = []
    for term_name, term_state in self._curriculum_state.items():
      if term_state is not None:
        data = []
        if isinstance(term_state, dict):
          for _key, value in term_state.items():
            if isinstance(value, torch.Tensor):
              value = value.item()
            terms[term_name].append(value)
        else:
          if isinstance(term_state, torch.Tensor):
            term_state = term_state.item()
          data.append(term_state)
        terms.append((term_name, data))
    return terms

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> dict[str, float]:
    """Reset curriculum terms and return current curriculum levels for logging.

    重置课程项内部状态，并导出当前课程状态供日志记录器（如 Wandb/TensorBoard）上报。

    Args:
      env_ids: Environment indices undergoing reset. / 触发重置的环境索引。

    Returns:
      Dictionary of metrics formatted as 'Curriculum/<term_name>'. / 课程指标字典。
    """
    extras = {}
    for term_name, term_state in self._curriculum_state.items():
      if term_state is not None:
        if isinstance(term_state, dict):
          for key, value in term_state.items():
            if isinstance(value, torch.Tensor):
              value = value.item()
            extras[f"Curriculum/{term_name}/{key}"] = value
        else:
          if isinstance(term_state, torch.Tensor):
            term_state = term_state.item()
          extras[f"Curriculum/{term_name}"] = term_state
    for term_cfg in self._class_term_cfgs:
      term_cfg.func.reset(env_ids=env_ids)
    return extras

  def compute(self, env_ids: torch.Tensor | slice | None = None):
    """Compute and update curriculum states for specified environments.

    调用各课程子项计算函数，更新环境内部参数及课程追踪状态。

    Args:
      env_ids: Environments to evaluate; None evaluates all.
               需要参与课程评估的环境索引；None 表示全量环境。
    """
    if env_ids is None:
      env_ids = slice(None)
    for name, term_cfg in zip(self._term_names, self._term_cfgs, strict=False):
      state = term_cfg.func(self._env, env_ids, **term_cfg.params)
      self._curriculum_state[name] = state

  def _prepare_terms(self):
    """Resolve and register curriculum terms from configuration.

    解析配置字典，处理通用配置项并建立类重置钩子列表。
    """
    for term_name, term_cfg in self.cfg.items():
      term_cfg: CurriculumTermCfg | None
      if term_cfg is None:
        print(f"term: {term_name} set to None, skipping...")
        continue
      self._resolve_common_term_cfg(term_name, term_cfg)
      self._term_names.append(term_name)
      self._term_cfgs.append(term_cfg)
      if hasattr(term_cfg.func, "reset") and callable(term_cfg.func.reset):
        self._class_term_cfgs.append(term_cfg)


class NullCurriculumManager:
  """Placeholder for absent curriculum manager that safely no-ops all operations.

  空对象课程学习管理器。
  在未启用课程学习机制的任务中充当安全空操作占位符。
  """

  def __init__(self):
    self.active_terms: list[str] = []
    self._curriculum_state: dict[str, Any] = {}
    self.cfg = None

  def __str__(self) -> str:
    return "<NullCurriculumManager> (inactive)"

  def __repr__(self) -> str:
    return "NullCurriculumManager()"

  def get_active_iterable_terms(
    self, env_idx: int
  ) -> Sequence[tuple[str, Sequence[float]]]:
    return []

  def reset(self, env_ids: torch.Tensor | None = None) -> dict[str, float]:
    return {}

  def compute(self, env_ids: torch.Tensor | None = None) -> None:
    pass
