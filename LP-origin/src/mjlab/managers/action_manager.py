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

"""Action manager for processing actions sent to the environment.

动作管理器模块。
负责将强化学习策略输出的一维平坦动作向量 (flat action tensor) 进行切分、
保存多时间步动作历史（用于平滑度与变化率惩罚计算）、路由分发至各动作子项 (ActionTerm)，
并在每个物理控制微步 (decimation substep) 将处理后的控制目标下发写入执行器。
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import torch
from prettytable import PrettyTable

from mjlab.managers.manager_base import ManagerBase, ManagerTermBase

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class ActionTermCfg(abc.ABC):
  """Configuration for an action term.

  动作子项配置抽象基类。
  定义动作子项所控制的场景实体名称、传输模式限幅边界，并提供构建方法。
  Action terms process raw actions from the policy and apply them to entities
  in the scene (e.g., setting joint positions, velocities, or efforts).
  """

  entity_name: str
  """Name of the entity in the scene that this action term controls.
  该动作项所控制的场景实体名称。
  """

  clip: dict[str, tuple] | None = None
  """Optional clipping bounds per transmission type. Maps transmission name
  (e.g., 'position', 'velocity') to (min, max) tuple.
  针对不同传动类型的可选截断上下界字典（如将 'position' 映射至 (min, max)）。
  """

  @abc.abstractmethod
  def build(self, env: ManagerBasedRlEnv) -> ActionTerm:
    """Build the action term from this config.

    根据该配置构建并实例化 ActionTerm 对象。

    Args:
      env: The reinforcement learning environment. / 强化学习环境实例。

    Returns:
      Instantiated action term. / 实例化后的动作子项。
    """
    raise NotImplementedError


class ActionTerm(ManagerTermBase):
  """Base class for action terms.

  动作子项抽象基类。
  负责接收分配给自身的局部动作切片，执行缩放偏移 (scale/offset) 等预处理，
  并将目标控制量写入目标实体的执行器控制缓冲区中。
  The action term is responsible for processing the raw actions sent to the environment
  and applying them to the entity managed by the term.
  """

  def __init__(self, cfg: ActionTermCfg, env: ManagerBasedRlEnv):
    """Initialize the action term.

    初始化动作子项。

    Args:
      cfg: Action term configuration. / 动作子项配置。
      env: Reinforcement learning environment. / 强化学习环境。
    """
    self.cfg = cfg
    super().__init__(env)
    self._entity = self._env.scene[self.cfg.entity_name]

  @property
  @abc.abstractmethod
  def action_dim(self) -> int:
    """Dimension of the action vector processed by this term.

    该动作子项处理的动作切片维度大小。
    """
    raise NotImplementedError

  @abc.abstractmethod
  def process_actions(self, actions: torch.Tensor) -> None:
    """Process raw policy actions (e.g., scale, clip, offset) once per policy step.

    在策略决策步调用一次：对输入的原始切片进行缩放、偏移和截断处理。

    Args:
      actions: Raw action slice for this term, shape: (num_envs, action_dim).
               该项的原始动作切片，形状为 (num_envs, action_dim)。
    """
    raise NotImplementedError

  @abc.abstractmethod
  def apply_actions(self) -> None:
    """Apply processed actions to the entity actuator targets on every physics substep.

    在每一个物理仿真微步 (physics decimation step) 被调用，将最新目标写入执行器缓冲区。
    """
    raise NotImplementedError

  @property
  @abc.abstractmethod
  def raw_action(self) -> torch.Tensor:
    """Current raw unprocessed action slice before scaling/offsetting.

    当前未缩放/偏移的原始输入动作张量切片。
    """
    raise NotImplementedError


class ActionManager(ManagerBase):
  """Manages action processing for the environment.

  环境动作管理器核心类。
  聚合多个动作子项（分别控制不同关节组、移动底盘或附属机构）。
  维护三级动作时序历史缓冲队列：
  - ``action``: 当前决策步策略输出动作 $a_t$
  - ``prev_action``: 上一决策步动作 $a_{t-1}$
  - ``prev_prev_action``: 上上决策步动作 $a_{t-2}$
  用于在奖励管理器中便捷计算一阶动作速率 $\Delta a_t = a_t - a_{t-1}$
  和二阶动作加速度/加速度波动 $\Delta^2 a_t = a_t - 2a_{t-1} + a_{t-2}$。
  """

  def __init__(self, cfg: dict[str, ActionTermCfg], env: ManagerBasedRlEnv):
    """Initialize the action manager.

    初始化动作管理器并分配历史动作张量缓冲区。

    Args:
      cfg: Dictionary of action term configurations. / 动作子项配置字典。
      env: Reinforcement learning environment. / 强化学习环境。
    """
    self.cfg = cfg
    super().__init__(env=env)

    # Create buffers to store actions / 创建多环境动作历史缓冲区
    self._action = torch.zeros(
      (self.num_envs, self.total_action_dim), device=self.device
    )
    self._prev_action = torch.zeros_like(self._action)
    self._prev_prev_action = torch.zeros_like(self._action)

  def __str__(self) -> str:
    """String summary of registered action terms.

    打印当前注册的激活动作子项及其维度的格式化表格。
    """
    msg = f"<ActionManager> contains {len(self._term_names)} active terms.\n"
    table = PrettyTable()
    table.title = f"Active Action Terms (shape: {self.total_action_dim})"
    table.field_names = ["Index", "Name", "Dimension"]
    table.align["Name"] = "l"
    table.align["Dimension"] = "r"
    for index, (name, term) in enumerate(self._terms.items()):
      table.add_row([index, name, term.action_dim])
    msg += table.get_string()
    msg += "\n"
    return msg

  # Properties.

  @property
  def total_action_dim(self) -> int:
    """Total dimension of the flattened action vector expected from the policy.

    策略网络输出平坦动作向量的总维度大小。
    """
    return sum(self.action_term_dim)

  @property
  def action_term_dim(self) -> list[int]:
    """List of action dimensions for each registered action term.

    各注册动作子项的动作维度列表。
    """
    return [term.action_dim for term in self._terms.values()]

  @property
  def action(self) -> torch.Tensor:
    """Raw policy output from the current step, before per-term scale/offset.

    当前决策步的原始策略动作输出（未经缩放/偏移处理），形状为 ``(num_envs, total_action_dim)``。
    """
    return self._action

  @property
  def prev_action(self) -> torch.Tensor:
    """Raw policy output from the previous step, before per-term scale/offset.

    上一决策步的原始策略动作输出，形状为 ``(num_envs, total_action_dim)``。
    """
    return self._prev_action

  @property
  def prev_prev_action(self) -> torch.Tensor:
    """Raw policy output from two steps ago, before per-term scale/offset.

    上上决策步（前两步）的原始策略动作输出，形状为 ``(num_envs, total_action_dim)``。
    """
    return self._prev_prev_action

  @property
  def active_terms(self) -> list[str]:
    """Names of all registered active action terms.

    所有处于激活状态的动作子项名称列表。
    """
    return self._term_names

  # Methods.

  def get_term(self, name: str) -> ActionTerm:
    """Retrieve an action term instance by its registered name.

    根据注册名称获取对应的动作子项实例。

    Args:
      name: Name of the action term. / 动作子项名称。

    Returns:
      Matching ActionTerm instance. / 匹配的动作子项。
    """
    return self._terms[name]

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> dict[str, float]:
    """Reset action history buffers and child action terms for specified environments.

    重置指定环境的动作历史缓冲区与各动作子项状态。

    Args:
      env_ids: Environment indices to reset; None resets all environments.
               需要重置的环境索引；None 表示全选。

    Returns:
      Empty logging dictionary. / 空日志字典。
    """
    if env_ids is None:
      env_ids = slice(None)
    # Reset action history / 清零动作历史缓存
    self._prev_action[env_ids] = 0.0
    self._prev_prev_action[env_ids] = 0.0
    self._action[env_ids] = 0.0
    # Reset action terms / 重置各个子动作项
    for term in self._terms.values():
      term.reset(env_ids=env_ids)
    return {}

  def process_action(self, action: torch.Tensor) -> None:
    """Store the raw policy output and route slices to each action term.

    保存原始策略动作并将其切片路由分发至各动作子项。
    在每个高层策略决策步调用一次：
    1. 校验输入动作张量总维度；
    2. 滚动更新时序历史队列：$a_{t-2} \leftarrow a_{t-1}, a_{t-1} \leftarrow a_t, a_t \leftarrow \text{action}$；
    3. 按维度切分张量并调用各子项的 `process_actions(term_actions)`。

    Called once per policy step. The raw action tensor is saved into the
    history buffers (``action``, ``prev_action``, ``prev_prev_action``) *before*
    any per-term scale/offset is applied. Each term then receives its slice and
    independently applies its own affine transformation via
    :meth:`ActionTerm.process_actions`.

    Args:
      action: Flat policy action tensor of shape (num_envs, total_action_dim).
              策略网络输出的一维平坦动作张量，形状为 (num_envs, total_action_dim)。

    Raises:
      ValueError: If action dimension does not match total_action_dim.
                  若输入动作维度与注册子项总维度不一致。
    """
    if self.total_action_dim != action.shape[1]:
      raise ValueError(
        f"Invalid action shape, expected: {self.total_action_dim},"
        f" received: {action.shape[1]}."
      )
    # Shift history: prev_prev ← prev ← current ← new
    # 时序历史滚动赋值：前前步 ← 前步 ← 当前步 ← 新动作
    self._prev_prev_action[:] = self._prev_action
    self._prev_action[:] = self._action
    self._action[:] = action.to(self.device)
    # Split the flat action vector and route each slice to its term
    # 切分平坦动作向量并分发给对应子项
    idx = 0
    for term in self._terms.values():
      term_actions = action[:, idx : idx + term.action_dim]
      term.process_actions(term_actions)
      idx += term.action_dim

  def apply_action(self) -> None:
    """Write processed actions to entity actuator targets.

    将处理后的控制目标下发写入执行器。
    在每个底层物理控制步（按 decimation 频率）被调用，使得各子项持续向仿真下发目标值。

    Called on every decimation substep (physics step), not just once per policy
    step. Each term writes its most recently processed targets to the simulation.
    """
    for term in self._terms.values():
      term.apply_actions()

  def get_active_iterable_terms(
    self, env_idx: int
  ) -> Sequence[tuple[str, Sequence[float]]]:
    """Get processed action terms for a specific environment index.

    获取指定环境索引对应的动作子项及其数值列表（用于调试或可视化监视）。

    Args:
      env_idx: Specific environment index. / 目标环境标量索引。

    Returns:
      List of (term_name, action_list) pairs. / 子项名称与浮点数值列表的元组集合。
    """
    terms = []
    idx = 0
    for name, term in self._terms.items():
      term_actions = self._action[env_idx, idx : idx + term.action_dim].cpu()
      terms.append((name, term_actions.tolist()))
      idx += term.action_dim
    return terms

  def _prepare_terms(self):
    """Build and register configured action terms.

    解析配置字典，实例化各 ActionTerm 并记录激活列表。
    """
    self._term_names: list[str] = list()
    self._terms: dict[str, ActionTerm] = dict()

    for term_name, term_cfg in self.cfg.items():
      term_cfg: ActionTermCfg | None
      if term_cfg is None:
        print(f"term: {term_name} set to None, skipping...")
        continue
      term = term_cfg.build(self._env)
      self._term_names.append(term_name)
      self._terms[term_name] = term
