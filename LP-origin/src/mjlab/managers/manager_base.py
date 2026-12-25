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

"""Base classes for managers and manager terms.

管理器与管理项基类模块。
定义了环境管理器（ManagerBase）与其对应的管理子项（ManagerTermBase、ManagerTermBaseCfg）
的核心架构契约，支持函数式 (Function-based) 与有状态类对象 (Class-based) 两种形式的算子配置，
并提供实体正则检索解析 (SceneEntityCfg.resolve) 机制。
"""

from __future__ import annotations

import abc
import inspect
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass
class ManagerTermBaseCfg:
  """Base configuration for manager terms.

  管理子项基础配置数据类。
  为观测 (observation)、奖励 (reward)、终止 (termination)、课程 (curriculum)
  及事件 (event) 管理器中的各个子项提供统一的调用句柄与入参配置接口。

  The ``func`` field accepts either a function or a class:

  **Function-based terms** are simpler and suitable for stateless computations:
  无状态计算：直接传入普通函数即可：

  .. code-block:: python

      RewardTermCfg(func=mdp.joint_torques_l2, weight=-0.01)

  **Class-based terms** are instantiated with ``(cfg, env)`` and useful when you need
  to:
  有状态计算：传入类对象，管理器将在初始化时以 ``(cfg=term_cfg, env=env)`` 自动实例化，
  适用于：
  - 在初始化时预解析并缓存高开销数据（例如通过正则匹配关节名称并转为 GPU 索引张量）
  - 跨时间步维护内部时序状态（如滤波历史、累计统计量）
  - 避免每次调用重复创建临时对象

  .. code-block:: python

      class posture:
        def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
          # Resolve std dict to tensor once at init / 初始化时解析标准差字典为 GPU 张量
          self.std = resolve_std_to_tensor(cfg.params["std"], env)

        def __call__(self, env, **kwargs) -> torch.Tensor:
          # Use cached self.std / 使用预缓存的张量进行无额外开销的矢量化计算
          return compute_posture_reward(env, self.std)

      RewardTermCfg(func=posture, params={"std": {".*knee.*": 0.3}}, weight=1.0)

  Class-based terms can optionally implement ``reset(env_ids)`` for per-episode state.
  有状态项可选择性实现 ``reset(env_ids)`` 以便在环境 Episode 结束时重置内部时序缓存。
  """

  func: Any
  """The callable that computes this term's value. Can be a function or a class.
  Classes are auto-instantiated with ``(cfg=term_cfg, env=env)``.
  计算该子项数值的可调用对象。支持函数或类；若是类，则自动以 ``(cfg=term_cfg, env=env)`` 实例化。
  """

  params: dict[str, Any] = field(default_factory=lambda: {})
  """Additional keyword arguments passed to func when called.
  调用 func 时额外传递的关键字参数字典。
  """


class ManagerTermBase:
  """Base class for stateful manager terms.

  有状态管理子项基类。
  为需要维护自身时序缓存、具备重置逻辑的算子提供基础属性访问与重置钩子。
  """

  def __init__(self, env: ManagerBasedRlEnv):
    """Initialize manager term.

    初始化管理项基类。

    Args:
      env: The reinforcement learning environment instance. / 强化学习环境实例。
    """
    self._env = env

  # Properties.

  @property
  def num_envs(self) -> int:
    """Number of parallel environments. / 并行环境数量。"""
    return self._env.num_envs

  @property
  def device(self) -> str:
    """Device for tensor computations. / 计算设备字符串 (如 'cuda:0', 'cpu')。"""
    return self._env.device

  @property
  def name(self) -> str:
    """Name of the term class. / 管理项类名称。"""
    return self.__class__.__name__

  # Methods.

  def reset(self, env_ids: torch.Tensor | slice | None) -> Any:
    """Resets the manager term.

    重置指定环境对应的内部状态缓存。

    Args:
      env_ids: Environment indices to reset. / 需要重置的环境索引张量或切片。
    """
    del env_ids  # Unused in base implementation / 基类实现中无需操作
    pass

  def __call__(self, *args, **kwargs) -> Any:
    """Returns the value of the term required by the manager.

    计算并返回该管理项在当前时间步的值。子类必须覆写此方法。
    """
    raise NotImplementedError


class ManagerBase(abc.ABC):
  """Base class for all managers.

  所有环境管理器的抽象基类。
  管理具体的子项集合，负责：
  1. 调用 `_prepare_terms` 解析配置；
  2. 自动检索参数字典中的 `SceneEntityCfg` 并将其与仿真场景实体进行名称绑定与索引解析；
  3. 自动将配置中的 Class-based Term 实例化为对象；
  4. 处理并向训练器返回环境重置时的日志指标。
  """

  def __init__(self, env: ManagerBasedRlEnv):
    """Initialize manager and prepare terms.

    初始化管理器并预处理所有配置的子项。

    Args:
      env: Reinforcement learning environment instance. / 关联的强化学习环境实例。
    """
    self._env = env
    self._prepare_terms()

  # Properties.

  @property
  def num_envs(self) -> int:
    """Number of parallel environments. / 并行环境数量。"""
    return self._env.num_envs

  @property
  def device(self) -> str:
    """Compute device string. / 计算设备标识字符串。"""
    return self._env.device

  @property
  @abc.abstractmethod
  def active_terms(self) -> list[str] | dict[Any, list[str]]:
    """List or mapping of names of active terms in the manager.

    管理器当前激活的所有子项名称列表或分组字典。
    """
    raise NotImplementedError

  # Methods.

  def reset(self, env_ids: torch.Tensor) -> dict[str, Any]:
    """Resets the manager and returns logging info for the current step.

    重置指定环境的管理器状态，并返回重置步骤的日志记录字典。

    Args:
      env_ids: Indices of environments undergoing reset. / 触发重置的环境索引张量。

    Returns:
      Dictionary containing metrics or logging information. / 指标与日志字典。
    """
    del env_ids  # Unused / 默认基类无需操作
    return {}

  def get_active_iterable_terms(
    self, env_idx: int
  ) -> Sequence[tuple[str, Sequence[float]]]:
    """Get active iterable terms for a specific environment (useful for debug / viz).

    获取特定单个环境的激活迭代项（用于调试可视化或单环境指标监控）。

    Args:
      env_idx: Specific environment index. / 目标环境标量索引。
    """
    raise NotImplementedError

  @abc.abstractmethod
  def _prepare_terms(self):
    """Parse configuration and initialize manager terms.

    解析配置项并完成子项的实例化与注册。子类必须实现。
    """
    raise NotImplementedError

  def _resolve_common_term_cfg(self, term_name: str, term_cfg: ManagerTermBaseCfg):
    """Resolve SceneEntityCfg instances and instantiate class-based callables.

    解析管理项中的通用配置：
    1. 遍历 params 字典，若发现 SceneEntityCfg 则调用其 resolve() 方法与场景绑定；
    2. 若 term_cfg.func 是类，则实例化它，传入 (cfg=term_cfg, env=self._env)。

    Args:
      term_name: Name of the term being resolved. / 当前解析的子项名称。
      term_cfg: Configuration object for the term. / 当前子项的配置对象。
    """
    del term_name  # Unused / 未使用
    for value in term_cfg.params.values():
      if isinstance(value, SceneEntityCfg):
        value.resolve(self._env.scene)
    if inspect.isclass(term_cfg.func):
      term_cfg.func = term_cfg.func(cfg=term_cfg, env=self._env)
