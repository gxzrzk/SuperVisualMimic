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

"""Event manager for orchestrating operations based on different simulation events.

事件管理器模块。
负责在特定的仿真生命周期事件节点触发针对性操作（如领域随机化 Domain Randomization、
初始位姿采样、周期性推力扰动、外力脉冲等）。
提供了针对 MuJoCo 动力学模型常量重新推导计算的等级划分 (RecomputeLevel)，
以及用于声明 per-world 扩展内存字段的修饰器 (@requires_model_fields)。
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from prettytable import PrettyTable

from mjlab.managers.manager_base import ManagerBase, ManagerTermBaseCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

F = Callable[..., None]

# Supported trigger timing modes for event terms / 支持的事件触发时序模式
EventMode = Literal["startup", "reset", "interval", "step"]


class RecomputeLevel(enum.IntEnum):
  """Recomputation level for derived model constants after domain randomization.

  领域随机化 (DR) 修改物理参数后衍生模型常量的重推导等级。
  数值越大代表重新推导计算越全面且计算开销更高，高等级包含低等级的所有重推导内容。

  Higher values are more expensive and recompute a superset of the lower levels.

  .. note::

    All levels above ``none`` are expensive (forward kinematics, mass matrix
    factorization, etc.). Prefer ``startup`` or ``reset`` event modes for
    DR terms that require recomputation.
    注意：高于 ``none`` 的所有级别由于涉及正向运动学与质量矩阵分解等高开销操作，
    应尽量仅在 ``startup`` 或低频 ``reset`` 模式下使用，避免在 ``step`` 中频繁触发。
  """

  none = 0
  """No recomputation needed (e.g. geom_friction, dof_damping).
  无需重新推导衍生量（如仅修改地面/几何体摩擦力 geom_friction、关节阻尼 dof_damping 等）。
  """

  set_const_fixed = 1
  """Recompute ``body_subtreemass``. Use after modifying ``body_gravcomp``.
  重新计算子树总质量 ``body_subtreemass``。通常在修改重力补偿 ``body_gravcomp`` 后使用。
  """

  set_const_0 = 2
  """Recompute ``dof_invweight0``, ``body_invweight0``, ``tendon_length0``,
  ``tendon_invweight0``. Use after modifying ``dof_armature``, ``body_inertia``,
  ``body_pos``, ``body_quat``, or ``qpos0``.
  重新推导零位惯量与权重常量（``dof_invweight0``、``body_invweight0``、``tendon_length0`` 等）。
  在修改电机转子电枢惯量 ``dof_armature``、刚体转动惯量 ``body_inertia``、刚体位姿或零位关节角 ``qpos0`` 后使用。
  """

  set_const = 3
  """Full recomputation (superset of all lower levels). Use after modifying
  ``body_mass`` or ``body_ipos``.
  全量重新推导（涵盖上述所有级别）。在修改刚体质量 ``body_mass`` 或质心偏置 ``body_ipos`` 后必须调用。
  """


# Mapping from recomputation level to derived field names
# 重计算等级到所需衍生模型字段名称的映射表
_DERIVED_FIELDS: dict[RecomputeLevel, tuple[str, ...]] = {
  RecomputeLevel.none: (),
  RecomputeLevel.set_const_fixed: ("body_subtreemass",),
  RecomputeLevel.set_const_0: (
    "dof_invweight0",
    "body_invweight0",
    "tendon_length0",
    "tendon_invweight0",
  ),
}
_DERIVED_FIELDS[RecomputeLevel.set_const] = (
  _DERIVED_FIELDS[RecomputeLevel.set_const_fixed]
  + _DERIVED_FIELDS[RecomputeLevel.set_const_0]
)


def requires_model_fields(
  *fields: str, recompute: RecomputeLevel = RecomputeLevel.none
) -> Callable[[F], F]:
  """Mark an event function as requiring specific model fields expanded per-world.

  修饰器：标记事件随机化函数所依赖的需按多环境 (per-world) 独立扩展的模型字段。
  被标记的字段将自动注册到 ``EventManager.domain_randomization_fields`` 中，
  以便仿真环境在初始化阶段通过 ``sim.expand_model_fields()`` 为各并行世界分配独立的 GPU 显存。

  Fields listed here are registered in ``EventManager.domain_randomization_fields``
  so that ``sim.expand_model_fields()`` allocates real per-world memory for them.

  Args:
    *fields: Model field names to expand per-world. / 需要按环境独立扩展的模型字段名列表。
    recompute: Recomputation level after modifying these fields.
      Derived fields are automatically appended to the model_fields list.
      修改这些字段后所需的模型常量重推导等级。对应的衍生字段将自动追加到模型扩展字段列表中。

  Example::

    @requires_model_fields("body_mass", recompute=RecomputeLevel.set_const)
    def body_mass(env, env_ids, ...):
      ...
  """
  derived = _DERIVED_FIELDS[recompute]
  all_fields = fields + tuple(f for f in derived if f not in fields)

  def decorator(func: F) -> F:
    func.model_fields = all_fields  # type: ignore[attr-defined]
    func.recompute = recompute  # type: ignore[attr-defined]
    return func

  return decorator


@dataclass(kw_only=True)
class EventTermCfg(ManagerTermBaseCfg):
  """Configuration for an event term.

  事件子项配置数据类。
  定义事件的触发时序模式、时间间隔区间、全局时钟开关与最小触发间隔步数。

  Event terms trigger operations at specific simulation events. They're commonly
  used for domain randomization, state resets, and periodic perturbations.

  The four modes determine when the event fires:
  四种触发模式决定了事件执行的时序节点：

  - ``"startup"``: Once when the environment initializes. Use for parameters that
    should be randomized per-environment but stay constant within an episode (e.g.,
    domain randomization).
    环境初始化时触发且仅执行一次。适用于在单个回合内保持恒定但在不同环境中不同的参数随机化（如静态连杆质量、摩擦因数）。

  - ``"reset"``: On every episode reset. Use for parameters that should vary between
    episodes (e.g., initial robot pose, domain randomization).
    每个回合重置时触发。适用于跨回合随机化的变量（如机器人初始关节位姿、初始基座高度、随机推力等）。

  - ``"interval"``: Periodically during simulation, controlled by ``interval_range_s``.
    Use for perturbations that should happen during episodes (e.g., pushing the robot,
    external disturbances).
    仿真运行期间周期性触发，由 ``interval_range_s`` 随机时间窗控制。适用于动态扰动（如模拟突发外力推撞）。

  - ``"step"``: Every environment step, unconditionally on all envs. Use for terms that
    manage per-step state such as force lifetimes (e.g., ``apply_body_impulse``).
    每个环境步均无条件触发。适用于逐时间步递减外力作用时间或维护外力衰减生命周期的算子。
  """

  mode: EventMode
  """When the event triggers: ``"startup"`` (once at init), ``"reset"`` (every
  episode), ``"interval"`` (periodically during simulation), or ``"step"`` (every
  environment step).
  事件触发时机：``"startup"`` (初始一次), ``"reset"`` (回合重置), ``"interval"`` (周期性), 或 ``"step"`` (每步)。
  """

  interval_range_s: tuple[float, float] | None = None
  """Time range in seconds for interval mode. The next trigger time is uniformly
  sampled from ``[min, max]``. Required when ``mode="interval"``.
  周期性模式的时间间隔范围（秒）。下一次触发时长在 ``[min, max]`` 内均匀随机采样。
  """

  is_global_time: bool = False
  """Whether all environments share the same timer. If True, all envs trigger
  simultaneously. If False (default), each env has an independent timer that
  resets on episode reset. Only applies to ``mode="interval"``.
  所有环境是否共享全局定时器。若为 True 则所有环境同时触发；若为 False 则各环境维护独立计时器并在自身重置时刷新。
  """

  min_step_count_between_reset: int = 0
  """Minimum environment steps between triggers. Prevents the event from firing
  too frequently when episodes reset rapidly. Only applies to ``mode="reset"``.
  Set to 0 (default) to trigger on every reset.
  两次触发之间的最小环境推进步数。防止在回合频繁失败快速重置时过度触发高开销计算。设为 0 表示每次重置均触发。
  """


class EventManager(ManagerBase):
  """Manages event-based operations for the environment.

  仿真事件管理器核心类。
  分类聚合不同触发模式（startup, reset, interval, step）的事件子项：
  1. 维护各环境的独立周期倒计时器；
  2. 实施重置防抖步数过滤 (min_step_count_between_reset)；
  3. 收集所有事件修改物理量所需的衍生计算等级 (RecomputeLevel)，在必要时触发底层 Warp 模型常量重新推导；
  4. 汇总所有子项依赖的每环境独立模型字段列表，为 GPU 显存分配提供依据。
  """

  _env: ManagerBasedRlEnv

  def __init__(self, cfg: dict[str, EventTermCfg], env: ManagerBasedRlEnv):
    """Initialize event manager.

    初始化事件管理器。

    Args:
      cfg: Mapping of event term names to EventTermCfg configurations. / 事件项配置字典。
      env: Reinforcement learning environment. / 强化学习环境实例。
    """
    self.cfg = deepcopy(cfg)
    self._mode_term_names: dict[EventMode, list[str]] = dict()
    self._mode_term_cfgs: dict[EventMode, list[EventTermCfg]] = dict()
    self._mode_class_term_cfgs: dict[EventMode, list[EventTermCfg]] = dict()
    self._domain_randomization_fields: list[str] = list()

    super().__init__(env=env)

  def __str__(self) -> str:
    """Pretty-printed string representation of event terms by mode and DR fields.

    打印各模式下激活的事件子项列表以及需进行显存扩展的领域随机化字段表格。
    """
    msg = f"<EventManager> contains {len(self._mode_term_names)} active terms.\n"
    for mode in self._mode_term_names:
      table = PrettyTable()
      table.title = f"Active Event Terms in Mode: '{mode}'"
      if mode == "interval":
        table.field_names = ["Index", "Name", "Interval time range (s)"]
        table.align["Name"] = "l"
        for index, (name, cfg) in enumerate(
          zip(self._mode_term_names[mode], self._mode_term_cfgs[mode], strict=False)
        ):
          table.add_row([index, name, cfg.interval_range_s])
      else:
        table.field_names = ["Index", "Name"]
        table.align["Name"] = "l"
        for index, name in enumerate(self._mode_term_names[mode]):
          table.add_row([index, name])
      msg += table.get_string()
      msg += "\n"
    if self._domain_randomization_fields:
      table = PrettyTable()
      table.title = "Domain Randomization Fields"
      table.field_names = ["Index", "Field Name"]
      table.align["Field Name"] = "l"
      for index, field in enumerate(self._domain_randomization_fields):
        table.add_row([index, field])
      msg += table.get_string()
      msg += "\n"
    return msg

  # Properties.

  @property
  def active_terms(self) -> dict[EventMode, list[str]]:
    """Mapping of event modes to active term names. / 事件模式到激活项名称列表的映射字典。"""
    return self._mode_term_names

  @property
  def available_modes(self) -> list[EventMode]:
    """List of currently configured event modes. / 当前已配置的事件模式列表。"""
    return list(self._mode_term_names.keys())

  @property
  def domain_randomization_fields(self) -> tuple[str, ...]:
    """Tuple of model field names that require per-world expansion.

    所有被注册事件项标记、需按环境独立扩展显存的模型字段元组。
    """
    return tuple(self._domain_randomization_fields)

  # Methods.

  def get_term_cfg(self, term_name: str) -> EventTermCfg:
    """Get the configuration of a specific event term by name.

    根据名称查找并返回事件子项配置。

    Args:
      term_name: Name of the event term. / 事件项名称。

    Returns:
      Matching EventTermCfg object. / 匹配的事件配置对象。
    """
    for mode in self._mode_term_names:
      if term_name in self._mode_term_names[mode]:
        index = self._mode_term_names[mode].index(term_name)
        return self._mode_term_cfgs[mode][index]
    raise ValueError(f"Event term '{term_name}' not found in active terms.")

  def reset(self, env_ids: torch.Tensor | None = None):
    """Reset internal timers and class-based event terms for specified environments.

    重置指定环境的类事件项及周期性计时器。

    Args:
      env_ids: Environment indices undergoing reset. / 触发重置的环境索引。

    Returns:
      Empty dictionary. / 空日志字典。
    """
    for mode_cfg in self._mode_class_term_cfgs.values():
      for term_cfg in mode_cfg:
        term_cfg.func.reset(env_ids=env_ids)
    if env_ids is None:
      num_envs = self._env.num_envs
    else:
      num_envs = len(env_ids)
    if "interval" in self._mode_term_cfgs:
      for index, term_cfg in enumerate(self._mode_class_term_cfgs["interval"]):
        if not term_cfg.is_global_time:
          assert term_cfg.interval_range_s is not None
          lower, upper = term_cfg.interval_range_s
          sampled_interval = (
            torch.rand(num_envs, device=self.device) * (upper - lower) + lower
          )
          self._interval_term_time_left[index][env_ids] = sampled_interval
    return {}

  def apply(
    self,
    mode: EventMode,
    env_ids: torch.Tensor | slice | None = None,
    dt: float | None = None,
    global_env_step_count: int | None = None,
  ):
    """Execute all active event terms registered under a specific mode.

    按指定模式触发执行所有注册的事件子项。
    处理时间衰减、防抖间隔过滤、子项执行以及统一模型常量重新推导计算。

    Args:
      mode: Target event trigger mode. / 目标触发模式 ('startup', 'reset', 'interval', 'step')。
      env_ids: Environment indices for reset/startup modes. / 环境索引。
      dt: Environment time delta for interval/step modes. / 时间步长（秒）。
      global_env_step_count: Total environment steps counter for reset anti-chattering.
                             全局环境总步数计数器（用于 reset 防抖）。

    Raises:
      ValueError: If required arguments for specific modes are missing or mismatched.
                  若缺少对应模式所需的入参。
    """
    if mode == "interval" and dt is None:
      raise ValueError(
        f"Event mode '{mode}' requires the time-step of the environment."
      )
    if mode == "interval" and env_ids is not None:
      raise ValueError(
        f"Event mode '{mode}' does not require environment indices. This is an undefined behavior"
        " as the environment indices are computed based on the time left for each environment."
      )
    if mode == "reset" and global_env_step_count is None:
      raise ValueError(
        f"Event mode '{mode}' requires the total number of environment steps to be provided."
      )
    if mode == "step" and dt is None:
      raise ValueError(
        f"Event mode '{mode}' requires the time-step of the environment."
      )

    strongest_fired = RecomputeLevel.none

    for index, term_cfg in enumerate(self._mode_term_cfgs[mode]):
      fired = False
      if mode == "interval":
        # Periodical interval countdown / 周期性倒计时逻辑
        time_left = self._interval_term_time_left[index]
        assert dt is not None
        time_left -= dt
        if term_cfg.is_global_time:
          if time_left < 1e-6:
            assert term_cfg.interval_range_s is not None
            lower, upper = term_cfg.interval_range_s
            sampled_interval = torch.rand(1) * (upper - lower) + lower
            self._interval_term_time_left[index][:] = sampled_interval
            term_cfg.func(self._env, None, **term_cfg.params)
            fired = True
        else:
          valid_env_ids = (time_left < 1e-6).nonzero().flatten()
          if len(valid_env_ids) > 0:
            assert term_cfg.interval_range_s is not None
            lower, upper = term_cfg.interval_range_s
            sampled_time = (
              torch.rand(len(valid_env_ids), device=self.device) * (upper - lower)
              + lower
            )
            self._interval_term_time_left[index][valid_env_ids] = sampled_time
            term_cfg.func(self._env, valid_env_ids, **term_cfg.params)
            fired = True
      elif mode == "step":
        # Unconditional per-step execution / 无条件每步执行
        term_cfg.func(self._env, None, **term_cfg.params)
        fired = True
      elif mode == "reset":
        # Reset execution with anti-chattering step count check / 带防抖步数检测的回合重置执行
        assert global_env_step_count is not None
        min_step_count = term_cfg.min_step_count_between_reset
        if env_ids is None:
          env_ids = slice(None)
        if min_step_count == 0:
          self._reset_term_last_triggered_step_id[index][env_ids] = (
            global_env_step_count
          )
          self._reset_term_last_triggered_once[index][env_ids] = True
          term_cfg.func(self._env, env_ids, **term_cfg.params)
          fired = True
        else:
          last_triggered_step = self._reset_term_last_triggered_step_id[index][env_ids]
          triggered_at_least_once = self._reset_term_last_triggered_once[index][env_ids]
          steps_since_triggered = global_env_step_count - last_triggered_step
          valid_trigger = steps_since_triggered >= min_step_count
          valid_trigger |= (last_triggered_step == 0) & ~triggered_at_least_once
          if isinstance(env_ids, torch.Tensor):
            valid_env_ids = env_ids[valid_trigger]
          else:
            valid_env_ids = valid_trigger.nonzero().flatten()
          if len(valid_env_ids) > 0:
            self._reset_term_last_triggered_once[index][valid_env_ids] = True
            self._reset_term_last_triggered_step_id[index][valid_env_ids] = (
              global_env_step_count
            )
            term_cfg.func(self._env, valid_env_ids, **term_cfg.params)
            fired = True
      else:
        # Default startup execution / 默认 startup 启动执行
        term_cfg.func(self._env, env_ids, **term_cfg.params)
        fired = True

      # Track highest recomputation level triggered / 记录触发的最高重计算等级
      if fired:
        level = getattr(term_cfg.func, "recompute", RecomputeLevel.none)
        strongest_fired = max(strongest_fired, level)

    # Execute derived constant recomputation in simulation / 触发仿真环境底层常量推导
    if strongest_fired != RecomputeLevel.none:
      self._env.sim.recompute_constants(strongest_fired)

  def debug_vis(self, visualizer: "DebugVisualizer") -> None:
    """Delegate debug visualization to class-based event terms.

    将调试可视化调用委托转发给具备 debug_vis 方法的类事件子项（如外力脉冲箭头）。
    """
    for mode_cfgs in self._mode_class_term_cfgs.values():
      for term_cfg in mode_cfgs:
        if hasattr(term_cfg.func, "debug_vis"):
          term_cfg.func.debug_vis(visualizer)

  def _prepare_terms(self) -> None:
    """Prepare and classify event terms according to their execution modes.

    解析配置字典，按触发模式分类存储，并初始化独立倒计时与触发历史状态张量。
    """
    self._interval_term_time_left: list[torch.Tensor] = list()
    self._reset_term_last_triggered_step_id: list[torch.Tensor] = list()
    self._reset_term_last_triggered_once: list[torch.Tensor] = list()

    for term_name, term_cfg in self.cfg.items():
      term_cfg: EventTermCfg | None
      if term_cfg is None:
        print(f"term: {term_name} set to None, skipping...")
        continue
      self._resolve_common_term_cfg(term_name, term_cfg)
      if term_cfg.mode not in self._mode_term_names:
        self._mode_term_names[term_cfg.mode] = list()
        self._mode_term_cfgs[term_cfg.mode] = list()
        self._mode_class_term_cfgs[term_cfg.mode] = list()
      self._mode_term_names[term_cfg.mode].append(term_name)
      self._mode_term_cfgs[term_cfg.mode].append(term_cfg)
      if hasattr(term_cfg.func, "reset") and callable(term_cfg.func.reset):
        self._mode_class_term_cfgs[term_cfg.mode].append(term_cfg)
      if term_cfg.mode == "interval":
        if term_cfg.interval_range_s is None:
          raise ValueError(
            f"Event term '{term_name}' has mode 'interval' but 'interval_range_s' is not specified."
          )
        if term_cfg.is_global_time:
          lower, upper = term_cfg.interval_range_s
          time_left = torch.rand(1) * (upper - lower) + lower
          self._interval_term_time_left.append(time_left)
        else:
          lower, upper = term_cfg.interval_range_s
          time_left = (
            torch.rand(self.num_envs, device=self.device) * (upper - lower) + lower
          )
          self._interval_term_time_left.append(time_left)
      elif term_cfg.mode == "reset":
        step_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
        self._reset_term_last_triggered_step_id.append(step_count)
        no_trigger = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._reset_term_last_triggered_once.append(no_trigger)

      func = term_cfg.func
      if hasattr(func, "model_fields"):
        for field in func.model_fields:
          if field not in self._domain_randomization_fields:
            self._domain_randomization_fields.append(field)
