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

"""Command manager for generating and updating commands.

指令管理器模块。
负责为智能体生成并定时更新任务目标指令（如线速度、角速度期望、朝向角、航点目标等）。
各指令项自带倒计时时钟，在设定时间区间内随机重新采样，同时支持指标追踪和 Viser 交互式 UI 调试。
"""

from __future__ import annotations

import abc
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import torch
from prettytable import PrettyTable

from mjlab.managers.manager_base import ManagerBase, ManagerTermBase

if TYPE_CHECKING:
  import viser

  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


@dataclass(kw_only=True)
class CommandTermCfg(abc.ABC):
  """Configuration for a command generator term.

  指令生成器子项配置抽象基类。
  定义指令重采样的时间周期区间、调试可视化开关以及子项构建方法。

  Command terms generate goal commands for the agent (e.g., target velocity,
  target position). Commands are automatically resampled at configurable
  intervals and can track metrics for logging.
  """

  resampling_time_range: tuple[float, float]
  """Time range in seconds for command resampling. When the timer expires, a new
  command is sampled and the timer is reset to a value uniformly drawn from
  ``[min, max]``. Set both values equal for fixed-interval resampling.
  指令重采样的有效时间区间（秒）。当倒计时耗尽时，触发新指令重采样，
  并将下一次倒计时时长在 ``[min, max]`` 内均匀随机采样。若二者相等则为固定周期重采样。
  """

  debug_vis: bool = False
  """Whether to enable debug visualization for this command term. When True,
  the command term's ``_debug_vis_impl`` method is called each frame to render
  visual aids (e.g., velocity arrows, target markers).
  是否启用该指令项的三维调试可视化（例如速度箭头、目标航点标记球等）。
  """

  @abc.abstractmethod
  def build(self, env: ManagerBasedRlEnv) -> CommandTerm:
    """Build the command term from this config.

    根据配置构建并实例化具体的 CommandTerm 对象。

    Args:
      env: The reinforcement learning environment instance. / 强化学习环境实例。

    Returns:
      Instantiated command term. / 实例化后的指令子项。
    """
    raise NotImplementedError


class CommandTerm(ManagerTermBase):
  """Base class for command terms.

  指令生成子项抽象基类。
  维护多并行环境的重采样倒计时器 ``time_left``、已生成指令计数器 ``command_counter``、
  跟踪指标字典 ``metrics`` 以及可选的交互界面与可视化逻辑。
  """

  def __init__(self, cfg: CommandTermCfg, env: ManagerBasedRlEnv):
    """Initialize command term.

    初始化指令子项。

    Args:
      cfg: Command term configuration. / 指令子项配置。
      env: Reinforcement learning environment. / 强化学习环境。
    """
    self.cfg = cfg
    super().__init__(env)
    self.metrics = dict()
    self.time_left = torch.zeros(self.num_envs, device=self.device)
    self.command_counter = torch.zeros(
      self.num_envs, device=self.device, dtype=torch.long
    )
    self._debug_vis_enabled: bool = True

  def debug_vis(self, visualizer: "DebugVisualizer") -> None:
    """Render debug visualizers if enabled in config and GUI checkbox.

    若配置与 GUI 开关均允许，则调用可视化具体实现渲染三维标记。

    Args:
      visualizer: DebugVisualizer rendering helper. / 调试可视化渲染辅助器。
    """
    if self.cfg.debug_vis and self._debug_vis_enabled:
      self._debug_vis_impl(visualizer)

  def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
    """Subclass implementation for custom 3D debug visualizations.

    子类自定义三维可视化具体绘制逻辑（如绘制速度矢量箭头）。
    """
    pass

  def create_gui(
    self,
    name: str,
    server: "viser.ViserServer",
    get_env_idx: Callable[[], int],
  ) -> None:
    """Create interactive GUI controls for this command term.

    在 Viser 网页交互面板中创建该指令的交互控件（如滑块、按钮）。

    Override in subclasses to add task-specific controls (e.g., velocity
    sliders) to the Viser viewer. Called once during viewer setup.

    The *name* argument is the term's key in the command manager config
    (e.g., ``"twist"``).

    Args:
      name: Name key of the term in command manager. / 在指令管理器中的注册名称。
      server: Viser server instance. / Viser 网页端服务器实例。
      get_env_idx: Callable returning currently focused environment index.
                   返回当前聚焦视角的单环境索引的可调用函数。
    """
    pass

  @property
  @abc.abstractmethod
  def command(self) -> torch.Tensor:
    """Current command tensor, shape: (num_envs, command_dim).

    当前指令张量，形状为 (num_envs, command_dim)。
    """
    raise NotImplementedError

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    """Reset command term timers and resample commands for specified environments.

    重置指定环境的指标统计与倒计时，并强制触发指令重采样。

    Args:
      env_ids: Environment indices to reset. / 触发重置的环境索引。

    Returns:
      Dictionary of logged metrics averages before reset. / 重置前所累计指标的均值字典。
    """
    assert isinstance(env_ids, torch.Tensor)
    extras = {}
    for metric_name, metric_value in self.metrics.items():
      extras[metric_name] = torch.mean(metric_value[env_ids]).item()
      metric_value[env_ids] = 0.0
    self.command_counter[env_ids] = 0
    self._resample(env_ids)
    return extras

  def after_sense(self) -> None:
    """Finalize sensor-dependent commands before observations are assembled."""

  def compute(self, dt: float) -> None:
    """Advance timers, resample expired commands, and update command states.

    推进环境时间：
    1. 调用 `_update_metrics` 收集当前步指标；
    2. 递减倒计时 `time_left -= dt`；
    3. 找出所有 `time_left <= 0` 的环境并触发 `_resample`；
    4. 执行连续时变指令状态更新 `_update_command`。

    Args:
      dt: Environment step duration in seconds. / 决策步时长（秒）。
    """
    self._update_metrics()
    self.time_left -= dt
    resample_env_ids = (self.time_left <= 0.0).nonzero().flatten()
    if len(resample_env_ids) > 0:
      self._resample(resample_env_ids)
    self._update_command()

  def _resample(self, env_ids: torch.Tensor) -> None:
    """Internal helper to refresh timers and sample new commands.

    重采样内部辅助方法：刷新倒计时器并在子类中生成新指令。
    """
    if len(env_ids) != 0:
      self.time_left[env_ids] = self.time_left[env_ids].uniform_(
        *self.cfg.resampling_time_range
      )
      self._resample_command(env_ids)
      self.command_counter[env_ids] += 1

  @abc.abstractmethod
  def _update_metrics(self) -> None:
    """Update tracking metrics based on the current state.

    根据当前物理状态更新指令追踪性能指标（如速度跟踪误差）。
    """
    raise NotImplementedError

  @abc.abstractmethod
  def _resample_command(self, env_ids: torch.Tensor) -> None:
    """Resample the command for the specified environments.

    为指定环境重新采样目标指令。子类必须实现。
    """
    raise NotImplementedError

  @abc.abstractmethod
  def _update_command(self) -> None:
    """Update the command based on the current state (e.g., heading correction).

    根据当前状态微调或更新指令（如根据机器人朝向调整相对速度指令）。
    """
    raise NotImplementedError


class CommandManager(ManagerBase):
  """Manages command generation for the environment.

  环境指令管理器核心类。
  聚合管理所有指令生成子项，提供周期性重采样步进驱动、Viser 网页控件生成、
  调试标记可视化分发以及指令张量查询接口。

  The command manager generates and updates goal commands for the agent (e.g.,
  target velocity, target position). Commands are resampled at configurable
  intervals and can track metrics for logging.
  """

  _env: ManagerBasedRlEnv

  def __init__(self, cfg: dict[str, CommandTermCfg], env: ManagerBasedRlEnv):
    """Initialize command manager and register terms.

    初始化指令管理器并构建指令子项。

    Args:
      cfg: Mapping of term names to CommandTermCfg configs. / 指令子项配置字典。
      env: Reinforcement learning environment. / 强化学习环境。
    """
    self._terms: dict[str, CommandTerm] = dict()

    self.cfg = cfg
    super().__init__(env)
    self._commands = dict()

  def __str__(self) -> str:
    """Pretty-printed string representation of registered command terms.

    打印当前注册的所有激活指令项及其类型的表格。
    """
    msg = f"<CommandManager> contains {len(self._terms.values())} active terms.\n"
    table = PrettyTable()
    table.title = "Active Command Terms"
    table.field_names = ["Index", "Name", "Type"]
    table.align["Name"] = "l"
    for index, (name, term) in enumerate(self._terms.items()):
      table.add_row([index, name, term.__class__.__name__])
    msg += table.get_string()
    msg += "\n"
    return msg

  def debug_vis(self, visualizer: "DebugVisualizer") -> None:
    """Forward debug visualization calls to all terms.

    将三维调试可视化渲染请求转发至各个指令子项。
    """
    for term in self._terms.values():
      term.debug_vis(visualizer)

  def create_gui(
    self,
    server: "viser.ViserServer",
    get_env_idx: Callable[[], int],
  ) -> None:
    """Let each command term create its interactive GUI controls in Viser.

    允许每个指令子项在 Viser 服务器面板中创建交互式控件。
    """
    for name, term in self._terms.items():
      term.create_gui(name, server, get_env_idx)

  def create_debug_vis_gui(self, server: "viser.ViserServer") -> None:
    """Add per-term debug visualization toggle checkboxes to Viser GUI.

    在 Viser 界面中为各可视化指令项添加勾选开关。
    """
    vis_terms = {name: term for name, term in self._terms.items() if term.cfg.debug_vis}
    if not vis_terms:
      return
    for name, term in vis_terms.items():
      cb = server.gui.add_checkbox(
        name.capitalize(),
        initial_value=term._debug_vis_enabled,
      )

      def _on_update(_ev, _term: CommandTerm = term, _cb=cb) -> None:
        _term._debug_vis_enabled = _cb.value

      cb.on_update(_on_update)

  # Properties.

  @property
  def active_terms(self) -> list[str]:
    """List of active command term names. / 激活的指令项名称列表。"""
    return list(self._terms.keys())

  def get_active_iterable_terms(
    self, env_idx: int
  ) -> Sequence[tuple[str, Sequence[float]]]:
    """Retrieve command values for a single environment index.

    获取指定单个环境的指令数值列表。

    Args:
      env_idx: Environment index. / 目标环境标量索引。
    """
    terms = []
    idx = 0
    for name, term in self._terms.items():
      terms.append((name, term.command[env_idx].cpu().tolist()))
      idx += term.command.shape[1]
    return terms

  def reset(self, env_ids: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """Reset commands and metrics for specified environments.

    重置指定环境的指令项，并收集重置指标日志。

    Args:
      env_ids: Environment indices undergoing reset. / 触发重置的环境索引。

    Returns:
      Dictionary of logged metrics under 'Metrics/<term_name>/<metric_name>'.
      记录的指标字典。
    """
    extras = {}
    for name, term in self._terms.items():
      metrics = term.reset(env_ids=env_ids)
      for metric_name, metric_value in metrics.items():
        extras[f"Metrics/{name}/{metric_name}"] = metric_value
    return extras

  def after_sense(self) -> None:
    for term in self._terms.values():
      term.after_sense()

  def compute(self, dt: float) -> None:
    """Step command computation for all terms.

    推进所有指令子项的时间步步进与重采样。

    Args:
      dt: Step delta time in seconds. / 时间步长（秒）。
    """
    for term in self._terms.values():
      term.compute(dt)

  def get_command(self, name: str) -> torch.Tensor:
    """Retrieve the output command tensor of a specific term.

    获取指定指令子项的输出张量。

    Args:
      name: Name of the command term. / 指令子项名称。

    Returns:
      Tensor of shape (num_envs, command_dim). / 目标指令张量。
    """
    return self._terms[name].command

  def get_term(self, name: str) -> CommandTerm:
    """Get the CommandTerm instance by name. / 按名称获取指令子项实例。"""
    return self._terms[name]

  def get_term_cfg(self, name: str) -> CommandTermCfg:
    """Get the CommandTermCfg configuration by name. / 按名称获取指令子项配置。"""
    return self.cfg[name]

  def _prepare_terms(self):
    """Build and register command terms from configuration.

    根据配置构建并注册指令子项，并进行类型安全校验。
    """
    for term_name, term_cfg in self.cfg.items():
      term_cfg: CommandTermCfg | None
      if term_cfg is None:
        print(f"term: {term_name} set to None, skipping...")
        continue
      term = term_cfg.build(self._env)
      if not isinstance(term, CommandTerm):
        raise TypeError(
          f"Returned object for the term {term_name} is not of type CommandType."
        )
      self._terms[term_name] = term


class NullCommandManager:
  """Placeholder for absent command manager that safely no-ops all operations.

  空对象指令管理器。
  用于在无目标指令任务中作为占位符，所有操作均执行安全空操作 (no-op)，避免 None 判空逻辑。
  """

  def __init__(self):
    self.active_terms: list[str] = []
    self._terms: dict[str, Any] = {}
    self.cfg = None

  def __str__(self) -> str:
    return "<NullCommandManager> (inactive)"

  def __repr__(self) -> str:
    return "NullCommandManager()"

  def debug_vis(self, visualizer: "DebugVisualizer") -> None:
    pass

  def create_gui(
    self,
    server: "viser.ViserServer",
    get_env_idx: Callable[[], int],
  ) -> None:
    pass

  def create_debug_vis_gui(self, server: "viser.ViserServer") -> None:
    pass

  def get_active_iterable_terms(
    self, env_idx: int
  ) -> Sequence[tuple[str, Sequence[float]]]:
    return []

  def reset(self, env_ids: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    return {}

  def after_sense(self) -> None:
    pass

  def compute(self, dt: float) -> None:
    pass

  def get_command(self, name: str) -> None:
    return None

  def get_term(self, name: str) -> None:
    return None

  def get_term_cfg(self, name: str) -> None:
    return None
