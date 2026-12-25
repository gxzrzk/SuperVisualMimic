"""Generic delayed actuator wrapper for simulating communication and control latency.

执行器控制时滞通用包装器（模拟通信与硬件执行延迟）：
- ``DelayedActuatorCfg``: 时滞参数配置（基础执行器 base_cfg、时滞目标 delay_target、物理步时滞区间 [min_lag, max_lag]、时滞更新周期与随机保持概率）；
- ``DelayedActuator``: 基于循环历史缓冲区 ``DelayBuffer`` 实现的通用包装器，
  将期望位置/速度/力矩指令滞后若干物理时间步后注入底层执行器。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.actuator.actuator import Actuator, ActuatorCfg, ActuatorCmd
from mjlab.utils.buffers import DelayBuffer

if TYPE_CHECKING:
  from mjlab.entity import Entity


@dataclass(kw_only=True)
class DelayedActuatorCfg(ActuatorCfg):
  """Configuration for delayed actuator wrapper.

  执行器时滞包装器参数配置：
  包装任意基础执行器配置，向控制输入注入离散物理步延迟。
  例如：仿真物理步频 500Hz ($dt=2\,\text{ms}$)，控制决策频率 50Hz (decimation=10)，
  设置 lag=2 则代表 4ms 的物理传输时滞。
  """

  target_names_expr: tuple[str, ...] = field(init=False, default=())

  base_cfg: ActuatorCfg
  """Configuration for the underlying actuator. / 被包装的底层基础执行器配置。"""

  def __post_init__(self):
    """Sync target names and transmission from base config. / 同步目标名称与传动类型。"""
    object.__setattr__(self, "target_names_expr", self.base_cfg.target_names_expr)
    object.__setattr__(self, "transmission_type", self.base_cfg.transmission_type)

  delay_target: (
    Literal["position", "velocity", "effort"]
    | tuple[Literal["position", "velocity", "effort"], ...]
  ) = "position"
  """Which command target(s) to delay.

  需要施加时滞的控制目标量：'position' (位置)、'velocity' (速度) 或 'effort' (力矩)，
  支持元组组合同时延迟多个量。
  """

  delay_min_lag: int = 0
  """Minimum delay lag in physics timesteps. / 最小延迟物理步数。"""

  delay_max_lag: int = 0
  """Maximum delay lag in physics timesteps. / 最大延迟物理步数。"""

  delay_hold_prob: float = 0.0
  """Probability of keeping previous lag when updating. / 随机抽样更新时保持上一时滞步数的概率。"""

  delay_update_period: int = 0
  """Period for updating delays in physics timesteps (0 = every step). / 时滞随机采样更新周期 (0=每步更新)。"""

  delay_per_env_phase: bool = True
  """Whether each environment has a different phase offset. / 各并行环境是否采用异相相位偏移。"""

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> DelayedActuator:
    """Build DelayedActuator instance. / 构建时滞执行器包装器实例。"""
    base_actuator = self.base_cfg.build(entity, target_ids, target_names)
    return DelayedActuator(self, base_actuator)


class DelayedActuator(Actuator[DelayedActuatorCfg]):
  """Generic wrapper that adds delay to any actuator.

  通用执行器时滞包装器：
  内部维护针对位置、速度或力矩的环形时滞缓冲区 ``DelayBuffer``，
  在调用底层执行器的 ``compute()`` 之前先对目标指令执行物理时序延迟。
  """

  def __init__(self, cfg: DelayedActuatorCfg, base_actuator: Actuator) -> None:
    super().__init__(
      cfg,
      base_actuator.entity,
      base_actuator._target_ids_list,
      base_actuator._target_names,
    )
    self._base_actuator = base_actuator
    self._delay_buffers: dict[str, DelayBuffer] = {}

  @property
  def base_actuator(self) -> Actuator:
    """The underlying actuator being wrapped. / 获取被包装的底层原生执行器。"""
    return self._base_actuator

  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    """Delegate spec editing to the base actuator. / 委托底层执行器修改 MjSpec。"""
    self._base_actuator.edit_spec(spec, target_names)
    self._mjs_actuators = self._base_actuator._mjs_actuators

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    """Initialize base actuator and allocate delay ring buffers.

    初始化底层执行器，并为各配置的延迟控制量构建多环境 DelayBuffer 环形缓存。
    """
    self._base_actuator.initialize(mj_model, model, data, device)

    self._target_ids = self._base_actuator._target_ids
    self._ctrl_ids = self._base_actuator._ctrl_ids
    self._global_ctrl_ids = self._base_actuator._global_ctrl_ids

    targets = (
      (self.cfg.delay_target,)
      if isinstance(self.cfg.delay_target, str)
      else self.cfg.delay_target
    )

    # 为每个指定的控制目标创建独立的延迟队列 / Create independent delay buffer for each target
    for target in targets:
      self._delay_buffers[target] = DelayBuffer(
        min_lag=self.cfg.delay_min_lag,
        max_lag=self.cfg.delay_max_lag,
        batch_size=data.nworld,
        device=device,
        hold_prob=self.cfg.delay_hold_prob,
        update_period=self.cfg.delay_update_period,
        per_env_phase=self.cfg.delay_per_env_phase,
      )

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    """Push current commands to delay buffers and compute with delayed targets.

    将当前指令压入对应时滞缓冲区，提取延迟后的目标值，并传递给底层执行器执行计算。
    """
    position_target = cmd.position_target
    velocity_target = cmd.velocity_target
    effort_target = cmd.effort_target

    if "position" in self._delay_buffers:
      self._delay_buffers["position"].append(cmd.position_target)
      position_target = self._delay_buffers["position"].compute()

    if "velocity" in self._delay_buffers:
      self._delay_buffers["velocity"].append(cmd.velocity_target)
      velocity_target = self._delay_buffers["velocity"].compute()

    if "effort" in self._delay_buffers:
      self._delay_buffers["effort"].append(cmd.effort_target)
      effort_target = self._delay_buffers["effort"].compute()

    delayed_cmd = ActuatorCmd(
      position_target=position_target,
      velocity_target=velocity_target,
      effort_target=effort_target,
      pos=cmd.pos,
      vel=cmd.vel,
    )

    return self._base_actuator.compute(delayed_cmd)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Reset delay buffers and base actuator for specified environments.

    重置指定环境的时滞缓冲区与底层执行器状态。
    """
    for buffer in self._delay_buffers.values():
      buffer.reset(env_ids)
    self._base_actuator.reset(env_ids)

  def set_lags(
    self,
    lags: torch.Tensor,
    env_ids: torch.Tensor | slice | None = None,
  ) -> None:
    """Set delay lag values for specified environments.

    显式设定指定环境的时滞物理步数（用于领域随机化 Curriculum）。

    Args:
      lags: Lag values in physics timesteps. Shape: (num_env_ids,) or scalar.
      env_ids: Environment indices to set. If None, sets all environments.
    """
    for buffer in self._delay_buffers.values():
      buffer.set_lags(lags, env_ids)

  def update(self, dt: float) -> None:
    """Update base actuator state. / 推进底层执行器时步。"""
    self._base_actuator.update(dt)
