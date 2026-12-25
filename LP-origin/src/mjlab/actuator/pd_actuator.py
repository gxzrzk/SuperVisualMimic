"""Ideal proportional-derivative (PD) impedance control actuator.

理想比例-微分 (PD) 关节阻抗控制执行器：
- ``IdealPdActuatorCfg``: 刚度 $k_p$、阻尼 $k_d$ 与力矩限幅配置；
- ``IdealPdActuator``: 基于期望位置、期望速度与前馈力矩的动力学闭环阻抗控制：
  $$\tau = k_p (q_{des} - q) + k_d (\dot{q}_{des} - \dot{q}) + \tau_{ff}$$
  $$\tau_{output} = \text{clamp}(\tau, -\tau_{limit}, \tau_{limit})$$
- 支持面向域随机化 (Domain Randomization) 的环境独立增益动态重设接口 (``set_gains``, ``set_effort_limit``)。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.actuator.actuator import Actuator, ActuatorCfg, ActuatorCmd
from mjlab.utils.spec import create_motor_actuator

if TYPE_CHECKING:
  from mjlab.entity import Entity

IdealPdCfgT = TypeVar("IdealPdCfgT", bound="IdealPdActuatorCfg")


@dataclass(kw_only=True)
class IdealPdActuatorCfg(ActuatorCfg):
  """Configuration for ideal PD actuator.

  理想 PD 阻抗执行器参数配置：
  定义比例增益 (stiffness / kp)、微分增益 (damping / kd) 以及峰值力矩限幅 (effort_limit)。
  """

  stiffness: float
  """PD stiffness (proportional gain kp) in N*m/rad or N/m. / 比例刚度增益 kp。"""
  damping: float
  """PD damping (derivative gain kd) in N*m*s/rad or N*s/m. / 微分阻尼增益 kd。"""
  effort_limit: float = float("inf")
  """Maximum force/torque limit in N*m or N. / 最大允许输出力矩或力限幅（默认无穷大）。"""

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> IdealPdActuator:
    """Build IdealPdActuator instance. / 构建理想 PD 执行器实例。"""
    return IdealPdActuator(self, entity, target_ids, target_names)


class IdealPdActuator(Actuator, Generic[IdealPdCfgT]):
  """Ideal PD control actuator.

  理想 PD 关节阻抗控制执行器：
  底层在 MuJoCo 中注入原生的直接力矩电机 ``<motor>``，而在 Python/PyTorch 控制层
  显式执行闭环 PD 计算，确保与强化学习高频/低频控制逻辑无缝契合，
  并支持每环境独立的刚度/阻尼在线域随机化。
  """

  def __init__(
    self,
    cfg: IdealPdCfgT,
    entity: Entity,
    target_ids: list[int],
    target_names: list[str],
  ) -> None:
    super().__init__(cfg, entity, target_ids, target_names)
    self.stiffness: torch.Tensor | None = None
    self.damping: torch.Tensor | None = None
    self.force_limit: torch.Tensor | None = None
    self.default_stiffness: torch.Tensor | None = None
    self.default_damping: torch.Tensor | None = None
    self.default_force_limit: torch.Tensor | None = None

  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    """Add <motor> actuator to spec, one per target.

    在模型编译前向实体 MjSpec 插入原生 motor 执行器元素，
    将控制通道配置为直接前馈力矩驱动。
    """
    for target_name in target_names:
      actuator = create_motor_actuator(
        spec,
        target_name,
        effort_limit=self.cfg.effort_limit,
        armature=self.cfg.armature,
        frictionloss=self.cfg.frictionloss,
        transmission_type=self.cfg.transmission_type,
      )
      self._mjs_actuators.append(actuator)

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    """Initialize per-environment gain and limit tensors.

    编译后初始化：为所有并行环境分配独立的刚度、阻尼与力矩限幅张量，
    并备份原始默认基准值用于重置。
    """
    super().initialize(mj_model, model, data, device)

    num_envs = data.nworld
    num_joints = len(self._target_names)
    self.stiffness = torch.full(
      (num_envs, num_joints), self.cfg.stiffness, dtype=torch.float, device=device
    )
    self.damping = torch.full(
      (num_envs, num_joints), self.cfg.damping, dtype=torch.float, device=device
    )
    self.force_limit = torch.full(
      (num_envs, num_joints), self.cfg.effort_limit, dtype=torch.float, device=device
    )

    self.default_stiffness = self.stiffness.clone()
    self.default_damping = self.damping.clone()
    self.default_force_limit = self.force_limit.clone()

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    """Compute PD control torques with feedforward effort and limits.

    计算关节闭环阻抗控制力矩：
    $$\tau = k_p (q_{target} - q) + k_d (\dot{q}_{target} - \dot{q}) + \tau_{feedforward}$$
    并执行对称力矩限幅截断。
    """
    assert self.stiffness is not None
    assert self.damping is not None

    pos_error = cmd.position_target - cmd.pos
    vel_error = cmd.velocity_target - cmd.vel

    computed_torques = self.stiffness * pos_error
    computed_torques += self.damping * vel_error
    computed_torques += cmd.effort_target

    return self._clip_effort(computed_torques)

  def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
    """Clip effort symmetrically by force_limit. / 依据力矩限幅进行对称截断。"""
    assert self.force_limit is not None
    return torch.clamp(effort, -self.force_limit, self.force_limit)

  def set_gains(
    self,
    env_ids: torch.Tensor | slice,
    kp: torch.Tensor | None = None,
    kd: torch.Tensor | None = None,
  ) -> None:
    """Set PD gains for specified environments.

    为指定环境在线动态更新 PD 增益参数（用于关节刚度/阻尼域随机化）：

    Args:
      env_ids: Environment indices to update. / 需要更新的环境索引。
      kp: New proportional gains. Shape: (num_envs, num_actuators) or (num_envs,). / 新的比例增益。
      kd: New derivative gains. Shape: (num_envs, num_actuators) or (num_envs,). / 新的微分增益。
    """
    assert self.stiffness is not None
    assert self.damping is not None

    if kp is not None:
      if kp.ndim == 1:
        kp = kp.unsqueeze(-1)
      self.stiffness[env_ids] = kp

    if kd is not None:
      if kd.ndim == 1:
        kd = kd.unsqueeze(-1)
      self.damping[env_ids] = kd

  def set_effort_limit(
    self, env_ids: torch.Tensor | slice, effort_limit: torch.Tensor
  ) -> None:
    """Set effort limits for specified environments.

    为指定环境动态更新最大力矩上限（用于电机热退磁或硬件出力随机化）：

    Args:
      env_ids: Environment indices to update. / 需要更新的环境索引。
      effort_limit: New effort limits. / 新的力矩上限张量。
    """
    assert self.force_limit is not None

    if effort_limit.ndim == 1:
      effort_limit = effort_limit.unsqueeze(-1)
    self.force_limit[env_ids] = effort_limit
