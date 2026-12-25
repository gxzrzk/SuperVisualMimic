"""DC motor actuator with velocity-based saturation model.

直流无刷/有刷电机执行器（带基于反电动势与转速衰减的力矩饱和模型）：
- ``DcMotorActuatorCfg``: 电机动力学参数配置（堵转力矩 saturation_effort、空载转速 velocity_limit、额定连续出力 effort_limit）；
- ``DcMotorActuator``: 基于线性力矩-转速特性曲线 (Torque-Speed Curve) 约束 PD 期望力矩的执行器实现。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg

if TYPE_CHECKING:
  from mjlab.entity import Entity

DcMotorCfgT = TypeVar("DcMotorCfgT", bound="DcMotorActuatorCfg")


@dataclass(kw_only=True)
class DcMotorActuatorCfg(IdealPdActuatorCfg):
  """Configuration for DC motor actuator with velocity-based saturation.

  带转速饱和特性的直流电机配置：
  在理想 PD 控制器基础上引入真实电机的力矩-转速外特性方程：
  电机在零转速下输出峰值堵转力矩 ($\tau_{stall} = \text{saturation\_effort}$)，
  随转速线性衰减，并在达到空载转速 ($\omega_{max} = \text{velocity\_limit}$) 时力矩降为 0。
  """

  saturation_effort: float
  """Peak motor torque at zero velocity (stall torque in N*m). / 零转速峰值堵转力矩 (N*m)。"""

  velocity_limit: float
  """Maximum motor velocity (no-load speed in rad/s). / 电机最高空载转速 (rad/s)。"""

  def __post_init__(self) -> None:
    """Validate DC motor parameters and issue physical warnings. / 校验电机物理参数。"""
    import warnings

    if self.effort_limit == float("inf"):
      warnings.warn(
        "effort_limit is set to inf for DcMotorActuator, which creates an "
        "unrealistic motor with unlimited continuous torque. Consider setting "
        "effort_limit to your motor's continuous rating (<= saturation_effort). "
        "Use IdealPdActuator if you truly want unlimited torque.",
        UserWarning,
        stacklevel=2,
      )

    if self.effort_limit > self.saturation_effort:
      warnings.warn(
        f"effort_limit ({self.effort_limit}) exceeds saturation_effort "
        f"({self.saturation_effort}). For realistic motors, continuous torque "
        "should be <= peak torque.",
        UserWarning,
        stacklevel=2,
      )

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> DcMotorActuator:
    """Build DcMotorActuator instance. / 构建直流电机执行器实例。"""
    return DcMotorActuator(self, entity, target_ids, target_names)


class DcMotorActuator(IdealPdActuator[DcMotorCfgT], Generic[DcMotorCfgT]):
  """DC motor actuator with velocity-based saturation model.

  基于线性力矩-转速衰减曲线的直流电机执行器：
  继承 ``IdealPdActuator``，在计算出 PD 期望力矩后，根据当前关节瞬时速度 $\dot{q}$
  施加电机反电动势引起的动态包络限幅：
  $$\tau_{top} = \tau_{stall} \cdot \left(1.0 - \frac{\dot{q}}{\omega_{max}}\right)$$
  $$\tau_{bottom} = \tau_{stall} \cdot \left(-1.0 - \frac{\dot{q}}{\omega_{max}}\right)$$
  并与额定连续力矩限幅 $\tau_{limit}$ 取交集约束：
  $$\tau_{output} = \text{clamp}(\tau_{pd}, \max(-\tau_{limit}, \tau_{bottom}), \min(\tau_{limit}, \tau_{top}))$$
  """

  def __init__(
    self,
    cfg: DcMotorCfgT,
    entity: Entity,
    target_ids: list[int],
    target_names: list[str],
  ) -> None:
    super().__init__(cfg, entity, target_ids, target_names)
    self.saturation_effort: torch.Tensor | None = None
    self.velocity_limit_motor: torch.Tensor | None = None
    self._vel_at_effort_lim: torch.Tensor | None = None
    self._joint_vel_clipped: torch.Tensor | None = None

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    """Initialize motor saturation limits and corner velocities.

    编译后初始化：分配堵转力矩与空载转速张量，计算特性曲线与连续力矩相交的转折速度阈值。
    """
    super().initialize(mj_model, model, data, device)

    num_envs = data.nworld
    num_joints = len(self._target_names)

    self.saturation_effort = torch.full(
      (num_envs, num_joints),
      self.cfg.saturation_effort,
      dtype=torch.float,
      device=device,
    )
    self.velocity_limit_motor = torch.full(
      (num_envs, num_joints),
      self.cfg.velocity_limit,
      dtype=torch.float,
      device=device,
    )

    # 计算力矩-转速曲线与额定连续力矩相交的拐点速度
    assert self.force_limit is not None
    self._vel_at_effort_lim = self.velocity_limit_motor * (
      1 + self.force_limit / self.saturation_effort
    )
    self._joint_vel_clipped = torch.zeros(num_envs, num_joints, device=device)

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    """Compute PD torque and clip with DC motor saturation model.

    记录当前关节速度反馈，调用父类 PD 运算并触发 ``_clip_effort()``。
    """
    assert self._joint_vel_clipped is not None
    self._joint_vel_clipped[:] = cmd.vel
    return super().compute(cmd)

  def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
    """Clip effort by torque-speed curve and continuous thermal limit.

    依据电机转矩-转速外特性与额定持续力矩限幅对期望出力进行双重截断。
    """
    assert self.saturation_effort is not None
    assert self.velocity_limit_motor is not None
    assert self.force_limit is not None
    assert self._vel_at_effort_lim is not None
    assert self._joint_vel_clipped is not None

    # 将瞬时转速截断在最大转折速度以内 / Clip velocity to corner velocity range
    vel_clipped = torch.clamp(
      self._joint_vel_clipped,
      min=-self._vel_at_effort_lim,
      max=self._vel_at_effort_lim,
    )

    # 计算正向与反向转矩-转速上下边界 / Compute torque-speed curve limits
    torque_speed_top = self.saturation_effort * (
      1.0 - vel_clipped / self.velocity_limit_motor
    )
    torque_speed_bottom = self.saturation_effort * (
      -1.0 - vel_clipped / self.velocity_limit_motor
    )

    # 施加额定连续力矩物理约束 / Apply continuous torque constraint
    max_effort = torch.clamp(torque_speed_top, max=self.force_limit)
    min_effort = torch.clamp(torque_speed_bottom, min=-self.force_limit)

    return torch.clamp(effort, min=min_effort, max=max_effort)
