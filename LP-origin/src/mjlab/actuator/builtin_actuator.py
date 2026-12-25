"""MuJoCo built-in actuators created programmatically via MjSpec API.

MuJoCo 原生内置执行器模块（通过 MjSpec API 程序化动态创建）：
- ``BuiltinPositionActuator``: 原生位置伺服执行器（内置 PD 闭环刚度 $k_p$、阻尼 $k_d$ 及输出力矩限幅）；
- ``BuiltinMotorActuator``: 原生直接力矩/推力电机（直接透传前馈力矩，支持齿轮比 gear 与出力上限）；
- ``BuiltinVelocityActuator``: 原生速度阻尼执行器（内置阻尼增益，直接追踪速度目标）；
- ``BuiltinMuscleActuator``: 原生仿生肌肉执行器（基于 Hill 肌肉模型，具备力-长度-速度三维非线性生物力学特性）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.actuator.actuator import (
  Actuator,
  ActuatorCfg,
  ActuatorCmd,
  TransmissionType,
)
from mjlab.utils.spec import (
  create_motor_actuator,
  create_muscle_actuator,
  create_position_actuator,
  create_velocity_actuator,
)

if TYPE_CHECKING:
  from mjlab.entity import Entity


@dataclass(kw_only=True)
class BuiltinPositionActuatorCfg(ActuatorCfg):
  """Configuration for MuJoCo built-in position actuator.

  MuJoCo 原生内置位置执行器配置：
  底层为每个目标在 MjSpec 中插入一个 ``<position>`` 执行器元素，
  配置位置刚度 (stiffness)、阻尼 (damping)、出力上限 (effort_limit) 以及转子电枢 (armature)。
  """

  stiffness: float
  """PD proportional gain (kp) in N*m/rad or N/m. / 比例增益 (刚度 kp)。"""
  damping: float
  """PD derivative gain (kd) in N*m*s/rad or N*s/m. / 微分增益 (阻尼 kd)。"""
  effort_limit: float | None = None
  """Maximum actuator force/torque. If None, no limit is applied. / 最大输出力或力矩限幅。"""

  def __post_init__(self) -> None:
    """Validate configuration. / 校验传动类型约束。"""
    super().__post_init__()
    if self.transmission_type == TransmissionType.SITE:
      raise ValueError(
        "BuiltinPositionActuatorCfg does not support SITE transmission. "
        "Use BuiltinMotorActuatorCfg for site transmission."
      )

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> BuiltinPositionActuator:
    """Build BuiltinPositionActuator instance. / 构建原生位置执行器实例。"""
    return BuiltinPositionActuator(self, entity, target_ids, target_names)


class BuiltinPositionActuator(Actuator[BuiltinPositionActuatorCfg]):
  """MuJoCo built-in position actuator.

  MuJoCo 原生内置位置控制执行器：
  底层依靠 MuJoCo 求解器直接对控制输入 $q_{des}$ 施加 $k_p (q_{des} - q) - k_d \dot{q}$ 的力矩。
  ``compute()`` 仅直接透传期望位置指令。
  """

  def __init__(
    self,
    cfg: BuiltinPositionActuatorCfg,
    entity: Entity,
    target_ids: list[int],
    target_names: list[str],
  ) -> None:
    super().__init__(cfg, entity, target_ids, target_names)

  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    """Add <position> actuators to the entity's MjSpec. / 向 MjSpec 插入 position 执行器。"""
    for target_name in target_names:
      actuator = create_position_actuator(
        spec,
        target_name,
        stiffness=self.cfg.stiffness,
        damping=self.cfg.damping,
        effort_limit=self.cfg.effort_limit,
        armature=self.cfg.armature,
        frictionloss=self.cfg.frictionloss,
        transmission_type=self.cfg.transmission_type,
      )
      self._mjs_actuators.append(actuator)

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    """Pass position target directly as control signal. / 透传目标位置张量。"""
    return cmd.position_target


@dataclass(kw_only=True)
class BuiltinMotorActuatorCfg(ActuatorCfg):
  """Configuration for MuJoCo built-in motor actuator.

  MuJoCo 原生内置直接力矩电机配置：
  底层在 MjSpec 中插入 ``<motor>`` 标签，直接将控制信号乘以减速比 gear 输出为关节力矩。
  """

  effort_limit: float
  """Maximum actuator effort. / 电机最大输出出力限幅 (N 或 N*m)。"""
  gear: float = 1.0
  """Actuator gear ratio. / 电机传动齿轮比。"""

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> BuiltinMotorActuator:
    """Build BuiltinMotorActuator instance. / 构建原生直接力矩电机实例。"""
    return BuiltinMotorActuator(self, entity, target_ids, target_names)


class BuiltinMotorActuator(Actuator[BuiltinMotorActuatorCfg]):
  """MuJoCo built-in motor actuator.

  MuJoCo 原生内置力矩电机执行器：
  用于力矩控制模式 (Torque Control)，``compute()`` 直接透传期望力矩 ``effort_target``。
  """

  def __init__(
    self,
    cfg: BuiltinMotorActuatorCfg,
    entity: Entity,
    target_ids: list[int],
    target_names: list[str],
  ) -> None:
    super().__init__(cfg, entity, target_ids, target_names)

  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    """Add <motor> actuators to the entity's MjSpec. / 向 MjSpec 插入 motor 执行器。"""
    for target_name in target_names:
      actuator = create_motor_actuator(
        spec,
        target_name,
        effort_limit=self.cfg.effort_limit,
        gear=self.cfg.gear,
        armature=self.cfg.armature,
        frictionloss=self.cfg.frictionloss,
        transmission_type=self.cfg.transmission_type,
      )
      self._mjs_actuators.append(actuator)

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    """Pass effort target directly as control signal. / 透传前馈力矩目标张量。"""
    return cmd.effort_target


@dataclass(kw_only=True)
class BuiltinVelocityActuatorCfg(ActuatorCfg):
  """Configuration for MuJoCo built-in velocity actuator.

  MuJoCo 原生内置速度执行器配置：
  底层在 MjSpec 中插入 ``<velocity>`` 标签，利用阻尼增益 (damping) 跟踪期望速度。
  """

  damping: float
  """Damping gain (kd) in N*m*s/rad or N*s/m. / 速度跟踪阻尼增益。"""
  effort_limit: float | None = None
  """Maximum actuator force/torque. If None, no limit is applied. / 最大力矩限幅。"""

  def __post_init__(self) -> None:
    """Validate configuration. / 校验传动类型约束。"""
    super().__post_init__()
    if self.transmission_type == TransmissionType.SITE:
      raise ValueError(
        "BuiltinVelocityActuatorCfg does not support SITE transmission. "
        "Use BuiltinMotorActuatorCfg for site transmission."
      )

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> BuiltinVelocityActuator:
    """Build BuiltinVelocityActuator instance. / 构建原生速度执行器实例。"""
    return BuiltinVelocityActuator(self, entity, target_ids, target_names)


class BuiltinVelocityActuator(Actuator[BuiltinVelocityActuatorCfg]):
  """MuJoCo built-in velocity actuator.

  MuJoCo 原生内置速度伺服执行器：
  ``compute()`` 直接透传期望速度目标 ``velocity_target``。
  """

  def __init__(
    self,
    cfg: BuiltinVelocityActuatorCfg,
    entity: Entity,
    target_ids: list[int],
    target_names: list[str],
  ) -> None:
    super().__init__(cfg, entity, target_ids, target_names)

  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    """Add <velocity> actuators to the entity's MjSpec. / 向 MjSpec 插入 velocity 执行器。"""
    for target_name in target_names:
      actuator = create_velocity_actuator(
        spec,
        target_name,
        damping=self.cfg.damping,
        effort_limit=self.cfg.effort_limit,
        armature=self.cfg.armature,
        frictionloss=self.cfg.frictionloss,
        transmission_type=self.cfg.transmission_type,
      )
      self._mjs_actuators.append(actuator)

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    """Pass velocity target directly as control signal. / 透传目标速度张量。"""
    return cmd.velocity_target


@dataclass(kw_only=True)
class BuiltinMuscleActuatorCfg(ActuatorCfg):
  """Configuration for MuJoCo built-in muscle actuator.

  MuJoCo 原生内置仿生肌肉执行器配置：
  基于生物力学 Hill 肌肉模型，模拟肌肉激活、收缩动力学以及力-长度-速度非线性曲线。
  """

  length_range: tuple[float, float] = (0.0, 0.0)
  """Operating length range for muscle actuator. / 肌肉肌腱工作长度区间。"""
  gear: float = 1.0
  """Gear ratio. / 传动比。"""
  timeconst: tuple[float, float] = (0.01, 0.04)
  """Activation and deactivation time constants in seconds. / 激活与去激活一阶时间常数 (秒)。"""
  tausmooth: float = 0.0
  """Smoothing time constant. / 平滑滤波时间常数。"""
  range: tuple[float, float] = (0.75, 1.05)
  """Operating range of normalized muscle length. / 归一化肌肉长度操作区间。"""
  force: float = -1.0
  """Peak isometric muscle force (if -1, defaults to scale * FLV). / 肌肉峰值等长收缩力。"""
  scale: float = 200.0
  """Force scaling factor. / 肌肉力缩放比例因子。"""
  lmin: float = 0.5
  """Minimum normalized muscle length. / 最小归一化长度。"""
  lmax: float = 1.6
  """Maximum normalized muscle length. / 最大归一化长度。"""
  vmax: float = 1.5
  """Maximum normalized muscle shortening velocity. / 最大归一化肌肉收缩速度。"""
  fpmax: float = 1.3
  """Passive force at lmax. / 在最大长度 lmax 处的被动弹性力。"""
  fvmax: float = 1.2
  """Active force at -vmax. / 在最大拉伸速度 -vmax 处的主动收缩力。"""

  def __post_init__(self) -> None:
    """Validate configuration. / 校验传动类型约束。"""
    super().__post_init__()
    if self.transmission_type == TransmissionType.SITE:
      raise ValueError(
        "BuiltinMuscleActuatorCfg does not support SITE transmission. "
        "Use BuiltinMotorActuatorCfg for site transmission."
      )

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> BuiltinMuscleActuator:
    """Build BuiltinMuscleActuator instance. / 构建仿生肌肉执行器实例。"""
    return BuiltinMuscleActuator(self, entity, target_ids, target_names)


class BuiltinMuscleActuator(Actuator[BuiltinMuscleActuatorCfg]):
  """MuJoCo built-in muscle actuator.

  MuJoCo 原生仿生肌肉执行器运行时封装：
  受神经激励信号驱动，产生符合生物力学的拉伸力。
  """

  def __init__(
    self,
    cfg: BuiltinMuscleActuatorCfg,
    entity: Entity,
    target_ids: list[int],
    target_names: list[str],
  ) -> None:
    super().__init__(cfg, entity, target_ids, target_names)

  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    """Add <muscle> actuators to the entity's MjSpec. / 向 MjSpec 插入 muscle 执行器。"""
    for target_name in target_names:
      actuator = create_muscle_actuator(
        spec,
        target_name,
        length_range=self.cfg.length_range,
        gear=self.cfg.gear,
        timeconst=self.cfg.timeconst,
        tausmooth=self.cfg.tausmooth,
        range=self.cfg.range,
        force=self.cfg.force,
        scale=self.cfg.scale,
        lmin=self.cfg.lmin,
        lmax=self.cfg.lmax,
        vmax=self.cfg.vmax,
        fpmax=self.cfg.fpmax,
        fvmax=self.cfg.fvmax,
        transmission_type=self.cfg.transmission_type,
      )
      self._mjs_actuators.append(actuator)

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    """Pass effort/activation target directly. / 透传肌肉激励控制输入。"""
    return cmd.effort_target
