"""Electric actuator utilities.

电动执行机构与传动减速机构计算工具模块 (Electric Actuator Utilities)
------------------------------------------------------------------
提供伺服电机与行星/丝杠减速机构的动力学物理参数换算工具：
1. `reflected_inertia`: 单级减速箱电机转子折算转动惯量：$I_{reflected} = I_{rotor} \cdot N_{gear}^2$
2. `reflected_inertia_from_two_stage_planetary`: 两级行星减速箱级联折算惯量
3. `rpm_to_rad`: 每分钟转数 RPM 到弧度每秒 rad/s 的角速度转换：$\omega = \frac{2\pi \cdot \mathrm{rpm}}{60}$
4. `reflect_rotary_to_linear`: 旋转伺服电机经滚珠丝杠/齿轮齿条折算为直线关节的等效惯量、速度与推力限额
"""

import math
from dataclasses import dataclass
from typing import NamedTuple


@dataclass(frozen=True)
class ElectricActuator:
  """Electric actuator parameters.

  电动执行机构物理参数规格。
  """

  reflected_inertia: float
  """关节端等效折算转动惯量 [kg·m²]。"""
  velocity_limit: float
  """最大输出角速度限值 [rad/s]。"""
  effort_limit: float
  """最大峰值/持续输出力矩限值 [N·m]。"""


def reflected_inertia(
  rotor_inertia: float,
  gear_ratio: float,
) -> float:
  """Compute reflected inertia of a single-stage gearbox.

  计算单级减速器输出端的折算转动惯量：
  $$I_{out} = I_{rotor} \cdot N^2$$

  Args:
    rotor_inertia: 电机转子固有转动惯量 [kg·m²]。
    gear_ratio: 减速传动比 $N$ (减速为大于 1 的值)。

  Returns:
    输出端折算转动惯量 [kg·m²]。
  """
  return rotor_inertia * gear_ratio**2


def reflected_inertia_from_two_stage_planetary(
  rotor_inertia: tuple[float, float, float],
  gear_ratio: tuple[float, float, float],
) -> float:
  """Compute reflected inertia of a two-stage planetary gearbox.

  计算两级行星齿轮减速器的级联总折算转动惯量：
  $$I_{total} = I_1 (N_2 N_3)^2 + I_2 N_3^2 + I_3$$
  """
  assert gear_ratio[0] == 1
  r1 = rotor_inertia[0] * (gear_ratio[1] * gear_ratio[2]) ** 2
  r2 = rotor_inertia[1] * gear_ratio[2] ** 2
  r3 = rotor_inertia[2]
  return r1 + r2 + r3


def rpm_to_rad(rpm: float) -> float:
  """Convert revolutions per minute to radians per second.

  将每分钟转数 (RPM) 转换为角速度弧度每秒 (rad/s)：
  $$\omega = \frac{2\pi \cdot \mathrm{rpm}}{60}$$
  """
  return (rpm * 2 * math.pi) / 60


class LinearJointProperties(NamedTuple):
  """Linear joint properties reflected from a rotary actuator.

  由旋转电机折算到直线运动关节的等效物理属性。
  """

  armature: float  # kg (等效移动质量/电枢惯量)
  velocity_limit: float  # m/s (最大线速度)
  effort_limit: float  # N (最大直线推力)


def reflect_rotary_to_linear(
  armature_rotary: float,
  velocity_limit_rotary: float,
  effort_limit_rotary: float,
  transmission_ratio: float,
) -> LinearJointProperties:
  """Reflect rotary motor properties through a transmission to linear joint properties.

  将旋转电机物理属性通过传动丝杠/拉线机构转换为直线关节等效属性。
  基于能量守恒与功率等效原理：
  - 线性电枢等效质量: $m = I / r^2$
  - 线性极限速度: $v = r \cdot \omega$
  - 线性极限推力: $F = \tau / r$
  其中 $r$ 为传动位移比 [m/rad]。

  Converts motor specs from rotary coordinates (rad, rad/s, Nm) to equivalent linear
  properties (kg, m/s, N) for simulation. Uses energy and power equivalence:
    - Linear mass: m = I / r²
    - Linear velocity: v = r · ω
    - Linear force: F = τ / r
  where r is the transmission ratio [m/rad].

  Args:
    armature_rotary: Reflected inertia at motor output [kg⋅m²]. 电机输出端旋转折算惯量。
    velocity_limit_rotary: Maximum angular velocity [rad/s]. 电机最大旋转角速度。
    effort_limit_rotary: Maximum torque [Nm]. 电机最大输出力矩。
    transmission_ratio: Linear displacement per radian [m/rad]. 弧度线位移传动比 $r$。

  Returns:
    Linear joint properties (armature [kg], velocity_limit [m/s], effort_limit [N]).
  """
  armature_linear = armature_rotary / (transmission_ratio**2)
  velocity_limit_linear = velocity_limit_rotary * transmission_ratio
  effort_limit_linear = effort_limit_rotary / transmission_ratio

  return LinearJointProperties(
    armature_linear, velocity_limit_linear, effort_limit_linear
  )
