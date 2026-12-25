"""Actuator implementations for mjlab robotics simulation.

机器人关节执行器动力学与电机控制模块：
- ``Actuator`` / ``ActuatorCfg`` / ``ActuatorCmd``: 抽象执行器接口、参数配置与控制指令容器；
- ``IdealPdActuator`` / ``IdealPdActuatorCfg``: 理想比例-微分 (PD) 阻抗控制器；
- ``DcMotorActuator`` / ``DcMotorActuatorCfg``: 直流无刷有刷电机动力学模型（反电动势、力矩-速度饱和曲线）；
- ``DelayedActuator`` / ``DelayedActuatorCfg``: 通信/硬件时滞执行器包装器；
- ``LearnedMlpActuator`` / ``LearnedMlpActuatorCfg``: 基于神经网络 (MLP) 学习的 Sim2Real 执行器残差模型；
- ``Builtin*Actuator`` / ``Xml*Actuator``: 原生 MuJoCo 内置电动机、肌肉、位置与速度执行器封装。
"""

from mjlab.actuator.actuator import Actuator as Actuator
from mjlab.actuator.actuator import ActuatorCfg as ActuatorCfg
from mjlab.actuator.actuator import ActuatorCmd as ActuatorCmd
from mjlab.actuator.builtin_actuator import (
  BuiltinMotorActuator as BuiltinMotorActuator,
)
from mjlab.actuator.builtin_actuator import (
  BuiltinMotorActuatorCfg as BuiltinMotorActuatorCfg,
)
from mjlab.actuator.builtin_actuator import (
  BuiltinMuscleActuator as BuiltinMuscleActuator,
)
from mjlab.actuator.builtin_actuator import (
  BuiltinMuscleActuatorCfg as BuiltinMuscleActuatorCfg,
)
from mjlab.actuator.builtin_actuator import (
  BuiltinPositionActuator as BuiltinPositionActuator,
)
from mjlab.actuator.builtin_actuator import (
  BuiltinPositionActuatorCfg as BuiltinPositionActuatorCfg,
)
from mjlab.actuator.builtin_actuator import (
  BuiltinVelocityActuator as BuiltinVelocityActuator,
)
from mjlab.actuator.builtin_actuator import (
  BuiltinVelocityActuatorCfg as BuiltinVelocityActuatorCfg,
)
from mjlab.actuator.builtin_group import BuiltinActuatorGroup as BuiltinActuatorGroup
from mjlab.actuator.dc_actuator import DcMotorActuator as DcMotorActuator
from mjlab.actuator.dc_actuator import DcMotorActuatorCfg as DcMotorActuatorCfg
from mjlab.actuator.delayed_actuator import DelayedActuator as DelayedActuator
from mjlab.actuator.delayed_actuator import DelayedActuatorCfg as DelayedActuatorCfg
from mjlab.actuator.learned_actuator import LearnedMlpActuator as LearnedMlpActuator
from mjlab.actuator.learned_actuator import (
  LearnedMlpActuatorCfg as LearnedMlpActuatorCfg,
)
from mjlab.actuator.pd_actuator import IdealPdActuator as IdealPdActuator
from mjlab.actuator.pd_actuator import IdealPdActuatorCfg as IdealPdActuatorCfg
from mjlab.actuator.xml_actuator import XmlMotorActuator as XmlMotorActuator
from mjlab.actuator.xml_actuator import XmlMotorActuatorCfg as XmlMotorActuatorCfg
from mjlab.actuator.xml_actuator import XmlMuscleActuator as XmlMuscleActuator
from mjlab.actuator.xml_actuator import XmlMuscleActuatorCfg as XmlMuscleActuatorCfg
from mjlab.actuator.xml_actuator import XmlPositionActuator as XmlPositionActuator
from mjlab.actuator.xml_actuator import XmlPositionActuatorCfg as XmlPositionActuatorCfg
from mjlab.actuator.xml_actuator import XmlVelocityActuator as XmlVelocityActuator
from mjlab.actuator.xml_actuator import XmlVelocityActuatorCfg as XmlVelocityActuatorCfg
