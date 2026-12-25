"""Unitree G1 humanoid robot constants, actuator dynamics, and configurations.
Unitree G1 人形机器人常量定义、执行器动力学参数建模与仿真构型。

本模块包含：
1. MJCF 模型与网格资源路径绑定 (标准版 g1.xml、带双目相机位姿的 g1_n3_v5.xml / g1_n3_v15.xml 以及真机对齐版 g1_v5.xml)。
2. 两级行星减速器电机反射转动惯量 (Reflected Inertia) 动力学建模：
   $I_{\text{reflected}} = \sum I_i \cdot G_i^2$
3. 基于期望固有频率 $\omega_n = 2\pi f_n$ ($f_n=10\,\text{Hz}$) 与阻尼比 $\zeta=2.0$ 的二阶临界/过阻尼 PD 刚度阻尼解析推导：
   $K_p = I_{\text{reflected}} \cdot \omega_n^2,\quad K_d = 2\zeta I_{\text{reflected}}\omega_n$
4. 动作空间物理缩放比例计算：
   $\Delta q = 0.25 \cdot \frac{\tau_{\max}}{K_p}$
5. 各硬件版本 (Standard, V5, V15 / mode_15) 关节执行器配置、碰撞几何体分组与初始姿态关键帧。
"""

import os as _os
from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.actuator import (
  ElectricActuator,
  reflected_inertia_from_two_stage_planetary,
)
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
# MJCF 模型定义与网格纹理资源加载。
##

G1_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "unitree_g1" / "xmls" / "g1.xml"
)
assert G1_XML.exists()

G1_N3_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "unitree_g1" / "xmls" / "g1_n3_v5.xml"
)
assert G1_N3_XML.exists()

G1_V5_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "unitree_g1" / "xmls" / "g1_v5.xml"
)
assert G1_V5_XML.exists()

G1_N3_V15_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "unitree_g1" / "xmls" / "g1_n3_v15.xml"
)
assert G1_N3_V15_XML.exists()


def get_assets(meshdir: str) -> dict[str, bytes]:
  """Load visual and collision binary mesh assets for the G1 humanoid.
  加载 G1 人形机器人的视觉与碰撞三维二进制网格资源 (STL)。

  Args:
    meshdir: Relative mesh directory defined in MJCF compiler section.
      MJCF 编译器配置段中定义的相对网格目录。

  Returns:
    Dictionary mapping relative asset paths to raw bytes.
    映射网格相对路径至文件二进制字节流的字典。
  """
  assets: dict[str, bytes] = {}
  update_assets(assets, G1_XML.parent / "assets", meshdir)
  return assets


def get_spec() -> mujoco.MjSpec:
  """Build MuJoCo MjSpec for the standard G1 humanoid.
  构建标准版 Unitree G1 机器人的 MuJoCo MjSpec 模型规格。
  """
  spec = mujoco.MjSpec.from_file(str(G1_XML))
  spec.assets = get_assets(spec.meshdir)
  return spec


def get_n3_spec() -> mujoco.MjSpec:
  """Build MuJoCo MjSpec for G1-N3 (with torso camera sites).
  构建 G1-N3 机器人模型规格 (包含躯干左/右双目相机挂载点)。
  """
  spec = mujoco.MjSpec.from_file(str(G1_N3_XML))
  spec.assets = get_assets(spec.meshdir)
  return spec


def get_v5_spec() -> mujoco.MjSpec:
  """Build MuJoCo MjSpec for G1-V5 (aligned with official 29DoF URDF).
  构建 G1-V5 机器人模型规格 (完全对齐官方 29 自由度真机 URDF 惯量)。
  """
  spec = mujoco.MjSpec.from_file(str(G1_V5_XML))
  spec.assets = get_assets(spec.meshdir)
  return spec


def get_n3_v15_spec() -> mujoco.MjSpec:
  """Build MuJoCo MjSpec for G1-N3-V15 (mode_15 with 5010 wrist and high-torque hip).
  构建 G1-N3-V15 机器人模型规格 (mode_15 构型，配备 5010 腕部和 139Nm 髋关节电机)。
  """
  spec = mujoco.MjSpec.from_file(str(G1_N3_V15_XML))
  spec.assets = get_assets(spec.meshdir)
  return spec


##
# Actuator config: Motor specs & planetary transmission reflected inertia.
# 执行器配置：电机物理参数与两级行星减速器反射转动惯量。
##

# Motor specs (from Unitree official datasheet).
# Unitree 5020 电机物理规格 (肘、肩、腕翻滚)。
ROTOR_INERTIAS_5020 = (
  0.139e-4,
  0.017e-4,
  0.169e-4,
)
GEARS_5020 = (
  1,
  1 + (46 / 18),
  1 + (56 / 16),
)
ARMATURE_5020 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_5020, GEARS_5020
)

# Unitree 7520_14 电机规格 (髋航向、腰航向；14 齿减速比)。
ROTOR_INERTIAS_7520_14 = (
  0.489e-4,
  0.098e-4,
  0.533e-4,
)
GEARS_7520_14 = (
  1,
  4.5,
  1 + (48 / 22),
)
ARMATURE_7520_14 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_7520_14, GEARS_7520_14
)

# Unitree 7520_22 电机规格 (髋俯仰、髋翻滚、膝关节；22 齿高减速比)。
ROTOR_INERTIAS_7520_22 = (
  0.489e-4,
  0.109e-4,
  0.738e-4,
)
GEARS_7520_22 = (
  1,
  4.5,
  5,
)
ARMATURE_7520_22 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_7520_22, GEARS_7520_22
)

# Unitree 4010/5010 小功率电机规格 (腕部俯仰、腕部航向)。
ROTOR_INERTIAS_4010 = (
  0.068e-4,
  0.0,
  0.0,
)
GEARS_4010 = (
  1,
  5,
  5,
)
ARMATURE_4010 = reflected_inertia_from_two_stage_planetary(
  ROTOR_INERTIAS_4010, GEARS_4010
)

# Electric actuator models encapsulating reflected inertia, velocity, and effort limits.
# 封装反射转子惯量、角速度上限与峰值力矩限幅的电机模型对象。
ACTUATOR_5020 = ElectricActuator(
  reflected_inertia=ARMATURE_5020,
  velocity_limit=37.0,
  effort_limit=25.0,
)
ACTUATOR_7520_14 = ElectricActuator(
  reflected_inertia=ARMATURE_7520_14,
  velocity_limit=32.0,
  effort_limit=88.0,
)
ACTUATOR_7520_22 = ElectricActuator(
  reflected_inertia=ARMATURE_7520_22,
  velocity_limit=20.0,
  effort_limit=139.0,
)
# V5 real-machine aligned wrist effort limit uses +/-5 Nm in XML.
# Reflected inertia is approximated with the previous 4010 estimate until a
# dedicated identification model is added.
# V5 真机对齐腕部力矩限幅设为 5 Nm，反射惯量由 4010 模型近似。
ACTUATOR_5010 = ElectricActuator(
  reflected_inertia=ARMATURE_4010,
  velocity_limit=27.0,
  effort_limit=5.0,
)
# Backward-compatible alias name kept for existing imports/tests.
# 兼容旧代码与单元测试的别名。
ACTUATOR_4010 = ACTUATOR_5010

# Natural frequency and damping ratio for PD gain calculation:
# omega_n = 2 * pi * 10 Hz, zeta = 2.0 (overdamped for robust tracking).
# 期望系统固有频率与阻尼比：omega_n = 2 * pi * 10 Hz，zeta = 2.0 (过阻尼平稳响应)。
NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10Hz
DAMPING_RATIO = 2.0

# Stiffness (Kp = J_refl * omega_n^2).
# 比例刚度系数：Kp = J_refl * omega_n^2。
STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_5010 = ARMATURE_4010 * NATURAL_FREQ**2
STIFFNESS_4010 = STIFFNESS_5010

# Damping (Kd = 2 * zeta * J_refl * omega_n).
# 微分阻尼系数：Kd = 2 * zeta * J_refl * omega_n。
DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_5010 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ
DAMPING_4010 = DAMPING_5010

# Built-in position actuator configurations mapping joint regex to gains.
# 内置位置执行器配置：正则匹配关节名称并注入刚度、阻尼及电枢转动惯量。
G1_ACTUATOR_5020 = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_elbow_joint",
    ".*_shoulder_pitch_joint",
    ".*_shoulder_roll_joint",
    ".*_shoulder_yaw_joint",
    ".*_wrist_roll_joint",
  ),
  stiffness=STIFFNESS_5020,
  damping=DAMPING_5020,
  effort_limit=ACTUATOR_5020.effort_limit,
  armature=ACTUATOR_5020.reflected_inertia,
)
G1_ACTUATOR_7520_14 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_yaw_joint", "waist_yaw_joint"),
  stiffness=STIFFNESS_7520_14,
  damping=DAMPING_7520_14,
  effort_limit=ACTUATOR_7520_14.effort_limit,
  armature=ACTUATOR_7520_14.reflected_inertia,
)
G1_ACTUATOR_7520_22_HIP_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_pitch_joint",),
  stiffness=STIFFNESS_7520_22,
  damping=DAMPING_7520_22,
  effort_limit=ACTUATOR_7520_14.effort_limit,
  armature=ACTUATOR_7520_22.reflected_inertia,
)
G1_ACTUATOR_7520_22 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_roll_joint", ".*_knee_joint"),
  stiffness=STIFFNESS_7520_22,
  damping=DAMPING_7520_22,
  effort_limit=ACTUATOR_7520_22.effort_limit,
  armature=ACTUATOR_7520_22.reflected_inertia,
)
G1_ACTUATOR_5010 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_wrist_pitch_joint", ".*_wrist_yaw_joint"),
  stiffness=STIFFNESS_5010,
  damping=DAMPING_5010,
  effort_limit=ACTUATOR_5010.effort_limit,
  armature=ACTUATOR_5010.reflected_inertia,
)
# Backward-compatible alias name kept for existing imports/tests.
G1_ACTUATOR_4010 = G1_ACTUATOR_5010

# Waist pitch/roll and ankles are 4-bar linkages with 2 5020 actuators.
# Due to the parallel linkage, the effective armature at the ankle and waist joints
# is configuration dependent. Since the exact geometry of the linkage is unknown, we
# assume a nominal 1:1 gear ratio. Under this assumption, the joint armature in the
# nominal configuration is approximated as the sum of the 2 actuators' armatures.
# 腰部俯仰/翻滚和脚踝为双 5020 电机驱动的四连杆并联机构，等效刚度与阻尼近似为单电机的 2 倍。
G1_ACTUATOR_WAIST = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_pitch_joint", "waist_roll_joint"),
  stiffness=STIFFNESS_5020 * 2,
  damping=DAMPING_5020 * 2,
  effort_limit=ACTUATOR_5020.effort_limit * 2,
  armature=ACTUATOR_5020.reflected_inertia * 2,
)
G1_ACTUATOR_ANKLE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_pitch_joint", ".*_ankle_roll_joint"),
  stiffness=STIFFNESS_5020 * 2,
  damping=DAMPING_5020 * 2,
  effort_limit=ACTUATOR_5020.effort_limit * 2,
  armature=ACTUATOR_5020.reflected_inertia * 2,
)

##
# Keyframe config: Default nominal standing and crouching poses.
# 关键帧配置：默认直立标称位姿与屈膝微蹲初始位姿。
##

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, 0.8),
  joint_pos={
    ".*_hip_pitch_joint": -0.1,
    ".*_knee_joint": 0.3,
    ".*_ankle_pitch_joint": -0.2,
    ".*_shoulder_pitch_joint": 0.35,
    ".*_elbow_joint": 0.87,
    "left_shoulder_roll_joint": 0.18,
    "right_shoulder_roll_joint": -0.18,
  },
  joint_vel={".*": 0.0},
)

KNEES_BENT_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, 0.76),
  joint_pos={
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
# 碰撞矩阵与接触维度配置。
##

# This enables all collisions, including self collisions.
# Self-collisions are given condim=1 while foot collisions are given condim=3.
# 全碰撞模式 (包含自碰撞)：足部接触开启 3 维摩擦锥接触 (condim=3)，其余开启一维法向排斥 (condim=1)。
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  condim={r"^(left|right)_foot[1-7]_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot[1-7]_collision$": 1},
  friction={r"^(left|right)_foot[1-7]_collision$": (0.6,)},
)

# Full collision without self-collisions (contype=0, conaffinity=1).
# 排除自碰撞的完整碰撞配置 (仅与外部地面或环境障碍物产生碰撞接触)。
FULL_COLLISION_WITHOUT_SELF = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=0,
  conaffinity=1,
  condim={r"^(left|right)_foot[1-7]_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot[1-7]_collision$": 1},
  friction={r"^(left|right)_foot[1-7]_collision$": (0.6,)},
)

# This disables all collisions except the feet.
# Feet get condim=3, all other geoms are disabled.
# 仅足部碰撞模式：禁用所有躯干与四肢碰撞，仅保留双足与地面的三维摩擦接触 (condim=3)。
FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(r"^(left|right)_foot[1-7]_collision$",),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.6,),
)

##
# Final config: Articulation & Robot Entity configurations.
# 综合构型：关节拓扑信息与机器人实体配置工厂。
##

G1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    G1_ACTUATOR_5020,
    G1_ACTUATOR_7520_14,
    G1_ACTUATOR_7520_22_HIP_PITCH,
    G1_ACTUATOR_7520_22,
    G1_ACTUATOR_5010,
    G1_ACTUATOR_WAIST,
    G1_ACTUATOR_ANKLE,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_g1_robot_cfg() -> EntityCfg:
  """Get a fresh standard G1 robot configuration instance.
  获取标准版 G1 机器人实体配置的新实例。

  Returns:
    Fresh EntityCfg instance initialized with KNEES_BENT_KEYFRAME.
    以屈膝微蹲姿态为初始状态的全新 EntityCfg 实例。
  """
  return EntityCfg(
    init_state=KNEES_BENT_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=G1_ARTICULATION,
  )


def get_g1_n3_robot_cfg() -> EntityCfg:
  """Get a fresh G1-N3 robot configuration instance.
  获取 G1-N3 机器人实体配置的新实例。

  Uses g1_n3_v5.xml which has left/right camera sites on the torso_link
  (above shoulder joints, below head, avoids arm occlusion during walking).
  使用在 torso_link 挂载左/右相机位姿站点的 g1_n3_v5.xml 模型，避免行走摆臂遮挡视野。
  """
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_n3_spec,
    articulation=G1_ARTICULATION,
  )


def get_g1_n3_v5_robot_cfg() -> EntityCfg:
  """Get a fresh G1-N3 v5 robot configuration instance.
  获取 G1-N3 v5 (真机对齐腕部惯量与 7520_14 髋俯仰) 机器人配置实例。

  Uses g1_n3_v5.xml with corrected wrist inertial parameters and hip_pitch
  assigned to the 7520_14 motor group matching the official URDF. Retains
  left/right camera sites on torso_link required by obstacle_avoidance tasks.
  """
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_n3_spec,
    articulation=G1_V5_ARTICULATION,
  )


##
# V5 real-machine aligned configuration.
# V5 真机对齐配置：
# 1. 髋俯仰关节匹配官方 g1_29dof_rev_1_0 URDF 的 7520_14 电机 (88 Nm, 32 rad/s)。
# 2. 修正腕部惯性张量与碰撞几何体。
##

G1_ACTUATOR_7520_14_V5 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_pitch_joint", ".*_hip_yaw_joint", "waist_yaw_joint"),
  stiffness=STIFFNESS_7520_14,
  damping=DAMPING_7520_14,
  effort_limit=ACTUATOR_7520_14.effort_limit,
  armature=ACTUATOR_7520_14.reflected_inertia,
)

G1_V5_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    G1_ACTUATOR_5020,
    G1_ACTUATOR_7520_14_V5,
    G1_ACTUATOR_7520_22,
    G1_ACTUATOR_5010,
    G1_ACTUATOR_WAIST,
    G1_ACTUATOR_ANKLE,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_g1_v5_robot_cfg() -> EntityCfg:
  """Get a fresh G1-V5 robot configuration aligned with the real machine.
  获取对齐实物真机参数的 G1-V5 机器人实体配置实例。
  """
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_v5_spec,
    articulation=G1_V5_ARTICULATION,
  )


# Compute action scales for V5: delta_q = 0.25 * effort_limit / stiffness.
# 计算 V5 版本的动作缩放字典：delta_q = 0.25 * effort_limit / stiffness。
G1_V5_ACTION_SCALE: dict[str, float] = {}
for _a in G1_V5_ARTICULATION.actuators:
  assert isinstance(_a, BuiltinPositionActuatorCfg)
  _e = _a.effort_limit
  _s = _a.stiffness
  _names = _a.target_names_expr
  assert _e is not None
  for _n in _names:
    G1_V5_ACTION_SCALE[_n] = 0.25 * _e / _s


##
# V15 (mode_15) configuration.
# V15 (mode_15) 构型：
# 1. 髋俯仰关节使用 7520_22 电机 (峰值力矩 139 Nm, 角速度 20 rad/s)。
# 2. 腕部俯仰/航向使用全新 5010 电机 (峰值力矩 13.4 Nm)。
# 3. 采用带全新 5010 网格与惯量的 g1_n3_v15.xml 模型。
##

ACTUATOR_5010_V15 = ElectricActuator(
  reflected_inertia=ARMATURE_4010,
  velocity_limit=27.0,
  effort_limit=13.4,
)

STIFFNESS_5010_V15 = ARMATURE_4010 * NATURAL_FREQ**2
DAMPING_5010_V15 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ

G1_ACTUATOR_5010_V15 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_wrist_pitch_joint", ".*_wrist_yaw_joint"),
  stiffness=STIFFNESS_5010_V15,
  damping=DAMPING_5010_V15,
  effort_limit=ACTUATOR_5010_V15.effort_limit,
  armature=ACTUATOR_5010_V15.reflected_inertia,
)

# hip_pitch in mode_15 uses 7520_22 motor with full effort (139 Nm).
# mode_15 下髋俯仰关节采用 7520_22 电机，提供高达 139 Nm 的驱动力矩。
G1_ACTUATOR_7520_22_HIP_PITCH_V15 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_pitch_joint",),
  stiffness=STIFFNESS_7520_22,
  damping=DAMPING_7520_22,
  effort_limit=ACTUATOR_7520_22.effort_limit,
  armature=ACTUATOR_7520_22.reflected_inertia,
)

G1_ACTUATOR_7520_14_V15 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_yaw_joint", "waist_yaw_joint"),
  stiffness=STIFFNESS_7520_14,
  damping=DAMPING_7520_14,
  effort_limit=ACTUATOR_7520_14.effort_limit,
  armature=ACTUATOR_7520_14.reflected_inertia,
)

G1_V15_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    G1_ACTUATOR_5020,
    G1_ACTUATOR_7520_14_V15,
    G1_ACTUATOR_7520_22_HIP_PITCH_V15,
    G1_ACTUATOR_7520_22,
    G1_ACTUATOR_5010_V15,
    G1_ACTUATOR_WAIST,
    G1_ACTUATOR_ANKLE,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_g1_n3_v15_robot_cfg() -> EntityCfg:
  """Get a fresh G1-N3 v15 (mode_15) robot configuration instance.
  获取 G1-N3 v15 (mode_15 高扭矩版) 机器人配置实例。

  Uses g1_n3_v15.xml with hip_pitch assigned to the full 7520_22 motor
  group (effort=139 Nm) and 5010(new) wrist motors (effort=13.4 Nm).
  Retains left/right camera sites on torso_link for obstacle avoidance.
  """
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_n3_v15_spec,
    articulation=G1_V15_ARTICULATION,
  )


# Compute action scales for V15.
# 计算 V15 版本的动作缩放字典。
G1_V15_ACTION_SCALE: dict[str, float] = {}
for _a15 in G1_V15_ARTICULATION.actuators:
  assert isinstance(_a15, BuiltinPositionActuatorCfg)
  _e15 = _a15.effort_limit
  _s15 = _a15.stiffness
  _names15 = _a15.target_names_expr
  assert _e15 is not None
  for _n15 in _names15:
    G1_V15_ACTION_SCALE[_n15] = 0.25 * _e15 / _s15


# Compute default standard G1 action scales.
# 计算标准版 G1 的默认动作缩放字典。
G1_ACTION_SCALE: dict[str, float] = {}
for a in G1_ARTICULATION.actuators:
  assert isinstance(a, BuiltinPositionActuatorCfg)
  e = a.effort_limit
  s = a.stiffness
  names = a.target_names_expr
  assert e is not None
  for n in names:
    G1_ACTION_SCALE[n] = 0.25 * e / s


##
# Version switching: Controlled by G1_ROBOT_VERSION environment variable.
# 硬件版本动态切换：通过环境变量 G1_ROBOT_VERSION ("v5" 或 "v15") 进行全局统一控制。
##

G1_ROBOT_VERSION: str = _os.environ.get("G1_ROBOT_VERSION", "v15")

_VALID_VERSIONS = ("v5", "v15")
if G1_ROBOT_VERSION not in _VALID_VERSIONS:
  raise ValueError(
    f"Invalid G1_ROBOT_VERSION={G1_ROBOT_VERSION!r}, expected one of {_VALID_VERSIONS}"
  )


def get_active_g1_n3_robot_cfg() -> EntityCfg:
  """Get robot config for the active G1 version (v5 or v15).
  根据当前环境变量 G1_ROBOT_VERSION 动态获取激活的 G1-N3 机器人实体配置。
  """
  if G1_ROBOT_VERSION == "v15":
    return get_g1_n3_v15_robot_cfg()
  return get_g1_n3_v5_robot_cfg()


def get_active_g1_action_scale() -> dict[str, float]:
  """Get action scale dict for the active G1 version (v5 or v15).
  根据当前环境变量获取激活的 G1 动作空间缩放比例字典。
  """
  if G1_ROBOT_VERSION == "v15":
    return G1_V15_ACTION_SCALE
  return G1_V5_ACTION_SCALE


def get_active_g1_articulation() -> EntityArticulationInfoCfg:
  """Get articulation config for the active G1 version (v5 or v15).
  根据当前环境变量获取激活的 G1 关节与执行器拓扑配置。
  """
  if G1_ROBOT_VERSION == "v15":
    return G1_V15_ARTICULATION
  return G1_V5_ARTICULATION


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_g1_robot_cfg())

  viewer.launch(robot.spec.compile())
