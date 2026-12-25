"""MjSpec utils.

MuJoCo 模型规约 MjSpec 编程式构建工具模块 (MjSpec Utilities)
-----------------------------------------------------------
基于 MuJoCo 3.0+ 原生 `MjSpec` C-API 打造的程序化机器人模型组装工具：
1. `auto_wrap_fixed_base_mocap`: 针对固定底座机械臂/结构件，自动用动捕刚体 (mocap body) 包裹基座，
   从而赋予其在多环境并行仿真中独立平移与重定向的能力。
2. 拓扑与关节检查:
   - `get_non_free_joints` / `get_free_joint`: 提取受驱动关节或浮动自由基座关节
   - `disable_collision`: 禁用特定几何体的碰撞检测矩阵
   - `is_joint_limited`: 判定关节是否包含软/硬角度物理限位
3. 执行器程序化创建器 (Actuator Creators):
   - `create_motor_actuator`: 创建直接力矩控制电机
   - `create_position_actuator`: 创建位置伺服执行器 (PD 控制器，注意 ctrllimited=False 允许设定点越出限位产生最大力矩)
   - `create_velocity_actuator`: 创建速度伺服执行器
   - `create_muscle_actuator`: 创建符合生理肌肉激活特性与力-长-速 (Force-Length-Velocity) 曲线的肌肉驱动器
"""

from typing import Callable

import mujoco
import numpy as np

from mjlab.actuator.actuator import TransmissionType

_TRANSMISSION_TYPE_MAP = {
  TransmissionType.JOINT: mujoco.mjtTrn.mjTRN_JOINT,
  TransmissionType.TENDON: mujoco.mjtTrn.mjTRN_TENDON,
  TransmissionType.SITE: mujoco.mjtTrn.mjTRN_SITE,
}


def auto_wrap_fixed_base_mocap(
  spec_fn: Callable[[], mujoco.MjSpec],
) -> Callable[[], mujoco.MjSpec]:
  """Wraps spec_fn to auto-wrap fixed-base entities in mocap.

  自动将固定基座实体包裹于 mocap 动捕刚体中，实现多环境并行仿真时的空间自由放置。

  This enables fixed-base entities to be positioned independently per environment.
  Returns original spec unchanged if entity is floating-base or already mocap.

  .. note::
    Mocap wrapping is automatic, but positioning only happens when you call a
    reset event (e.g., reset_root_state_uniform). Without a reset event, all
    fixed-base robots will remain at the world origin.

  See FAQ: "Why are my fixed-base robots all stacked at the origin?"
  """

  def wrapper() -> mujoco.MjSpec:
    original_spec = spec_fn()

    # Check if entity has freejoint (floating-base).
    # 若存在自由关节，说明本身即为浮动基座，无需包裹
    free_joint = get_free_joint(original_spec)
    if free_joint is not None:
      return original_spec  # Floating-base, no wrapping needed.

    # Check if root body is already mocap.
    # 若根刚体已是 mocap，直接返回
    root_body = original_spec.bodies[1] if len(original_spec.bodies) > 1 else None
    if root_body and root_body.mocap:
      return original_spec  # Already mocap, no wrapping needed.

    # Extract and delete keyframes before attach (they transfer but we need
    # them on the wrapper spec, not nested in the attached spec).
    keyframes = [
      (np.array(k.qpos), np.array(k.ctrl), k.name) for k in original_spec.keys
    ]
    for k in list(original_spec.keys):
      original_spec.delete(k)

    # Wrap in mocap body. (创建 mocap_base 刚体并挂载原 spec)
    wrapper_spec = mujoco.MjSpec()
    mocap_body = wrapper_spec.worldbody.add_body(name="mocap_base", mocap=True)
    frame = mocap_body.add_frame()
    wrapper_spec.attach(child=original_spec, prefix="", frame=frame)

    # Re-add keyframes to wrapper spec.
    for qpos, ctrl, name in keyframes:
      wrapper_spec.add_key(name=name, qpos=qpos.tolist(), ctrl=ctrl.tolist())

    return wrapper_spec

  return wrapper


def get_non_free_joints(spec: mujoco.MjSpec) -> tuple[mujoco.MjsJoint, ...]:
  """Returns all joints except the free joint.

  提取除 freejoint 之外的所有受驱动关节。
  """
  joints: list[mujoco.MjsJoint] = []
  for jnt in spec.joints:
    if jnt.type == mujoco.mjtJoint.mjJNT_FREE:
      continue
    joints.append(jnt)
  return tuple(joints)


def get_free_joint(spec: mujoco.MjSpec) -> mujoco.MjsJoint | None:
  """Returns the free joint. None if no free joint exists.

  查询并返回根部的 freejoint 自由关节（若无则返回 None）。
  """
  joint: mujoco.MjsJoint | None = None
  for jnt in spec.joints:
    if jnt.type == mujoco.mjtJoint.mjJNT_FREE:
      joint = jnt
      break
  return joint


def disable_collision(geom: mujoco.MjsGeom) -> None:
  """Disables collision for a geom. 禁用指定几何体的碰撞响应。"""
  geom.contype = 0
  geom.conaffinity = 0


def is_joint_limited(jnt: mujoco.MjsJoint) -> bool:
  """Returns True if a joint is limited. 检查关节是否具有运动角度限位。"""
  match jnt.limited:
    case mujoco.mjtLimited.mjLIMITED_TRUE:
      return True
    case mujoco.mjtLimited.mjLIMITED_AUTO:
      return jnt.range[0] < jnt.range[1]
    case _:
      return False


def create_motor_actuator(
  spec: mujoco.MjSpec,
  joint_name: str,
  *,
  effort_limit: float,
  gear: float = 1.0,
  armature: float = 0.0,
  frictionloss: float = 0.0,
  transmission_type: TransmissionType = TransmissionType.JOINT,
) -> mujoco.MjsActuator:
  """Create a <motor> actuator.

  创建直接力矩控制执行器。
  """
  actuator = spec.add_actuator(name=joint_name, target=joint_name)

  actuator.trntype = _TRANSMISSION_TYPE_MAP[transmission_type]
  actuator.dyntype = mujoco.mjtDyn.mjDYN_NONE
  actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
  actuator.biastype = mujoco.mjtBias.mjBIAS_NONE

  actuator.gear[0] = gear
  # Technically redundant to set both but being explicit here.
  actuator.forcelimited = True
  actuator.forcerange[:] = np.array([-effort_limit, effort_limit])
  actuator.ctrllimited = True
  actuator.ctrlrange[:] = np.array([-effort_limit, effort_limit])

  # Set armature and frictionloss.
  if transmission_type == TransmissionType.JOINT:
    spec.joint(joint_name).armature = armature
    spec.joint(joint_name).frictionloss = frictionloss
  elif transmission_type == TransmissionType.TENDON:
    spec.tendon(joint_name).armature = armature
    spec.tendon(joint_name).frictionloss = frictionloss

  return actuator


def create_position_actuator(
  spec: mujoco.MjSpec,
  joint_name: str,
  *,
  stiffness: float,
  damping: float,
  effort_limit: float | None = None,
  armature: float = 0.0,
  frictionloss: float = 0.0,
  transmission_type: TransmissionType = TransmissionType.JOINT,
) -> mujoco.MjsActuator:
  """Creates a <position> actuator.

  创建位置伺服执行器 (PD 控制器)。

  An important note about this actuator is that we set `ctrllimited` to False. This is
  because we want to allow the policy to output setpoints that are outside the kinematic
  limits of the joint.
  """
  actuator = spec.add_actuator(name=joint_name, target=joint_name)

  actuator.trntype = _TRANSMISSION_TYPE_MAP[transmission_type]
  actuator.dyntype = mujoco.mjtDyn.mjDYN_NONE
  actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
  actuator.biastype = mujoco.mjtBias.mjBIAS_AFFINE

  # Set stiffness and damping.
  actuator.gainprm[0] = stiffness
  actuator.biasprm[1] = -stiffness
  actuator.biasprm[2] = -damping

  # Position actuators must allow setpoints beyond joint limits.
  # Since force = stiffness * (ctrl - pos), clamping ctrl to the joint range would
  # produce zero force when the joint is at its limit. Force is still bounded by
  # forcerange below. Both lines are needed: ctrllimited=False is the primary guard,
  # and inheritrange=0 prevents MuJoCo from resolving the default ctrllimited=AUTO back
  # to True when a joint range exists.
  actuator.inheritrange = 0.0
  actuator.ctrllimited = False
  if effort_limit is not None:
    actuator.forcelimited = True
    actuator.forcerange[:] = np.array([-effort_limit, effort_limit])

    # Informational ctrlrange (not enforced since ctrllimited=False).
    # Assuming zero velocity, force = stiffness * (ctrl - pos). Solving for the ctrl
    # that saturates force at the worst-case position gives:
    #   ctrl_max = joint_high + effort_limit / stiffness
    #   ctrl_min = joint_low  - effort_limit / stiffness
    # Beyond this range, force is always clamped regardless of position.
    if transmission_type == TransmissionType.JOINT:
      target_range = spec.joint(joint_name).range
    elif transmission_type == TransmissionType.TENDON:
      target_range = spec.tendon(joint_name).range
    else:
      target_range = (0.0, 0.0)
    delta = effort_limit / stiffness
    actuator.ctrlrange[:] = np.array([target_range[0] - delta, target_range[1] + delta])
  else:
    actuator.forcelimited = False
    # No forcerange needed.

  # Set armature and frictionloss.
  if transmission_type == TransmissionType.JOINT:
    spec.joint(joint_name).armature = armature
    spec.joint(joint_name).frictionloss = frictionloss
  elif transmission_type == TransmissionType.TENDON:
    spec.tendon(joint_name).armature = armature
    spec.tendon(joint_name).frictionloss = frictionloss

  return actuator


def create_velocity_actuator(
  spec: mujoco.MjSpec,
  joint_name: str,
  *,
  damping: float,
  effort_limit: float | None = None,
  armature: float = 0.0,
  frictionloss: float = 0.0,
  inheritrange: float = 1.0,
  transmission_type: TransmissionType = TransmissionType.JOINT,
) -> mujoco.MjsActuator:
  """Creates a <velocity> actuator.

  创建速度伺服执行器。
  """
  actuator = spec.add_actuator(name=joint_name, target=joint_name)

  actuator.trntype = _TRANSMISSION_TYPE_MAP[transmission_type]
  actuator.dyntype = mujoco.mjtDyn.mjDYN_NONE
  actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
  actuator.biastype = mujoco.mjtBias.mjBIAS_AFFINE

  actuator.inheritrange = inheritrange
  actuator.ctrllimited = True  # Technically redundant but being explicit.
  actuator.gainprm[0] = damping
  actuator.biasprm[2] = -damping

  if effort_limit is not None:
    # Will this throw an error with autolimits=True?
    actuator.forcelimited = True
    actuator.forcerange[:] = np.array([-effort_limit, effort_limit])
  else:
    actuator.forcelimited = False

  if transmission_type == TransmissionType.JOINT:
    spec.joint(joint_name).armature = armature
    spec.joint(joint_name).frictionloss = frictionloss
  elif transmission_type == TransmissionType.TENDON:
    spec.tendon(joint_name).armature = armature
    spec.tendon(joint_name).frictionloss = frictionloss

  return actuator


def create_muscle_actuator(
  spec: mujoco.MjSpec,
  target_name: str,
  *,
  length_range: tuple[float, float] = (0.0, 0.0),
  gear: float = 1.0,
  timeconst: tuple[float, float] = (0.01, 0.04),
  tausmooth: float = 0.0,
  range: tuple[float, float] = (0.75, 1.05),
  force: float = -1.0,
  scale: float = 200.0,
  lmin: float = 0.5,
  lmax: float = 1.6,
  vmax: float = 1.5,
  fpmax: float = 1.3,
  fvmax: float = 1.2,
  transmission_type: TransmissionType = TransmissionType.TENDON,
) -> mujoco.MjsActuator:
  """Create a MuJoCo <muscle> actuator with muscle dynamics.

  创建符合 Hill 生理肌肉动力学的执行机构。

  Muscles use special activation dynamics and force-length-velocity curves.
  They can actuate tendons or joints.
  """
  actuator = spec.add_actuator(name=target_name, target=target_name)

  if transmission_type not in [TransmissionType.JOINT, TransmissionType.TENDON]:
    raise ValueError("Muscle actuators only support JOINT and TENDON transmissions.")
  actuator.trntype = _TRANSMISSION_TYPE_MAP[transmission_type]
  actuator.dyntype = mujoco.mjtDyn.mjDYN_MUSCLE
  actuator.gaintype = mujoco.mjtGain.mjGAIN_MUSCLE
  actuator.biastype = mujoco.mjtBias.mjBIAS_MUSCLE

  actuator.gear[0] = gear
  actuator.dynprm[0:3] = np.array([*timeconst, tausmooth])
  actuator.gainprm[0:9] = np.array(
    [*range, force, scale, lmin, lmax, vmax, fpmax, fvmax]
  )
  actuator.biasprm[:] = actuator.gainprm[:]
  actuator.lengthrange[0:2] = length_range

  # TODO(kevin): Double check this.
  actuator.ctrllimited = True
  actuator.ctrlrange[:] = np.array([0.0, 1.0])

  return actuator
