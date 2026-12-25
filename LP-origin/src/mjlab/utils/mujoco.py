"""MuJoCo model and joint introspection utilities.

MuJoCo 模型与关节特征内省工具模块 (MuJoCo Utilities)
---------------------------------------------------
提供对 MuJoCo 底层执行器类型与关节拓扑维度的内省辅助函数：
1. `is_position_actuator`: 检测指定执行器是否符合 MuJoCo 标准位置伺服控制器的增益与偏置定义
2. `dof_width`: 查询指定关节在广义速度向量 qvel 中的自由度维度 (free: 6, ball: 3, slide/hinge: 1)
3. `qpos_width`: 查询指定关节在广义坐标向量 qpos 中的配置维度 (free: 7 [3维位置+4维四元数], ball: 4 [四元数], slide/hinge: 1)
"""

import mujoco


def is_position_actuator(actuator: mujoco.MjsActuator) -> bool:
  """Check if an actuator is a position actuator.

  检测执行器是否为标准位置控制器（增益类型固定，偏置类型仿射，比例刚度系数匹配：gainprm[0] == -biasprm[1]）。

  This function works on both model.actuator and spec.actuator objects.
  """
  return (
    actuator.gaintype == mujoco.mjtGain.mjGAIN_FIXED
    and actuator.biastype == mujoco.mjtBias.mjBIAS_AFFINE
    and actuator.dyntype in (mujoco.mjtDyn.mjDYN_NONE, mujoco.mjtDyn.mjDYN_FILTEREXACT)
    and actuator.gainprm[0] == -actuator.biasprm[1]
  )


def dof_width(joint_type: int | mujoco.mjtJoint) -> int:
  """Get the dimensionality of the joint in qvel.

  获取指定关节在速度空间 qvel 中的自由度 (DOF) 维度。
  0 (mjJNT_FREE): 6
  1 (mjJNT_BALL): 3
  2 (mjJNT_SLIDE): 1
  3 (mjJNT_HINGE): 1
  """
  if isinstance(joint_type, mujoco.mjtJoint):
    joint_type = joint_type.value
  return {0: 6, 1: 3, 2: 1, 3: 1}[joint_type]


def qpos_width(joint_type: int | mujoco.mjtJoint) -> int:
  """Get the dimensionality of the joint in qpos.

  获取指定关节在位置空间 qpos 中的坐标维度。
  0 (mjJNT_FREE): 7 (3维位置 + 4维四元数)
  1 (mjJNT_BALL): 4 (4维单位四元数)
  2 (mjJNT_SLIDE): 1 (标量线位移)
  3 (mjJNT_HINGE): 1 (标量角位移)
  """
  if isinstance(joint_type, mujoco.mjtJoint):
    joint_type = joint_type.value
  return {0: 7, 1: 4, 2: 1, 3: 1}[joint_type]
