"""Data container and state accessor for an entity in MuJoCo Warp simulation.

机器人/实体状态数据容器与动力学接口：
- 提供面向 GPU 并行物理仿真状态的只读/只写属性；
- ``compute_velocity_from_cvel``: 将 MuJoCo 空间质心广义速度 cvel 转换为世界坐标系下的绝对线速度与角速度：
  $$v_{world} = v_{cvel} - \omega_{cvel} \times (p_{com} - p)$$
  $$\omega_{world} = \omega_{cvel}$$
- ``EntityData``: 统一管理机器人的根刚体（自由度位姿/速度/质心）、铰接关节状态（位置/偏置/速度/加速度）、
  几何体与标记点位姿、外力矩注入以及控制指令写回。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import mujoco_warp as mjwarp
import torch

from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_from_matrix,
  quat_mul,
)

if TYPE_CHECKING:
  from mjlab.entity.entity import EntityIndexing


def compute_velocity_from_cvel(
  pos: torch.Tensor,
  subtree_com: torch.Tensor,
  cvel: torch.Tensor,
) -> torch.Tensor:
  """Convert MuJoCo 6D spatial cvel quantities to world-frame velocities.

  将 MuJoCo 质心空间速度量 (cvel) 转换为世界坐标系下的绝对线速度与角速度：
  在 MuJoCo 内部，cvel 是相对于子树质心表示的刚体 6 维空间速度 $[ \omega, v ]$。
  点 $p$ 处的绝对线速度需通过刚体运动学反算消除质心偏移的叉乘分量：
  $$v_w = v_c - \omega_c \times (p_{com} - p)$$
  $$\omega_w = \omega_c$$

  Args:
    pos: Point position in world frame [..., 3]. / 目标点世界坐标。
    subtree_com: Subtree center of mass in world frame [..., 3]. / 子树质心世界坐标。
    cvel: 6D spatial velocity from MuJoCo [..., 6] (angular, linear). / MuJoCo 空间速度 [角速度, 线速度]。

  Returns:
    6D velocity in world frame [..., 6] (linear, angular). / 世界坐标系速度 [线速度, 角速度]。
  """
  lin_vel_c = cvel[..., 3:6]
  ang_vel_c = cvel[..., 0:3]
  offset = subtree_com - pos
  lin_vel_w = lin_vel_c - torch.cross(ang_vel_c, offset, dim=-1)
  ang_vel_w = ang_vel_c
  return torch.cat([lin_vel_w, ang_vel_w], dim=-1)


@dataclass
class EntityData:
  """Data container for an entity.

  实体动力学与运动学数据容器：
  注意：
  - 写入方法 (``write_*``) 直接就地修改仿真底层的物理状态；
  - 读取属性 (例如 ``root_link_pose_w``) 依赖前向运动学计算；若在写入后立即读取，
    需在读写之间显式调用 ``sim.forward()`` 以同步运动学中间量；
  - 所有输入输出均采用世界坐标系 (World Frame)。
  """

  indexing: EntityIndexing
  """Entity indexing mapping object. / 实体内部与全局物理索引映射对象。"""
  data: mjwarp.Data
  """Warp multi-world simulation data. / Warp 多环境仿真数据结构。"""
  model: mjwarp.Model
  """Warp simulation model. / Warp 仿真模型结构。"""
  device: str
  """Compute device string (e.g. 'cuda:0'). / 运行计算设备。"""

  default_root_state: torch.Tensor
  """Default root link pose and velocity. / 根基座默认初始状态 (pos, quat, lin_vel, ang_vel)。"""
  default_joint_pos: torch.Tensor
  """Default joint positions. / 关节默认初始位置/弧度。"""
  default_joint_vel: torch.Tensor
  """Default joint velocities. / 关节默认初始速度。"""

  default_joint_pos_limits: torch.Tensor
  """Hardware physical joint limits [lower, upper]. / 关节硬件物理限位 [下限, 上限]。"""
  joint_pos_limits: torch.Tensor
  """Current active joint limits. / 当前生效的关节限位。"""
  soft_joint_pos_limits: torch.Tensor
  """Soft limits for reward/safety penalties. / 软限位区间（用于强化学习惩罚与平滑缓冲）。"""

  gravity_vec_w: torch.Tensor
  """Global gravity vector in world frame (0, 0, -9.81). / 世界坐标系重力加速度向量。"""
  forward_vec_b: torch.Tensor
  """Forward direction unit vector in base frame (1, 0, 0). / 机器人基座前向参考单位向量。"""

  is_fixed_base: bool
  """Whether entity has a fixed base (no floating base). / 是否为固定底座实体。"""
  is_articulated: bool
  """Whether entity has controllable joints. / 是否为多自由度铰接机器人。"""
  is_actuated: bool
  """Whether entity has actuators. / 是否包含驱动执行器。"""

  joint_pos_target: torch.Tensor
  """Target joint positions for actuators. / 执行器期望目标关节位置。"""
  joint_vel_target: torch.Tensor
  """Target joint velocities for actuators. / 执行器期望目标关节速度。"""
  joint_effort_target: torch.Tensor
  """Target feedforward joint efforts/torques. / 执行器期望前馈力矩。"""

  tendon_len_target: torch.Tensor
  """Target tendon lengths. / 期望目标肌腱长度。"""
  tendon_vel_target: torch.Tensor
  """Target tendon velocities. / 期望目标肌腱线速度。"""
  tendon_effort_target: torch.Tensor
  """Target tendon tensions. / 期望目标肌腱拉力。"""

  site_effort_target: torch.Tensor
  """Target site cartesian forces. / 期望标记点空间外力。"""

  encoder_bias: torch.Tensor
  """Simulated encoder sensor bias offset. / 关节位置编码器测量偏置误差。"""

  # State dimensions. / 状态向量分量维度常数
  POS_DIM = 3
  QUAT_DIM = 4
  LIN_VEL_DIM = 3
  ANG_VEL_DIM = 3
  ROOT_POSE_DIM = POS_DIM + QUAT_DIM  # 7
  ROOT_VEL_DIM = LIN_VEL_DIM + ANG_VEL_DIM  # 6
  ROOT_STATE_DIM = ROOT_POSE_DIM + ROOT_VEL_DIM  # 13

  def write_root_state(
    self, root_state: torch.Tensor, env_ids: torch.Tensor | slice | None = None
  ) -> None:
    """Write complete 13D root state (pose + velocity) in world frame.

    写入 13 维浮动基座状态（世界系位置、四元数姿态、线速度与角速度）。
    """
    if self.is_fixed_base:
      raise ValueError("Cannot write root state for fixed-base entity.")
    assert root_state.shape[-1] == self.ROOT_STATE_DIM

    self.write_root_pose(root_state[:, : self.ROOT_POSE_DIM], env_ids)
    self.write_root_velocity(root_state[:, self.ROOT_POSE_DIM :], env_ids)

  def write_root_pose(
    self, pose: torch.Tensor, env_ids: torch.Tensor | slice | None = None
  ) -> None:
    """Write 7D root pose (pos + quat) in world frame.

    写入 7 维根基座空间位姿 (x, y, z, qw, qx, qy, qz)。
    """
    if self.is_fixed_base:
      raise ValueError("Cannot write root pose for fixed-base entity.")
    assert pose.shape[-1] == self.ROOT_POSE_DIM

    env_ids = self._resolve_env_ids(env_ids)
    self.data.qpos[env_ids, self.indexing.free_joint_q_adr] = pose

  def write_root_velocity(
    self, velocity: torch.Tensor, env_ids: torch.Tensor | slice | None = None
  ) -> None:
    """Write 6D root velocity in world frame (transforms angular velocity to body frame for qvel).

    写入 6 维浮动基连杆速度：
    MuJoCo 的自由关节广义速度 qvel 内部约定：线速度采用世界系，角速度采用自身局部坐标系。
    本方法自动将输入的全局角速度 $\omega_w$ 旋转转换为局部体坐标系角速度 $\omega_b$ 并写入 qvel。
    """
    if self.is_fixed_base:
      raise ValueError("Cannot write root velocity for fixed-base entity.")
    assert velocity.shape[-1] == self.ROOT_VEL_DIM

    env_ids = self._resolve_env_ids(env_ids)
    quat_w = self.data.qpos[env_ids, self.indexing.free_joint_q_adr[3:7]]
    ang_vel_b = quat_apply_inverse(quat_w, velocity[:, 3:])
    velocity_qvel = torch.cat([velocity[:, :3], ang_vel_b], dim=-1)
    self.data.qvel[env_ids, self.indexing.free_joint_v_adr] = velocity_qvel

  def write_root_com_velocity(
    self, velocity: torch.Tensor, env_ids: torch.Tensor | slice | None = None
  ) -> None:
    """Write 6D root center-of-mass velocity in world frame.

    写入浮动基质心 (COM) 的 6 维世界系速度：
    利用刚体运动学公式将质心线速度转换为根连杆几何原点线速度后写入物理内核：
    $$v_{link} = v_{com} - \omega_w \times r_{com}$$
    """
    if self.is_fixed_base:
      raise ValueError("Cannot write root COM velocity for fixed-base entity.")
    assert velocity.shape[-1] == self.ROOT_VEL_DIM

    env_ids = self._resolve_env_ids(env_ids)
    com_offset_b = self.model.body_ipos[:, self.indexing.root_body_id]
    quat_w = self.data.qpos[env_ids, self.indexing.free_joint_q_adr[3:7]]
    com_offset_w = quat_apply(quat_w, com_offset_b[env_ids])
    lin_vel_com = velocity[:, :3]
    ang_vel_w = velocity[:, 3:]
    lin_vel_link = lin_vel_com - torch.cross(ang_vel_w, com_offset_w, dim=-1)
    link_velocity = torch.cat([lin_vel_link, ang_vel_w], dim=-1)
    self.write_root_velocity(link_velocity, env_ids)

  def write_joint_state(
    self,
    position: torch.Tensor,
    velocity: torch.Tensor,
    joint_ids: torch.Tensor | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ) -> None:
    """Write joint positions and velocities simultaneously.

    同时写入指定关节的位置与速度状态。
    """
    if not self.is_articulated:
      raise ValueError("Cannot write joint state for non-articulated entity.")

    self.write_joint_position(position, joint_ids, env_ids)
    self.write_joint_velocity(velocity, joint_ids, env_ids)

  def write_joint_position(
    self,
    position: torch.Tensor,
    joint_ids: torch.Tensor | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ) -> None:
    """Write joint positions to qpos buffer.

    将指定关节的位置写入 MuJoCo 广义坐标 ``qpos`` 缓冲区。
    """
    if not self.is_articulated:
      raise ValueError("Cannot write joint position for non-articulated entity.")

    env_ids = self._resolve_env_ids(env_ids)
    joint_ids = joint_ids if joint_ids is not None else slice(None)
    q_slice = self.indexing.joint_q_adr[joint_ids]
    self.data.qpos[env_ids, q_slice] = position

  def write_joint_velocity(
    self,
    velocity: torch.Tensor,
    joint_ids: torch.Tensor | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ) -> None:
    """Write joint velocities to qvel buffer.

    将指定关节的速度写入 MuJoCo 广义速度 ``qvel`` 缓冲区。
    """
    if not self.is_articulated:
      raise ValueError("Cannot write joint velocity for non-articulated entity.")

    env_ids = self._resolve_env_ids(env_ids)
    joint_ids = joint_ids if joint_ids is not None else slice(None)
    v_slice = self.indexing.joint_v_adr[joint_ids]
    self.data.qvel[env_ids, v_slice] = velocity

  def write_external_wrench(
    self,
    force: torch.Tensor | None,
    torque: torch.Tensor | None,
    body_ids: Sequence[int] | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ) -> None:
    """Write external wrench (force and torque) applied to bodies in world frame.

    向指定刚体施加世界坐标系下的外加力和外加力矩（写入 ``xfrc_applied`` 缓冲区）。
    """
    env_ids = self._resolve_env_ids(env_ids)
    local_body_ids = body_ids if body_ids is not None else slice(None)
    global_body_ids = self.indexing.body_ids[local_body_ids]
    if force is not None:
      self.data.xfrc_applied[env_ids, global_body_ids, 0:3] = force
    if torque is not None:
      self.data.xfrc_applied[env_ids, global_body_ids, 3:6] = torque

  def write_ctrl(
    self,
    ctrl: torch.Tensor,
    ctrl_ids: torch.Tensor | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ) -> None:
    """Write control signals directly to ctrl buffer.

    将底层执行器控制信号写入 MuJoCo 原生 ``ctrl`` 缓冲区。
    """
    if not self.is_actuated:
      raise ValueError("Cannot write control for non-actuated entity.")

    env_ids = self._resolve_env_ids(env_ids)
    local_ctrl_ids = ctrl_ids if ctrl_ids is not None else slice(None)
    global_ctrl_ids = self.indexing.ctrl_ids[local_ctrl_ids]
    self.data.ctrl[env_ids, global_ctrl_ids] = ctrl

  def write_mocap_pose(
    self, pose: torch.Tensor, env_ids: torch.Tensor | slice | None = None
  ) -> None:
    """Write mocap pose for motion-capture driven bodies.

    写入运动捕捉 (mocap) 刚体的目标位姿。
    """
    if self.indexing.mocap_id is None:
      raise ValueError("Cannot write mocap pose for non-mocap entity.")
    assert pose.shape[-1] == self.ROOT_POSE_DIM

    env_ids = self._resolve_env_ids(env_ids)
    self.data.mocap_pos[env_ids, self.indexing.mocap_id] = pose[:, 0:3].unsqueeze(1)
    self.data.mocap_quat[env_ids, self.indexing.mocap_id] = pose[:, 3:7].unsqueeze(1)

  def clear_state(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Zero out command targets. / 清空所有执行器目标期望指令。"""
    if self.is_actuated:
      env_ids = self._resolve_env_ids(env_ids)
      self.joint_pos_target[env_ids] = 0.0
      self.joint_vel_target[env_ids] = 0.0
      self.joint_effort_target[env_ids] = 0.0
      self.tendon_len_target[env_ids] = 0.0
      self.tendon_vel_target[env_ids] = 0.0
      self.tendon_effort_target[env_ids] = 0.0
      self.site_effort_target[env_ids] = 0.0

  def _resolve_env_ids(
    self, env_ids: torch.Tensor | slice | None
  ) -> torch.Tensor | slice:
    """Convert env_ids to consistent tensor indexing format. / 统一环境切片索引。"""
    if env_ids is None:
      return slice(None)
    if isinstance(env_ids, torch.Tensor):
      return env_ids[:, None]
    return env_ids

  # Root properties / 根刚体运动学只读属性

  @property
  def root_link_pose_w(self) -> torch.Tensor:
    """Root link pose in world frame. Shape (num_envs, 7) [pos, quat]. / 根连杆世界系位姿。"""
    pos_w = self.data.xpos[:, self.indexing.root_body_id]  # (num_envs, 3)
    quat_w = self.data.xquat[:, self.indexing.root_body_id]  # (num_envs, 4)
    return torch.cat([pos_w, quat_w], dim=-1)  # (num_envs, 7)

  @property
  def root_link_vel_w(self) -> torch.Tensor:
    """Root link velocity in world frame. Shape (num_envs, 6) [lin, ang]. / 根连杆世界系线速度与角速度。"""
    pos = self.data.xpos[:, self.indexing.root_body_id]  # (num_envs, 3)
    subtree_com = self.data.subtree_com[:, self.indexing.root_body_id]
    cvel = self.data.cvel[:, self.indexing.root_body_id]  # (num_envs, 6)
    return compute_velocity_from_cvel(pos, subtree_com, cvel)  # (num_envs, 6)

  @property
  def root_com_pose_w(self) -> torch.Tensor:
    """Root center-of-mass pose in world frame. Shape (num_envs, 7). / 根质心世界系位姿。"""
    pos_w = self.data.xipos[:, self.indexing.root_body_id]
    quat = self.data.xquat[:, self.indexing.root_body_id]
    body_iquat = self.model.body_iquat[:, self.indexing.root_body_id]
    assert body_iquat is not None
    quat_w = quat_mul(quat, body_iquat.squeeze(1))
    return torch.cat([pos_w, quat_w], dim=-1)

  @property
  def root_com_vel_w(self) -> torch.Tensor:
    """Root center-of-mass velocity in world frame. Shape (num_envs, 6). / 根质心世界系速度。"""
    pos = self.data.xipos[:, self.indexing.root_body_id]  # (num_envs, 3)
    subtree_com = self.data.subtree_com[:, self.indexing.root_body_id]
    cvel = self.data.cvel[:, self.indexing.root_body_id]  # (num_envs, 6)
    return compute_velocity_from_cvel(pos, subtree_com, cvel)  # (num_envs, 6)

  # Body properties / 刚体连杆运动学只读属性

  @property
  def body_link_pose_w(self) -> torch.Tensor:
    """Body link pose in world frame. Shape (num_envs, num_bodies, 7). / 所有刚体世界系连杆位姿。"""
    pos_w = self.data.xpos[:, self.indexing.body_ids]
    quat_w = self.data.xquat[:, self.indexing.body_ids]
    return torch.cat([pos_w, quat_w], dim=-1)

  @property
  def body_link_vel_w(self) -> torch.Tensor:
    """Body link velocity in world frame. Shape (num_envs, num_bodies, 6). / 所有刚体世界系连杆速度。"""
    pos = self.data.xpos[:, self.indexing.body_ids]
    subtree_com = self.data.subtree_com[:, self.indexing.root_body_id]
    cvel = self.data.cvel[:, self.indexing.body_ids]
    return compute_velocity_from_cvel(pos, subtree_com.unsqueeze(1), cvel)

  @property
  def body_com_pose_w(self) -> torch.Tensor:
    """Body center-of-mass pose in world frame. Shape (num_envs, num_bodies, 7). / 所有刚体世界系质心位姿。"""
    pos_w = self.data.xipos[:, self.indexing.body_ids]
    quat = self.data.xquat[:, self.indexing.body_ids]
    body_iquat = self.model.body_iquat[:, self.indexing.body_ids]
    quat_w = quat_mul(quat, body_iquat)
    return torch.cat([pos_w, quat_w], dim=-1)

  @property
  def body_com_vel_w(self) -> torch.Tensor:
    """Body center-of-mass velocity in world frame. Shape (num_envs, num_bodies, 6). / 所有刚体世界系质心速度。"""
    pos = self.data.xipos[:, self.indexing.body_ids]
    subtree_com = self.data.subtree_com[:, self.indexing.root_body_id]
    cvel = self.data.cvel[:, self.indexing.body_ids]
    return compute_velocity_from_cvel(pos, subtree_com.unsqueeze(1), cvel)

  @property
  def body_external_wrench(self) -> torch.Tensor:
    """Body external wrench in world frame. Shape (num_envs, num_bodies, 6). / 施加在刚体上的外加力与力矩。"""
    return self.data.xfrc_applied[:, self.indexing.body_ids]

  # Geom properties / 几何碰撞体只读属性

  @property
  def geom_pose_w(self) -> torch.Tensor:
    """Geom pose in world frame. Shape (num_envs, num_geoms, 7). / 几何碰撞体世界系位姿。"""
    pos_w = self.data.geom_xpos[:, self.indexing.geom_ids]
    xmat = self.data.geom_xmat[:, self.indexing.geom_ids]
    quat_w = quat_from_matrix(xmat)
    return torch.cat([pos_w, quat_w], dim=-1)

  @property
  def geom_vel_w(self) -> torch.Tensor:
    """Geom velocity in world frame. Shape (num_envs, num_geoms, 6). / 几何碰撞体世界系速度。"""
    pos = self.data.geom_xpos[:, self.indexing.geom_ids]
    body_ids = self.model.geom_bodyid[self.indexing.geom_ids]
    subtree_com = self.data.subtree_com[:, self.indexing.root_body_id]
    cvel = self.data.cvel[:, body_ids]
    return compute_velocity_from_cvel(pos, subtree_com.unsqueeze(1), cvel)

  # Site properties / 标记点只读属性

  @property
  def site_pose_w(self) -> torch.Tensor:
    """Site pose in world frame. Shape (num_envs, num_sites, 7). / 标记点世界系位姿。"""
    pos_w = self.data.site_xpos[:, self.indexing.site_ids]
    mat_w = self.data.site_xmat[:, self.indexing.site_ids]
    quat_w = quat_from_matrix(mat_w)
    return torch.cat([pos_w, quat_w], dim=-1)

  @property
  def site_vel_w(self) -> torch.Tensor:
    """Site velocity in world frame. Shape (num_envs, num_sites, 6). / 标记点世界系速度。"""
    pos = self.data.site_xpos[:, self.indexing.site_ids]
    body_ids = self.model.site_bodyid[self.indexing.site_ids]
    subtree_com = self.data.subtree_com[:, self.indexing.root_body_id]
    cvel = self.data.cvel[:, body_ids]
    return compute_velocity_from_cvel(pos, subtree_com.unsqueeze(1), cvel)

  # Joint properties / 关节只读属性

  @property
  def joint_pos(self) -> torch.Tensor:
    """Joint positions. Shape (num_envs, num_joints). / 关节实际位置/角度 (rad)。"""
    return self.data.qpos[:, self.indexing.joint_q_adr]

  @property
  def joint_pos_biased(self) -> torch.Tensor:
    """Joint positions with encoder bias applied. Shape (num_envs, num_joints). / 叠加编码器偏置后的测量位置。"""
    return self.joint_pos + self.encoder_bias

  @property
  def joint_vel(self) -> torch.Tensor:
    """Joint velocities. Shape (num_envs, nv). / 关节瞬时转速 (rad/s)。"""
    return self.data.qvel[:, self.indexing.joint_v_adr]

  @property
  def joint_acc(self) -> torch.Tensor:
    """Joint accelerations. Shape (num_envs, nv). / 关节角加速度 (rad/s^2)。"""
    return self.data.qacc[:, self.indexing.joint_v_adr]

  # Tendon properties / 肌腱只读属性

  @property
  def tendon_len(self) -> torch.Tensor:
    """Tendon lengths. Shape (num_envs, num_tendons). / 肌腱长度 (米)。"""
    return self.data.ten_length[:, self.indexing.tendon_ids]

  @property
  def tendon_vel(self) -> torch.Tensor:
    """Tendon velocities. Shape (num_envs, num_tendons). / 肌腱线速度 (m/s)。"""
    return self.data.ten_velocity[:, self.indexing.tendon_ids]

  @property
  def joint_torques(self) -> torch.Tensor:
    """Joint torques. Shape (num_envs, nv). / 关节力矩。"""
    raise NotImplementedError(
      "Joint torques are not currently available. "
      "Consider using 'actuator_force' property for actuation forces, "
      "or 'generalized_force' property for generalized forces applied to the DoFs."
    )

  @property
  def actuator_force(self) -> torch.Tensor:
    """Scalar actuation force in actuation space. Shape (num_envs, nu). / 执行器空间标量驱动力/力矩。"""
    return self.data.actuator_force[:, self.indexing.ctrl_ids]

  @property
  def generalized_force(self) -> torch.Tensor:
    """Generalized forces applied to the DoFs. Shape (num_envs, nv). / 自由度广义外力。"""
    return self.data.qfrc_applied[:, self.indexing.free_joint_v_adr]

  # Pose and velocity component accessors. / 衍生切片访问器

  @property
  def root_link_pos_w(self) -> torch.Tensor:
    """Root link position in world frame. Shape (num_envs, 3). / 根连杆世界系位置。"""
    return self.root_link_pose_w[:, 0:3]

  @property
  def root_link_quat_w(self) -> torch.Tensor:
    """Root link quaternion in world frame. Shape (num_envs, 4). / 根连杆世界系四元数。"""
    return self.root_link_pose_w[:, 3:7]

  @property
  def root_link_lin_vel_w(self) -> torch.Tensor:
    """Root link linear velocity in world frame. Shape (num_envs, 3). / 根连杆世界系线速度。"""
    return self.root_link_vel_w[:, 0:3]

  @property
  def root_link_ang_vel_w(self) -> torch.Tensor:
    """Root link angular velocity in world frame. Shape (num_envs, 3). / 根连杆世界系角速度。"""
    return self.data.cvel[:, self.indexing.root_body_id, 0:3]

  @property
  def root_com_pos_w(self) -> torch.Tensor:
    """Root COM position in world frame. Shape (num_envs, 3). / 根质心世界系位置。"""
    return self.root_com_pose_w[:, 0:3]

  @property
  def root_com_quat_w(self) -> torch.Tensor:
    """Root COM quaternion in world frame. Shape (num_envs, 4). / 根质心世界系四元数。"""
    return self.root_com_pose_w[:, 3:7]

  @property
  def root_com_lin_vel_w(self) -> torch.Tensor:
    """Root COM linear velocity in world frame. Shape (num_envs, 3). / 根质心世界系线速度。"""
    return self.root_com_vel_w[:, 0:3]

  @property
  def root_com_ang_vel_w(self) -> torch.Tensor:
    """Root COM angular velocity in world frame. Shape (num_envs, 3). / 根质心世界系角速度。"""
    return self.data.cvel[:, self.indexing.root_body_id, 0:3]

  @property
  def body_link_pos_w(self) -> torch.Tensor:
    """Body link positions in world frame. Shape (num_envs, num_bodies, 3). / 刚体连杆世界系位置。"""
    return self.body_link_pose_w[..., 0:3]

  @property
  def body_link_quat_w(self) -> torch.Tensor:
    """Body link quaternions in world frame. Shape (num_envs, num_bodies, 4). / 刚体连杆世界系四元数。"""
    return self.body_link_pose_w[..., 3:7]

  @property
  def body_link_lin_vel_w(self) -> torch.Tensor:
    """Body link linear velocities in world frame. Shape (num_envs, num_bodies, 3). / 刚体连杆世界系线速度。"""
    return self.body_link_vel_w[..., 0:3]

  @property
  def body_link_ang_vel_w(self) -> torch.Tensor:
    """Body link angular velocities in world frame. Shape (num_envs, num_bodies, 3). / 刚体连杆世界系角速度。"""
    return self.data.cvel[:, self.indexing.body_ids, 0:3]

  @property
  def body_com_pos_w(self) -> torch.Tensor:
    """Body COM positions in world frame. Shape (num_envs, num_bodies, 3). / 刚体质心世界系位置。"""
    return self.body_com_pose_w[..., 0:3]

  @property
  def body_com_quat_w(self) -> torch.Tensor:
    """Body COM quaternions in world frame. Shape (num_envs, num_bodies, 4). / 刚体质心世界系四元数。"""
    return self.body_com_pose_w[..., 3:7]

  @property
  def body_com_lin_vel_w(self) -> torch.Tensor:
    """Body COM linear velocities in world frame. Shape (num_envs, num_bodies, 3). / 刚体质心世界系线速度。"""
    return self.body_com_vel_w[..., 0:3]

  @property
  def body_com_ang_vel_w(self) -> torch.Tensor:
    """Body COM angular velocities in world frame. Shape (num_envs, num_bodies, 3). / 刚体质心世界系角速度。"""
    return self.data.cvel[:, self.indexing.body_ids, 0:3]

  @property
  def body_external_force(self) -> torch.Tensor:
    """Body external forces in world frame. Shape (num_envs, num_bodies, 3). / 刚体外加力。"""
    return self.body_external_wrench[..., 0:3]

  @property
  def body_external_torque(self) -> torch.Tensor:
    """Body external torques in world frame. Shape (num_envs, num_bodies, 3). / 刚体外加力矩。"""
    return self.body_external_wrench[..., 3:6]

  @property
  def geom_pos_w(self) -> torch.Tensor:
    """Geom positions in world frame. Shape (num_envs, num_geoms, 3). / 几何碰撞体世界位置。"""
    return self.geom_pose_w[..., 0:3]

  @property
  def geom_quat_w(self) -> torch.Tensor:
    """Geom quaternions in world frame. Shape (num_envs, num_geoms, 4). / 几何碰撞体世界四元数。"""
    return self.geom_pose_w[..., 3:7]

  @property
  def geom_lin_vel_w(self) -> torch.Tensor:
    """Geom linear velocities in world frame. Shape (num_envs, num_geoms, 3). / 几何碰撞体世界线速度。"""
    return self.geom_vel_w[..., 0:3]

  @property
  def geom_ang_vel_w(self) -> torch.Tensor:
    """Geom angular velocities in world frame. Shape (num_envs, num_geoms, 3). / 几何碰撞体世界角速度。"""
    body_ids = self.model.geom_bodyid[self.indexing.geom_ids]
    return self.data.cvel[:, body_ids, 0:3]

  @property
  def site_pos_w(self) -> torch.Tensor:
    """Site positions in world frame. Shape (num_envs, num_sites, 3). / 标记点世界位置。"""
    return self.site_pose_w[..., 0:3]

  @property
  def site_quat_w(self) -> torch.Tensor:
    """Site quaternions in world frame. Shape (num_envs, num_sites, 4). / 标记点世界四元数。"""
    return self.site_pose_w[..., 3:7]

  @property
  def site_lin_vel_w(self) -> torch.Tensor:
    """Site linear velocities in world frame. Shape (num_envs, num_sites, 3). / 标记点世界线速度。"""
    return self.site_vel_w[..., 0:3]

  @property
  def site_ang_vel_w(self) -> torch.Tensor:
    """Site angular velocities in world frame. Shape (num_envs, num_sites, 3). / 标记点世界角速度。"""
    body_ids = self.model.site_bodyid[self.indexing.site_ids]
    return self.data.cvel[:, body_ids, 0:3]

  # Derived properties. / 强化学习核心衍生特征属性

  @property
  def projected_gravity_b(self) -> torch.Tensor:
    """Gravity vector projected into body frame. Shape (num_envs, 3).

    投影至机器人机体局部坐标系下的重力向量（用于感知倾斜与平衡）：
    $$g_b = R_{wb}^T \cdot g_w$$
    """
    return quat_apply_inverse(self.root_link_quat_w, self.gravity_vec_w)

  @property
  def heading_w(self) -> torch.Tensor:
    """Heading angle in world frame. Shape (num_envs,).

    机器人在世界坐标系下的绝对航向角 (Yaw，单位：弧度)：
    $$\psi = \text{atan2}(f_y, f_x)$$
    其中 $f$ 为基座前向向量变换至世界坐标系后的向量。
    """
    forward_w = quat_apply(self.root_link_quat_w, self.forward_vec_b)
    return torch.atan2(forward_w[:, 1], forward_w[:, 0])

  @property
  def root_link_lin_vel_b(self) -> torch.Tensor:
    """Root link linear velocity in body frame. Shape (num_envs, 3).

    机器人根基座在局部机体坐标系下的线速度 $(v_x, v_y, v_z)$。
    """
    return quat_apply_inverse(self.root_link_quat_w, self.root_link_lin_vel_w)

  @property
  def root_link_ang_vel_b(self) -> torch.Tensor:
    """Root link angular velocity in body frame. Shape (num_envs, 3).

    机器人根基座在局部机体坐标系下的角速度 $(\omega_x, \omega_y, \omega_z)$。
    """
    return quat_apply_inverse(self.root_link_quat_w, self.root_link_ang_vel_w)

  @property
  def root_com_lin_vel_b(self) -> torch.Tensor:
    """Root COM linear velocity in body frame. Shape (num_envs, 3).

    机器人质心在机体局部坐标系下的线速度。
    """
    return quat_apply_inverse(self.root_link_quat_w, self.root_com_lin_vel_w)

  @property
  def root_com_ang_vel_b(self) -> torch.Tensor:
    """Root COM angular velocity in body frame. Shape (num_envs, 3).

    机器人质心在机体局部坐标系下的角速度。
    """
    return quat_apply_inverse(self.root_link_quat_w, self.root_com_ang_vel_w)
