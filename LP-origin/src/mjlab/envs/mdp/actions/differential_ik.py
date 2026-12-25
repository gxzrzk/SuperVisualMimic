r"""Differential IK action space for task-space control.

任务空间差分逆运动学动作空间 (Differential IK Action Space)
---------------------------------------------------------
将任务空间的目标位姿指令（位置 $\mathbf{p} \in \mathbb{R}^3$ 与姿态四元数 $\mathbf{q} \in \mathbb{H}$）
通过带阻尼最小二乘法 (Damped Least-Squares, DLS) 逆运动学求解器，实时反解为每个仿真子步的关节位置目标：
$$(\mathbf{J}^T \mathbf{W} \mathbf{J} + \lambda^2 \mathbf{I}) \Delta \mathbf{q} = \mathbf{J}^T \mathbf{W} \Delta \mathbf{x}$$
同时支持：
1. 相对增量模式 (Relative Mode) 与绝对目标模式 (Absolute Mode)
2. 软关节限位避障惩罚 (Soft Joint Limit Penalties)
3. 零空间姿态正则化偏置 (Posture Regularization toward default posture)
4. 利用 Warp GPU 加速计算几何雅可比矩阵 (Geometric Jacobian)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import mujoco_warp as mjwarp
import torch
import warp as wp

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.math import (
  apply_delta_pose,
  compute_pose_error,
  quat_from_matrix,
)
from mjlab.utils.string import resolve_expr

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class DifferentialIKActionCfg(ActionTermCfg):
  r"""Configuration for differential IK action space.

  差分逆运动学 (Differential IK) 动作空间配置。

  Converts task-space commands (position and/or orientation) into
  joint-space targets via damped least-squares (DLS) IK, applied
  every decimation substep.

  The action dimension is determined by the active objectives:
  - ``position_weight > 0, orientation_weight == 0`` -> 3D (仅位置控制)
  - ``orientation_weight > 0, use_relative_mode=True`` -> 6D (3D位置增量 + 3D旋转矢量增量)
  - ``orientation_weight > 0, use_relative_mode=False`` -> 7D (3D绝对位置 + 4D绝对四元数)
  """

  actuator_names: tuple[str, ...] | list[str]
  """Actuator name expressions to resolve the controlled joints.
  受控关节/执行机构的名称列表或通配表达式。"""

  frame_type: Literal["body", "site", "geom"] = "body"
  """Element type of the target frame.
  目标参考系几何元素类型 ("body" 刚体 / "site" 标记点 / "geom" 几何体)。"""

  frame_name: str
  """Name of the target frame element on the entity.
  实体上目标参考系元素的具体名称（如末端执行器 end-effector link/site）。"""

  use_relative_mode: bool = True
  """If True, actions are deltas applied to the current frame pose.
  If False, actions are absolute targets.
  是否启用相对增量模式：若为 True，动作被解释为相对当前位姿的增量；若为 False，则为世界绝对位姿。"""

  delta_pos_scale: float = 1.0
  """Scaling factor for position components in relative mode.
  相对模式下位置增量的缩放系数（将策略归一化输出映射到米 [m]）。"""

  delta_ori_scale: float = 1.0
  """Scaling factor for orientation components in relative mode.
  相对模式下姿态旋转增量的缩放系数（将策略输出映射到弧度 [rad]）。"""

  damping: float = 0.05
  r"""Damping coefficient (lambda) for the DLS pseudoinverse.
  阻尼最小二乘法 (DLS) 阻尼系数 $\lambda$，防止在奇异位姿 (singularity) 处逆运动学求解爆炸。"""

  max_dq: float = 0.5
  """Maximum joint displacement per IK solve (rad/step).
  单步 IK 求解允许的最大关节位移截断阈值（弧度/步），防止剧烈突变。"""

  position_weight: float = 1.0
  """Weight for the position residual in the DLS system.
  DLS 优化目标中位置残差的权重 $w_{pos}$。"""

  orientation_weight: float = 1.0
  """Weight for the orientation residual (0 = position-only mode).
  DLS 优化目标中姿态角残差的权重 $w_{ori}$（设为 0 则退化为纯位置跟踪）。"""

  joint_limit_weight: float = 0.0
  """Weight for soft joint-limit residuals (0 = disabled).
  软关节限位避障残差权重（若大于 0，当关节靠近限位时在对角线上施加惩罚以驱离边界）。"""

  posture_weight: float = 0.0
  r"""Weight for posture regularization (0 = disabled).
  构型正则化权重 $w_{post}$（若大于 0，在零空间引入向目标偏置姿态收敛的力矩项：
  $w_{post} (q_{target} - q_{current})$，用于冗余自由度臂控制）。"""

  posture_target: dict[str, float] | None = None
  """Target joint positions for posture regularization.
  构型正则化的目标关节位置字典映射。未指定的关节默认保持初始零位 (qpos0)。"""

  def build(self, env: ManagerBasedRlEnv) -> DifferentialIKAction:
    """构建 DifferentialIKAction 动作项实例。"""
    return DifferentialIKAction(self, env)


class DifferentialIKAction(ActionTerm):
  r"""Converts task-space commands into joint position targets via damped least-squares
  IK each decimation substep.

  差分逆运动学 (Differential IK) 动作项：
  在环境的每个仿真子步 (decimation substep) 中，利用 Warp 极速求解位姿误差与雅可比矩阵，
  通过关节空间正则化方程计算逆运动学增量 $\Delta q$：
  $$(\mathbf{J}^T \mathbf{W} \mathbf{J} + \lambda^2 \mathbf{I} + \mathbf{W}_{lim} + \mathbf{W}_{post}) \Delta \mathbf{q}
  = \mathbf{J}^T \mathbf{W} \Delta \mathbf{x} + \mathbf{r}_{lim} + \mathbf{r}_{post}$$
  """

  cfg: DifferentialIKActionCfg
  _entity: Entity

  def __init__(self, cfg: DifferentialIKActionCfg, env: ManagerBasedRlEnv):
    """初始化差分逆运动学动作项，预分配 Warp/PyTorch 共享张量。"""
    super().__init__(cfg=cfg, env=env)

    # 解析受控关节及其在系统速度空间 (DOF) 中的索引
    joint_ids, _ = self._entity.find_joints_by_actuator_names(cfg.actuator_names)
    self._joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
    self._num_joints = len(joint_ids)
    self._joint_dof_ids = self._entity.indexing.joint_v_adr[self._joint_ids]

    self._frame_type = cfg.frame_type
    self._resolve_frame(cfg.frame_name)

    # 确定动作空间维度
    if cfg.orientation_weight > 0:
      self._action_dim = 6 if cfg.use_relative_mode else 7
    else:
      self._action_dim = 3
    self._raw_actions = torch.zeros(self.num_envs, self._action_dim, device=self.device)

    # 期望目标位姿缓冲区 (位置与四元数)
    self._desired_pos = torch.zeros(self.num_envs, 3, device=self.device)
    self._desired_quat = torch.zeros(self.num_envs, 4, device=self.device)
    self._desired_quat[:, 0] = 1.0

    # Joint-limit buffers. (关节软限位缓冲区)
    limits = self._entity.data.soft_joint_pos_limits
    self._joint_lower = limits[:, self._joint_ids, 0]
    self._joint_upper = limits[:, self._joint_ids, 1]

    # Posture regularization target. (构型正则化基准关节角)
    q_target = self._entity.data.default_joint_pos[:, self._joint_ids].clone()
    if cfg.posture_target is not None:
      joint_names = tuple(self._entity.joint_names[i] for i in joint_ids)
      overrides = resolve_expr(cfg.posture_target, joint_names)
      for j, val in enumerate(overrides):
        if val is not None:
          q_target[:, j] = val
    self._posture_target = q_target

    nworld = self.num_envs
    nv = self._env.sim.mj_model.nv

    # 初始化 NVIDIA Warp 显存缓冲区，用于超并行 GPU 雅可比计算
    with wp.ScopedDevice(self._env.sim.wp_device):
      self._jacp_wp = wp.zeros((nworld, 3, nv), dtype=float)
      self._jacr_wp = wp.zeros((nworld, 3, nv), dtype=float)
      self._point_wp = wp.zeros(nworld, dtype=wp.vec3)
      self._body_wp = wp.zeros(nworld, dtype=wp.int32)
      self._body_wp.fill_(self._body_id)

    # 零拷贝映射为 PyTorch Tensor
    self._jacp_torch = wp.to_torch(self._jacp_wp)
    self._jacr_torch = wp.to_torch(self._jacr_wp)
    self._point_torch = wp.to_torch(self._point_wp).view(nworld, 3)

  @property
  def action_dim(self) -> int:
    """动作空间维度。"""
    return self._action_dim

  @property
  def raw_action(self) -> torch.Tensor:
    """原始动作张量。"""
    return self._raw_actions

  def process_actions(self, actions: torch.Tensor) -> None:
    """处理策略输出的动作，计算目标笛卡尔空间位置与姿态四元数。

    Args:
      actions: 策略动作 [num_envs, action_dim]。
    """
    self._raw_actions[:] = actions

    frame_pos, frame_quat = self._get_frame_pose()
    if self._action_dim == 3:
      # 纯位置模式
      if self.cfg.use_relative_mode:
        self._desired_pos[:] = frame_pos + actions * self.cfg.delta_pos_scale
      else:
        self._desired_pos[:] = actions
      self._desired_quat[:] = frame_quat
    elif self._action_dim == 6:
      # 6D 相对增量模式 (位置增量 + 旋转轴角增量)
      delta = actions.clone()
      delta[:, :3] *= self.cfg.delta_pos_scale
      delta[:, 3:] *= self.cfg.delta_ori_scale
      target_pos, target_quat = apply_delta_pose(frame_pos, frame_quat, delta)
      self._desired_pos[:] = target_pos
      self._desired_quat[:] = target_quat
    else:
      # 7D 绝对模式 (3D 目标坐标 + 4D 目标四元数)
      assert self._action_dim == 7
      self._desired_pos[:] = actions[:, :3]
      self._desired_quat[:] = actions[:, 3:7]

  def compute_dq(self) -> torch.Tensor:
    r"""Run one DLS IK step and return joint displacement.

    执行一步阻尼最小二乘法 (DLS) 逆运动学求解，计算目标关节角增量 $\Delta q$。

    求解方程为关节空间的法方程 (Normal Equations)：
    $$(\mathbf{J}^T \mathbf{W} \mathbf{J} + \lambda^2 \mathbf{I}) \Delta \mathbf{q} = \mathbf{J}^T \mathbf{W} \Delta \mathbf{x}$$
    相比任务空间直接求伪逆，其在小自由度机械臂下求解 $n \times n$ 线性方程组更为高效稳定。

    Returns:
      Joint displacement tensor of shape ``(num_envs, num_joints)``.
      关节位移增量张量 [num_envs, num_joints]。
    """
    frame_pos, frame_quat = self._get_frame_pose()
    # 计算当前末端与目标位姿间的笛卡尔位置与旋转残差
    pos_error, rot_error = compute_pose_error(
      frame_pos, frame_quat, self._desired_pos, self._desired_quat
    )

    self._point_torch[:] = frame_pos
    self._compute_jacobian()
    jacp = self._jacp_torch[:, :, self._joint_dof_ids]
    jacr = self._jacr_torch[:, :, self._joint_dof_ids]

    w_pos = self.cfg.position_weight
    w_ori = self.cfg.orientation_weight
    w_lim = self.cfg.joint_limit_weight
    w_post = self.cfg.posture_weight
    lam = max(self.cfg.damping, 1e-6)

    # Joint-space normal equations: (J^T W J + λ²I) dq = J^T W dx.
    # Equivalent to task-space DLS but solves a smaller n×n system instead of the
    # (6 + 2n)-square task-space system.
    # 构造法方程矩阵 J^T W J 与右侧项 J^T W dx
    wp2, wo2 = w_pos * w_pos, w_ori * w_ori
    JTJ = wp2 * torch.einsum("bti,btj->bij", jacp, jacp) + wo2 * torch.einsum(
      "bti,btj->bij", jacr, jacr
    )
    JTdx = wp2 * torch.einsum("bti,bt->bi", jacp, pos_error) + wo2 * torch.einsum(
      "bti,bt->bi", jacr, rot_error
    )

    # Joint-limit penalty (diagonal contribution).
    # 关节软限位越界惩罚：在对角线上累加刚度以阻止进一步逼近极限
    q = self._entity.data.joint_pos[:, self._joint_ids]
    r_limit = (self._joint_upper - q).clamp(max=0) + (self._joint_lower - q).clamp(
      min=0
    )
    violated = (r_limit != 0).float()
    wl2 = w_lim * w_lim
    JTJ.diagonal(dim1=-2, dim2=-1).add_(wl2 * violated)
    JTdx.add_(wl2 * violated * r_limit)

    # Posture regularization (identity Jacobian contribution).
    # 构型正则化：偏置向默认关节角收敛
    r_posture = self._posture_target - q
    wpost2 = w_post * w_post
    JTJ.diagonal(dim1=-2, dim2=-1).add_(wpost2)
    JTdx.add_(wpost2 * r_posture)

    # Damping. (添加阻尼项 λ²I，保证 JTJ 正定可逆)
    JTJ.diagonal(dim1=-2, dim2=-1).add_(lam * lam)

    # 批量解线性方程组并执行幅度截断
    dq = torch.linalg.solve(JTJ, JTdx)
    return dq.clamp(-self.cfg.max_dq, self.cfg.max_dq)

  def apply_actions(self) -> None:
    """求解单步 IK 并将目标关节位置下发给机器人实体。"""
    dq = self.compute_dq()
    q_current = self._entity.data.joint_pos[:, self._joint_ids]
    q_target = q_current + dq
    self._entity.set_joint_position_target(q_target, joint_ids=self._joint_ids)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """重置指定环境的动作与位姿缓存。"""
    if env_ids is None:
      env_ids = slice(None)
    self._raw_actions[env_ids] = 0.0
    self._desired_pos[env_ids] = 0.0
    self._desired_quat[env_ids] = 0.0
    self._desired_quat[env_ids, 0] = 1.0

  # Private (私有辅助方法)

  def _resolve_frame(self, frame_name: str) -> None:
    """Resolve the frame element to its global ID and parent body ID.

    根据目标名称检索目标元素 ID 及其父刚体 ID。
    """
    if self._frame_type == "body":
      ids, _ = self._entity.find_bodies(frame_name)
      local_id = ids[0]
      self._frame_id = int(self._entity.indexing.body_ids[local_id].item())
      self._body_id = self._frame_id
    elif self._frame_type == "site":
      ids, _ = self._entity.find_sites(frame_name)
      local_id = ids[0]
      self._frame_id = int(self._entity.indexing.site_ids[local_id].item())
      self._body_id = int(self._env.sim.mj_model.site_bodyid[self._frame_id])
    elif self._frame_type == "geom":
      ids, _ = self._entity.find_geoms(frame_name)
      local_id = ids[0]
      self._frame_id = int(self._entity.indexing.geom_ids[local_id].item())
      self._body_id = int(self._env.sim.mj_model.geom_bodyid[self._frame_id])
    else:
      raise ValueError(f"Unknown frame_type: {self._frame_type}")

  def _get_frame_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Return current frame (position, quaternion) from sim data.

    从仿真数据中提取目标参考系当前的全局笛卡尔坐标与四元数。
    """
    data = self._env.sim.data
    if self._frame_type == "body":
      pos = data.xpos[:, self._frame_id]
      quat = data.xquat[:, self._frame_id]
    elif self._frame_type == "site":
      pos = data.site_xpos[:, self._frame_id]
      xmat = data.site_xmat[:, self._frame_id]
      quat = quat_from_matrix(xmat)
    else:
      assert self._frame_type == "geom"
      pos = data.geom_xpos[:, self._frame_id]
      xmat = data.geom_xmat[:, self._frame_id]
      quat = quat_from_matrix(xmat)
    return pos, quat

  def _compute_jacobian(self) -> None:
    """Compute the frame Jacobian. 调用 Warp 原生核函数极速更新雅可比矩阵。"""
    with wp.ScopedDevice(self._env.sim.wp_device):
      mjwarp.jac(
        self._env.sim.wp_model,
        self._env.sim.wp_data,
        self._jacp_wp,
        self._jacr_wp,
        self._point_wp,
        self._body_wp,
      )
