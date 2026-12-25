"""Training loop and data collection for the steering local planner.
转向局部规划器的训练管线与经验数据采集模块。

训练范式：
本模块通过向底层预训练步态策略注入环境命令，采集来自全局路径规划器教师 (Global Path Planner Teacher)
的高价值避障导航示范数据，利用行为克隆 (Behavior Cloning / Supervised Imitation Learning)
训练基于 GRU 的局部规划器网络，使其仅依靠局部的机载传感器 (有限距离射线点阵 + 本体感受)
即可自主产生平滑、敏捷的避障偏航指令，取代全局先验地图与全局路径规划器。

核心训练流程：
1. 运行带全局规划器的预训练运动策略 (Locomotion Policy)。
2. 记录全局规划器的期望偏航角指令以及机器人的前向物理线速度。
3. 局部规划网络输入本体感受特征与射线测距，输出 [delta_yaw, pred_lin_vel]。
4. 引入教师强制 (Teacher Forcing) 与加权近场距离损失 (Proximity-Aware Loss)，提升碰撞风险区的避让精度。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn

from mjlab.tasks.steering.local_planner_checkpoint_compat import (
  load_local_planner_checkpoint,
)
from mjlab.tasks.steering.local_planner_network import (
  LocalPlannerNetwork,
  LocalPlannerNetworkCfg,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# G1 joint velocity indices used by local planner observations:
#   Lower body (12): hip pitch/roll/yaw × 2, knee × 2, ankle pitch/roll × 2
#   Waist (3): yaw, roll, pitch
#   Left upper arm (4): shoulder pitch/roll/yaw, elbow
#   Right upper arm (4): shoulder pitch/roll/yaw, elbow
#   Skipped: left wrist (19-21), right wrist (26-28)
# G1 局部规划器采用的关节速度索引元组：
# 选取下肢 12 自由度 + 腰部 3 自由度 + 双大臂/肘部 8 自由度 = 共 23 维；跳过腕部微动自由度。
G1_LOCAL_PLANNER_JOINT_VEL_INDICES: tuple[int, ...] = (*range(19), 22, 23, 24, 25)


@dataclass
class LocalPlannerTrainerCfg:
  """Configuration for the steering local planner trainer.
  转向局部规划器训练器参数配置类。
  """

  # Experience buffer / 经验回放缓冲区参数
  buffer_size: int = 10000
  """Size of experience replay buffer (number of time steps per env).
  经验回放缓冲区大小 (每个环境维护的时间步容量)。
  """

  batch_size: int = 256
  """Batch size for gradient updates.
  每次梯度反向传播采样的轨迹批次大小。
  """

  sequence_length: int = 32
  """Sequence length for recurrent BPTT training.
  循环神经网络 (GRU) 时序截断反向传播 (BPTT) 的序列时间步长度。
  """

  # Training hyperparameters / 优化器与训练超参数
  lr: float = 1e-4
  """Learning rate for Adam optimizer.
  Adam 优化器学习率。
  """

  weight_decay: float = 1e-5
  """Weight decay for L2 regularization.
  权重衰减正则化系数。
  """

  grad_clip: float = 1.0
  """Gradient clipping threshold.
  全局梯度范数最大截断阈值。
  """

  update_interval: int = 20
  """Number of steps between training updates.
  网络参数更新的时间步间隔。
  """

  warmup_steps: int = 1000
  """Number of steps before starting training.
  启动网络梯度训练前的缓冲区数据预热时间步。
  """

  # Loss weights / 损失函数多任务加权系数
  correction_loss_weight: float = 1.0
  """Weight for delta_yaw (main task) prediction loss.
  核心任务 (偏航角修正量 delta_yaw) 的模仿学习均方误差损失权重。
  """

  vel_pred_loss_weight: float = 0.3
  """Weight for linear velocity prediction loss (auxiliary).
  辅助任务 (前向物理线速度 pred_lin_vel) 的预测损失权重。
  """

  smoothness_loss_weight: float = 0.1
  """Weight for output smoothness loss (penalize rapid changes).
  相邻步动作平滑度损失权重 (惩罚剧烈的转向角跳变)。
  """

  proximity_loss_weight: float = 0.5
  """Weight for proximity-aware steering loss.
  When the robot is near obstacles (small raycast values), the yaw
  prediction error is amplified.
  近距障碍物感知偏航强化损失权重：障碍物越近，对转向误差施加越大的惩罚放大系数。
  """

  proximity_loss_threshold: float = 0.5
  """Raycast distance threshold (normalised [0, 1]) below which proximity loss activates.
  近距损失激活阈值 (归一化距离，0.5 对应约 2.0 米)。
  """

  proximity_raycast_floor: float = 0.05
  """Minimum effective raycast value used in proximity weight computation.
  近距权重计算的最小射线测距下限 (防止域随机化注入的点云丢帧被误判为接触碰撞)。
  """

  hidden_state_loss_weight: float = 0.01
  """Weight for hidden state regularization.
  循环隐状态范数正则化损失权重。
  """

  # Curriculum learning – 2-phase schedule / 两阶段课程学习计划
  # 阶段 1：仅开启线速度损失，使隐状态学习从关节速度映射前向速度。
  # 阶段 2：线性渐入偏航角损失与平滑损失，基于准确速度推演出的航位推算特征学习避障。
  curriculum_phase1_updates: int = 1000
  """Phase 1 duration (gradient updates): vel_pred only.
  阶段 1 纯线速度预训练持续步数。
  """

  curriculum_phase2_updates: int = 2000
  """Phase 2 ramp duration (gradient updates): linearly ramp correction weights.
  阶段 2 偏航避障损失平滑渐入持续步数。
  """

  # Observation configuration / 观测通道维度配置
  raycast_dim: int = 64
  """Dimension of a single raycast observation (8x8 = 64).
  单目射线特征维度。
  """

  raycast_obs_names: tuple[str, ...] = ("raycast",)
  """Observation key names for raycast groups.
  射线观测键名称元组。
  """

  heading_dim: int = 2
  """Dimension of robot heading from IMU quaternion: [cos_yaw, sin_yaw].
  IMU 偏航角特征维度 (2 维)。
  """

  joint_vel_dim: int = 23
  """Dimension of joint velocities from motor encoders (23 for G1).
  电机编码器关节角速度维度。
  """

  joint_vel_indices: tuple[int, ...] | None = G1_LOCAL_PLANNER_JOINT_VEL_INDICES
  """Indices into robot.data.joint_vel to select.
  关节速度采样索引列表。
  """

  goal_direction_dim: int = 4
  """Dimension of goal direction vector: [dx_scaled, dy_scaled, cos_bearing, sin_bearing].
  机体坐标系下的 4 维目标矢量特征维度。
  """

  # --- Teacher Forcing: Ground-Truth Goal Inputs during Training ---
  # 训练阶段的教师强制：使用仿真器地面真值目标方位（注入高斯扰动）打破 DR 漂移与速度预测死锁
  use_gt_goal_inputs: bool = True
  """Use simulator ground-truth bearing/distance during training (with noise).
  训练期间是否采用仿真真值目标输入加噪以实现教师强制。
  """

  gt_bearing_noise_std: float = 0.25
  """Std of Gaussian noise added to GT bearing during training (radians).
  真值方位角高斯噪声标准差 (约 14°)。
  """

  gt_distance_noise_frac: float = 0.10
  """Distance noise std as a fraction of true distance.
  真值目标距离乘性噪声比例。
  """

  # --- DR sensor source / 航位推算传感器源配置 ---
  use_measured_velocity: bool = False
  """Use measured forward velocity from the state estimator.
  是否使用状态估计器测得的真实线速度。
  """

  use_ahrs_heading: bool = True
  """Use AHRS (IMU orientation → yaw) for DR heading instead of integrating angular velocity.
  是否采用 IMU AHRS 绝对姿态消除偏航漂移。
  """

  use_projected_yaw_rate: bool = False
  """Project body-frame angular velocity to world yaw rate using IMU quaternion.
  是否在角速度积分时向世界系 Z 轴做投影。
  """

  decision_dt: float = 0.02
  """Decision timestep in seconds (1 / policy frequency). Default 0.02 = 50 Hz.
  决策时间步长。
  """

  # Observation noise – sim-to-real robustness / 仿真到实机观测噪声
  joint_vel_noise_std: float = 1.5
  """Std of uniform symmetric noise added to joint velocities during training (rad/s).
  训练时注入关节角速度的噪声标准差 (对齐实机电机高频抖动)。
  """

  # --- Odometry mode / 里程计模式 ---
  use_odometry: bool = False
  """Enable odometry mode.
  是否启用里程计模式。
  """

  odom_vel_dim: int = 2
  """Dimension of odometry body-frame velocity input (vx, vy).
  里程计机体速度维度。
  """

  include_joint_vel: bool = True
  """Include joint velocities in observations.
  观测中是否包含关节速度。
  """

  odom_bearing_noise_std: float = 0.06
  """Std of Gaussian noise added to odom-derived bearing (radians).
  里程计模式下的方位角噪声标准差。
  """

  odom_distance_noise_frac: float = 0.03
  """Distance noise std as a fraction of true distance for odom mode.
  里程计模式下的距离噪声比例。
  """

  # Odometry-mode loss weight overrides / 里程计模式专用损失权重
  odom_smoothness_loss_weight: float = 0.05
  """Smoothness loss weight in odom mode.
  里程计模式平滑损失权重。
  """

  odom_proximity_loss_weight: float = 1.0
  """Proximity loss weight in odom mode.
  里程计模式近距损失权重。
  """

  # Saving configuration / 检查点持久化路径
  save_dir: str = "logs/steering"
  """Directory to save local planner checkpoints.
  局部规划器检查点保存目录。
  """

  save_interval: int = 1000
  """Interval for saving checkpoints (in updates).
  检查点保存更新步长间隔。
  """

  # Network configuration / 神经网络结构
  network_cfg: LocalPlannerNetworkCfg = field(default_factory=LocalPlannerNetworkCfg)
  """Configuration for the local planner network.
  局部规划器网络结构配置。
  """


class LocalPlannerObservationBuilder:
  """Builds local planner observations from environment state.
  局部规划器观测特征构建器。

  Local planner observation format / 局部规划特征拼接格式：
  - base_heading: [2] 机器人机体偏航角连续编码 [cos_yaw, sin_yaw] (来自 IMU 四元数)
  - joint_vel: [23] 电机编码器关节角速度 (腿部 12 + 腰部 3 + 左大臂 4 + 右大臂 4)
  - raycast: [64 * N] 射线点阵测距特征 (单目 64 维，三目 192 维)
  - goal_direction: [4] 机体坐标系下的 4 维目标特征 [dx/10, dy/10, cos_bearing, sin_bearing]

  Dead Reckoning (DR) 闭环积分推算：
    构建器在机载端维护解析航位推算状态，用于在缺失全局定位时估计目标相对矢量：
      displacement_x += pred_lin_vel * cos(heading) * dt
      displacement_y += pred_lin_vel * sin(heading) * dt
      heading = measured_ahrs_yaw (或 yaw_rate * dt 积分)

    由 DR 状态估算的世界系相对目标：
      est_goal = initial_goal - displacement

    旋转投影至机体坐标系：
      goal_body = R_world_to_body @ est_goal
      dx_scaled = goal_body_x / 10
      dy_scaled = goal_body_y / 10
      cos_bearing = goal_body_x / |goal_body|
      sin_bearing = goal_body_y / |goal_body|
  """

  def __init__(
    self,
    heading_dim: int = 2,
    joint_vel_dim: int = 23,
    raycast_dim: int = 64,
    goal_direction_dim: int = 4,
    decision_dt: float = 0.02,
    raycast_obs_names: tuple[str, ...] | str = "raycast",
    command_name: str = "goal",
    joint_vel_indices: tuple[int, ...] | None = None,
    joint_vel_noise_std: float = 0.0,
    use_odometry: bool = False,
    odom_vel_dim: int = 0,
    include_joint_vel: bool = True,
  ):
    self.heading_dim = heading_dim
    self.joint_vel_dim = joint_vel_dim if include_joint_vel else 0
    self.joint_vel_indices = joint_vel_indices if include_joint_vel else None
    self.joint_vel_noise_std = joint_vel_noise_std if include_joint_vel else 0.0
    self.include_joint_vel = include_joint_vel
    # Pre-build index tensor (will be moved to device on first use)
    self._joint_vel_idx_tensor: torch.Tensor | None = None
    self.raycast_dim = raycast_dim
    self.goal_direction_dim = goal_direction_dim
    self.decision_dt = decision_dt
    # Odometry mode
    self.use_odometry = use_odometry
    self.odom_vel_dim = odom_vel_dim if use_odometry else 0
    # Normalise to tuple for uniform handling
    if isinstance(raycast_obs_names, str):
      self.raycast_obs_names: tuple[str, ...] = (raycast_obs_names,)
    else:
      self.raycast_obs_names = tuple(raycast_obs_names)
    self.num_raycast_groups = len(self.raycast_obs_names)
    # Keep single-name attribute for backward compat
    self.raycast_obs_name = self.raycast_obs_names[0]
    self.command_name = command_name

    # Store initial goal position for each environment (world-frame relative)
    self._initial_goal_pos: torch.Tensor | None = None  # [num_envs, 2]
    self._goal_assigned: torch.Tensor | None = None

    # Dead reckoning state
    self._dr_pos: torch.Tensor | None = None  # [num_envs, 2] displacement
    self._dr_heading: torch.Tensor | None = None  # [num_envs] heading

    # Key goal tracking: detect when key_goal_pos_w changes mid-episode
    self._prev_key_goal_idx: torch.Tensor | None = None  # [num_envs] int64

  def reset(self, num_envs: int, device: torch.device | str) -> None:
    """Reset the observation builder state for all parallel environments.
    为所有并行环境重置观测构建器内部状态张量。

    Args:
      num_envs: Number of parallel environments.
        环境并行数量。
      device: Device for tensors.
        张量所在的计算设备。
    """
    dev = torch.device(device) if isinstance(device, str) else device
    if not self.use_odometry:
      # DR mode: allocate goal + DR state
      self._initial_goal_pos = torch.zeros(num_envs, 2, device=dev)
      self._goal_assigned = torch.zeros(num_envs, dtype=torch.bool, device=dev)
      self._dr_pos = torch.zeros(num_envs, 2, device=dev)
      self._dr_heading = torch.zeros(num_envs, device=dev)
      self._prev_key_goal_idx = torch.zeros(num_envs, dtype=torch.long, device=dev)
    else:
      # Odometry mode: no DR state needed
      self._initial_goal_pos = None
      self._goal_assigned = None
      self._dr_pos = None
      self._dr_heading = None
      self._prev_key_goal_idx = None

  def update_initial_goal(
    self,
    env: ManagerBasedRlEnv,
    new_goal_mask: torch.Tensor,
  ) -> None:
    """Update initial goal position when new goals are assigned.
    在环境重新采样目标点时更新基准目标位置。

    This should be called when the goal is resampled. The initial goal
    position is stored in the robot's body frame at the moment of assignment.

    Args:
      env: The RL environment.
        强化学习仿真环境。
      new_goal_mask: Boolean mask indicating which environments got new goals.
        指示哪些环境分配了新目标的布尔掩码。
    """
    if self.use_odometry:
      return  # No DR state to update in odometry mode

    if self._initial_goal_pos is None:
      self.reset(env.num_envs, env.device)

    if not new_goal_mask.any():
      return

    assert self._initial_goal_pos is not None
    assert self._goal_assigned is not None

    # Get goal position from command manager
    # Prefer key_goal_pos_w (final goal) so DR tracks the same target
    # as at test time, rather than intermediate waypoints.
    try:
      term = env.command_manager.get_term(self.command_name)
      nav_target_w = None
      if term is not None and hasattr(term, "key_goal_pos_w"):
        nav_target_w = cast(torch.Tensor, term.key_goal_pos_w)
      elif term is not None and hasattr(term, "goal_pos_w"):
        nav_target_w = cast(torch.Tensor, term.goal_pos_w)

      if nav_target_w is not None:
        robot = env.scene["robot"]
        robot_pos_w = robot.data.root_link_pos_w[:, :2]
        # World-frame relative position (no rotation)
        rel_x = nav_target_w[:, 0] - robot_pos_w[:, 0]
        rel_y = nav_target_w[:, 1] - robot_pos_w[:, 1]

        # Update only for environments with new goals
        self._initial_goal_pos[new_goal_mask, 0] = rel_x[new_goal_mask]
        self._initial_goal_pos[new_goal_mask, 1] = rel_y[new_goal_mask]
        self._goal_assigned[new_goal_mask] = True

    except (KeyError, AttributeError):
      pass

  def check_key_goal_change(
    self,
    env: ManagerBasedRlEnv,
  ) -> None:
    """Detect key goal progression and re-initialise DR for affected envs.
    检测顺序关键目标点切换 (Goal 1 -> Goal 2)，为到达途经点的环境重新基准化航位推算器。

    When `FixedSequentialGoalCommand` advances `current_key_goal_idx`
    (robot reached a key goal), the local planner observation builder must:
    1. Re-capture `_initial_goal_pos` relative to *current* robot position.
    2. Reset DR displacement to zero (goal is now relative to *here*).
    3. Reset DR heading to current heading.

    Call this **before** ``build()`` on every step.
    """
    if self.use_odometry:
      return  # No DR state in odometry mode

    try:
      term = env.command_manager.get_term(self.command_name)
      if term is None or not hasattr(term, "current_key_goal_idx"):
        return
      current_idx = cast(torch.Tensor, term.current_key_goal_idx)
    except (KeyError, AttributeError):
      return

    if self._prev_key_goal_idx is None:
      self._prev_key_goal_idx = current_idx.clone()
      return

    changed = current_idx != self._prev_key_goal_idx
    if not changed.any():
      return

    # Re-capture initial goal for changed envs (uses key_goal_pos_w)
    self.update_initial_goal(env, changed)

    # Reset DR for changed envs (goal offset is now relative to current pos)
    robot = env.scene["robot"]
    robot_quat = robot.data.root_link_quat_w
    robot_yaw = torch.atan2(
      2.0 * (robot_quat[:, 0] * robot_quat[:, 3] + robot_quat[:, 1] * robot_quat[:, 2]),
      1.0 - 2.0 * (robot_quat[:, 2] ** 2 + robot_quat[:, 3] ** 2),
    )
    changed_ids = changed.nonzero(as_tuple=False).squeeze(-1)
    self.reset_dr(changed_ids, initial_heading=robot_yaw[changed_ids])

    self._prev_key_goal_idx = current_idx.clone()

  def build(
    self,
    env: ManagerBasedRlEnv,
    obs_dict: dict[str, torch.Tensor],
  ) -> torch.Tensor:
    """Build local planner observations from environment state.
    从底层仿真环境状态字典中拼装局部规划器所需的完整观测张量。

    Args:
      env: The RL environment instance.
        强化学习仿真环境对象。
      obs_dict: Dictionary of observations from the environment.
        环境返回的观测字典。

    Returns:
      Local planner observation tensor.
      Legacy (DR):  [heading(2), joint_vel(23), raycast(64×N), goal_dir(4)]
      Odometry:     [heading(2), odom_vel(2), raycast(64×N), goal_dir(4)]
    """
    if not self.use_odometry and self._initial_goal_pos is None:
      self.reset(env.num_envs, env.device)

    # Get robot heading from IMU quaternion (drift-free)
    robot = env.scene["robot"]
    robot_quat = robot.data.root_link_quat_w  # [B, 4] wxyz
    robot_yaw = torch.atan2(
      2.0 * (robot_quat[:, 0] * robot_quat[:, 3] + robot_quat[:, 1] * robot_quat[:, 2]),
      1.0 - 2.0 * (robot_quat[:, 2] ** 2 + robot_quat[:, 3] ** 2),
    )  # [B]
    base_heading = torch.stack(
      [torch.cos(robot_yaw), torch.sin(robot_yaw)], dim=-1
    )  # [B, 2]
    cos_h = base_heading[:, 0]  # [B]
    sin_h = base_heading[:, 1]  # [B]

    # --- Odometry velocity (odom mode only) ---
    odom_vel: torch.Tensor | None = None
    if self.use_odometry and self.odom_vel_dim > 0:
      odom_vel = robot.data.root_link_lin_vel_b[:, : self.odom_vel_dim]  # [B, 2]

    # --- Joint velocities (legacy mode, or if explicitly included) ---
    joint_vel: torch.Tensor | None = None
    if self.include_joint_vel and self.joint_vel_dim > 0:
      raw_jv = robot.data.joint_vel  # [B, num_joints]
      if self.joint_vel_indices is not None:
        if (
          self._joint_vel_idx_tensor is None
          or self._joint_vel_idx_tensor.device != raw_jv.device
        ):
          self._joint_vel_idx_tensor = torch.tensor(
            self.joint_vel_indices, dtype=torch.long, device=raw_jv.device
          )
        joint_vel = raw_jv[:, self._joint_vel_idx_tensor]
      elif raw_jv.shape[-1] > self.joint_vel_dim:
        joint_vel = raw_jv[:, : self.joint_vel_dim]
      elif raw_jv.shape[-1] < self.joint_vel_dim:
        pad = torch.zeros(
          env.num_envs,
          self.joint_vel_dim - raw_jv.shape[-1],
          device=env.device,
        )
        joint_vel = torch.cat([raw_jv, pad], dim=-1)
      else:
        joint_vel = raw_jv

      # Sim-to-real noise
      if self.joint_vel_noise_std > 0.0:
        noise = torch.empty_like(joint_vel).uniform_(
          -self.joint_vel_noise_std, self.joint_vel_noise_std
        )
        joint_vel = joint_vel + noise

    # --- Raycast observations ---
    raycast_parts: list[torch.Tensor] = []
    for rc_name in self.raycast_obs_names:
      if rc_name in obs_dict:
        rc = obs_dict[rc_name]
      else:
        if not hasattr(self, "_raycast_warn_printed"):
          print(
            f"[WARN] '{rc_name}' not found in obs_dict. "
            f"Available keys: {list(obs_dict.keys())}. Using ones fallback!"
          )
          self._raycast_warn_printed = True
        rc = torch.ones(env.num_envs, self.raycast_dim, device=env.device)
      if rc.shape[-1] > self.raycast_dim:
        rc = rc[..., -self.raycast_dim :]
      raycast_parts.append(rc)
    raycast = torch.cat(raycast_parts, dim=-1)

    # --- Goal direction ---
    if self.use_odometry:
      goal_direction = self._compute_odom_goal_direction(env, cos_h, sin_h)
    else:
      goal_direction = self._compute_dr_goal_direction(cos_h, sin_h)

    # --- Assemble observation ---
    parts: list[torch.Tensor] = [base_heading]
    if odom_vel is not None:
      parts.append(odom_vel)
    if joint_vel is not None:
      parts.append(joint_vel)
    parts.append(raycast)
    parts.append(goal_direction)
    return torch.cat(parts, dim=-1)

  def _compute_dr_goal_direction(
    self, cos_h: torch.Tensor, sin_h: torch.Tensor
  ) -> torch.Tensor:
    """Compute 4D goal direction from dead-reckoning state.
    从当前航位推算位姿推演机体坐标系下的 4 维目标特征向量。
    """
    assert self._initial_goal_pos is not None and self._dr_pos is not None
    est_goal = self._initial_goal_pos - self._dr_pos  # [B, 2]
    goal_body_x = est_goal[:, 0] * cos_h + est_goal[:, 1] * sin_h
    goal_body_y = -est_goal[:, 0] * sin_h + est_goal[:, 1] * cos_h
    distance = torch.sqrt(goal_body_x**2 + goal_body_y**2).clamp(min=0.1)
    dx_scaled = (goal_body_x / 10.0).unsqueeze(-1)
    dy_scaled = (goal_body_y / 10.0).unsqueeze(-1)
    cos_bearing = (goal_body_x / distance).unsqueeze(-1)
    sin_bearing = (goal_body_y / distance).unsqueeze(-1)
    return torch.cat([dx_scaled, dy_scaled, cos_bearing, sin_bearing], dim=-1)

  def _compute_odom_goal_direction(
    self,
    env: ManagerBasedRlEnv,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
  ) -> torch.Tensor:
    """Compute 4D goal direction directly from odometry (no DR).
    直接根据里程计或仿真地面真值计算 4 维目标特征向量。

    Uses the simulator's robot position and goal position to compute
    body-frame goal direction. Equivalent to ground-truth computation.
    """
    robot = env.scene["robot"]
    robot_pos_w = robot.data.root_link_pos_w[:, :2]  # [B, 2]

    # Get goal position from command manager
    goal_pos_w = robot_pos_w  # fallback: zero direction
    try:
      term = env.command_manager.get_term(self.command_name)
      if term is not None:
        if hasattr(term, "key_goal_pos_w"):
          goal_pos_w = cast(torch.Tensor, term.key_goal_pos_w)[:, :2]
        elif hasattr(term, "goal_pos_w"):
          goal_pos_w = cast(torch.Tensor, term.goal_pos_w)[:, :2]
    except (KeyError, AttributeError):
      pass

    # World-frame relative goal
    rel_x = goal_pos_w[:, 0] - robot_pos_w[:, 0]  # [B]
    rel_y = goal_pos_w[:, 1] - robot_pos_w[:, 1]  # [B]

    # Transform to body frame
    goal_body_x = rel_x * cos_h + rel_y * sin_h  # forward
    goal_body_y = -rel_x * sin_h + rel_y * cos_h  # left

    distance = torch.sqrt(goal_body_x**2 + goal_body_y**2).clamp(min=0.1)
    dx_scaled = (goal_body_x / 10.0).unsqueeze(-1)
    dy_scaled = (goal_body_y / 10.0).unsqueeze(-1)
    cos_bearing = (goal_body_x / distance).unsqueeze(-1)
    sin_bearing = (goal_body_y / distance).unsqueeze(-1)
    return torch.cat([dx_scaled, dy_scaled, cos_bearing, sin_bearing], dim=-1)

  def get_initial_goal(self) -> torch.Tensor:
    """Get the current initial goal positions.
    获取当前各环境存储的基准目标全局坐标。

    Returns:
      Initial goal positions [num_envs, 2]
    """
    if self._initial_goal_pos is None:
      raise RuntimeError("Observation builder not initialized. Call reset() first.")
    return self._initial_goal_pos

  def compute_true_bearing_distance(
    self,
    env: ManagerBasedRlEnv,
  ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute ground-truth goal bearing and distance from the simulator.
    从仿真器真值状态计算当前机器人的目标方位角与相对距离（用于教师强制）。

    Uses the actual robot pose and goal position, completely independent of
    the dead-reckoning state. Intended for teacher-forcing during training.

    Returns:
      (bearing [B, 1] in radians wrapped to [-pi, pi],
       distance [B, 1] in metres) or (None, None) on failure.
    """
    try:
      term = env.command_manager.get_term(self.command_name)
      if term is None:
        return None, None

      # CRITICAL: use key_goal_pos_w (final goal, e.g. behind wall) instead
      # of goal_pos_w (current waypoint).  With goal_pos_w, the GT bearing
      # equals the delta_yaw target (both point to the same waypoint),
      # allowing the network to learn a trivial identity mapping
      # (output ≈ bearing) that completely ignores raycast → no avoidance.
      # Using key_goal_pos_w creates a gap between bearing (to final goal)
      # and target (to current waypoint around obstacle), forcing the
      # network to rely on raycast to predict the avoidance detour.
      if hasattr(term, "key_goal_pos_w"):
        goal_pos_w = cast(torch.Tensor, term.key_goal_pos_w)
      elif hasattr(term, "goal_pos_w"):
        goal_pos_w = cast(torch.Tensor, term.goal_pos_w)
      else:
        return None, None

      robot = env.scene["robot"]
      robot_pos_w = robot.data.root_link_pos_w[:, :2]  # [B, 2]
      robot_quat = robot.data.root_link_quat_w  # [B, 4] wxyz

      # Robot yaw from quaternion
      robot_yaw = torch.atan2(
        2.0
        * (robot_quat[:, 0] * robot_quat[:, 3] + robot_quat[:, 1] * robot_quat[:, 2]),
        1.0 - 2.0 * (robot_quat[:, 2] ** 2 + robot_quat[:, 3] ** 2),
      )  # [B]

      # World-frame relative goal
      rel_x = goal_pos_w[:, 0] - robot_pos_w[:, 0]  # [B]
      rel_y = goal_pos_w[:, 1] - robot_pos_w[:, 1]  # [B]

      # Bearing: angle from robot forward to goal (body frame)
      angle_w = torch.atan2(rel_y, rel_x)
      bearing = angle_w - robot_yaw  # [B]
      bearing = torch.atan2(torch.sin(bearing), torch.cos(bearing))  # wrap

      # Distance
      distance = torch.sqrt(rel_x**2 + rel_y**2)  # [B]

      return bearing.unsqueeze(-1), distance.unsqueeze(-1)  # [B,1], [B,1]
    except (KeyError, AttributeError):
      return None, None

  def update_dr(
    self,
    pred_lin_vel: torch.Tensor,
    ang_vel_z: torch.Tensor,
    done: torch.Tensor | None = None,
    robot_yaw: torch.Tensor | None = None,
    measured_heading: torch.Tensor | None = None,
  ) -> None:
    """Update dead reckoning state after each network forward step.
    在每个网络前向推理步后更新机载航位推算位姿。

    Call this **after** each network forward pass.

    Args:
      pred_lin_vel: [num_envs, 1] forward velocity (measured or predicted).
        前向物理线速度 (测量值或网络预测值)。
      ang_vel_z: [num_envs, 1] observed angular velocity (yaw rate).
        机体偏航角速度。
      done: [num_envs] episode termination flags.
        回合终止重置掩码。
      robot_yaw: [num_envs] world-frame yaw for done-env heading reset.
        用于重置环境的世界系偏航角。
      measured_heading: [num_envs] world-frame yaw from AHRS.
        来自 IMU AHRS 的绝对偏航角。
    """
    if self._dr_pos is None or self._dr_heading is None:
      return  # Odometry mode or not initialized

    dt = self.decision_dt
    v = pred_lin_vel.detach().squeeze(-1)  # [num_envs]

    if measured_heading is not None:
      # Use measured heading directly – no integration drift.
      heading_now = measured_heading.detach().view(-1)  # [num_envs]
      # Position integration uses the MEASURED heading (most accurate)
      self._dr_pos[:, 0] = self._dr_pos[:, 0] + v * torch.cos(heading_now) * dt
      self._dr_pos[:, 1] = self._dr_pos[:, 1] + v * torch.sin(heading_now) * dt
      # Set heading directly (zero drift) – use copy_ to preserve tensor shape
      self._dr_heading.copy_(heading_now)
    else:
      # Legacy: integrate heading from angular velocity (drifts over time)
      w = ang_vel_z.detach().squeeze(-1)  # [num_envs]
      # Integrate position FIRST using the CURRENT heading (before update).
      self._dr_pos[:, 0] = self._dr_pos[:, 0] + v * torch.cos(self._dr_heading) * dt
      self._dr_pos[:, 1] = self._dr_pos[:, 1] + v * torch.sin(self._dr_heading) * dt
      # THEN integrate heading
      self._dr_heading = self._dr_heading + w * dt
      # Wrap heading to [-π, π] to prevent angle flip / numerical issues
      self._dr_heading = torch.atan2(
        torch.sin(self._dr_heading), torch.cos(self._dr_heading)
      )

    # Reset DR for terminated episodes
    if done is not None and done.any():
      self._dr_pos[done] = 0.0
      if measured_heading is not None:
        self._dr_heading[done] = measured_heading.detach().view(-1)[done]
      elif robot_yaw is not None:
        self._dr_heading[done] = robot_yaw[done]
      else:
        self._dr_heading[done] = 0.0
      # Reset key goal tracking
      if self._prev_key_goal_idx is not None:
        self._prev_key_goal_idx[done] = 0

  def reset_dr(
    self,
    env_ids: torch.Tensor | None = None,
    initial_heading: torch.Tensor | None = None,
  ) -> None:
    """Reset dead reckoning state for specific environments.
    重置指定环境的航位推算位移与偏航基准。

    Args:
      env_ids: Environment indices to reset. If None, reset all.
        需要重置的环境索引张量。若为 None 则全部重置。
      initial_heading: World-frame yaw angles to initialise DR heading.
        世界系初始偏航角。
    """
    if self._dr_pos is None or self._dr_heading is None:
      return
    if env_ids is None:
      self._dr_pos.zero_()
      if initial_heading is not None:
        self._dr_heading.copy_(initial_heading)
      else:
        self._dr_heading.zero_()
      # Reset key goal tracking
      if self._prev_key_goal_idx is not None:
        self._prev_key_goal_idx.zero_()
    else:
      self._dr_pos[env_ids] = 0.0
      if initial_heading is not None:
        self._dr_heading[env_ids] = initial_heading
      else:
        self._dr_heading[env_ids] = 0.0
      # Reset key goal tracking for these envs
      if self._prev_key_goal_idx is not None:
        self._prev_key_goal_idx[env_ids] = 0

  @staticmethod
  def project_yaw_rate(
    ang_vel_b: torch.Tensor,
    quat_w: torch.Tensor,
  ) -> torch.Tensor:
    """Project body-frame angular velocity to world-frame yaw rate.
    利用姿态四元数将机体坐标系下的三轴角速度投影计算为世界系垂直轴偏航角速度。

    数学公式：
      omega_world = R(q) @ omega_body
      yaw_rate = omega_world_z = 2(qx*qz - qw*qy)*wx + 2(qy*qz + qw*qx)*wy + (1 - 2(qx^2 + qy^2))*wz

    Args:
      ang_vel_b: [B, 3] body-frame angular velocity [ωx, ωy, ωz].
      quat_w: [B, 4] orientation quaternion in wxyz convention.

    Returns:
      [B, 1] world-frame yaw rate.
    """
    qw, qx, qy, qz = quat_w[:, 0], quat_w[:, 1], quat_w[:, 2], quat_w[:, 3]
    # Third row of rotation matrix R(q) applied to ω_body
    yaw_rate = (
      2.0 * (qx * qz - qw * qy) * ang_vel_b[:, 0]
      + 2.0 * (qy * qz + qw * qx) * ang_vel_b[:, 1]
      + (1.0 - 2.0 * (qx**2 + qy**2)) * ang_vel_b[:, 2]
    )
    return yaw_rate.unsqueeze(-1)  # [B, 1]


class SteeringExperienceBuffer:
  """Experience buffer for local planner training with importance sampling.
  用于局部规划器训练的时序经验回放缓冲区 (支持基于射线变化率与近距程度的重要性加权采样)。

  Stores sequences of (observation, target_correction, hidden_state) for
  training the recurrent network.
  存储 (observation, target_correction, hidden_state, done) 序列以供循环神经网络 (GRU) 进行 BPTT 训练。

  Key improvement / 核心优化：
  Samples with larger raycast changes (approaching or leaving obstacles) are
  more important and should be sampled more frequently.
  利用射线检测时序变化率与障碍物最小近距程度计算重要性采样权重，使网络对进出障碍物危险区的关键样本具有更高的采样概率。
  """

  def __init__(
    self,
    buffer_size: int,
    num_envs: int,
    obs_dim: int,
    hidden_dim: int,
    device: torch.device,
    raycast_dim: int = 64,
    raycast_offset: int = 25,  # heading(2) + joint_vel(23)
    target_dim: int = 2,
  ):
    """Initialize experience buffer with pre-allocated tensors.
    初始化预分配显存张量的经验回放缓冲区。

    Args:
      buffer_size: Time steps per environment / 每个环境保存的最大时序步数
      num_envs: Number of parallel environments / 并行仿真环境数量
      obs_dim: Observation vector dimension / 局部观测向量总维度
      hidden_dim: GRU hidden state dimension / 循环单元隐状态维度
      device: PyTorch tensor device / 张量计算设备
      raycast_dim: Total raycast range measurement dimension / 射线测距数据总维度
      raycast_offset: Starting index of raycast within obs / 射线数据在观测向量中的起始偏移量
      target_dim: Target prediction dimension (1 for yaw, 2 for yaw+vel) / 监督标签维度
    """
    self.buffer_size = buffer_size
    self.num_envs = num_envs
    self.obs_dim = obs_dim
    self.hidden_dim = hidden_dim
    self.device = device
    self.raycast_dim = raycast_dim
    self.raycast_offset = raycast_offset
    self.target_dim = target_dim

    # Circular buffer index / 环形队列写指针与满载标志
    self._write_idx = 0
    self._full = False

    # Observation buffer / 观测张量缓冲区: [T, N, obs_dim]
    self.obs_buffer = torch.zeros(
      (buffer_size, num_envs, obs_dim),
      device=device,
      dtype=torch.float32,
    )

    # Target buffer: [delta_yaw] (odom) or [delta_yaw, lin_vel] (legacy)
    # 监督目标缓冲区: 里程计模式下为 [delta_yaw]，传统模式下为 [delta_yaw, lin_vel]
    self.target_buffer = torch.zeros(
      (buffer_size, num_envs, target_dim),
      device=device,
      dtype=torch.float32,
    )

    # Hidden state buffer (for recurrent training)
    # GRU 隐状态序列缓冲区 (用于 BPTT 训练时初始化网络隐藏层)
    self.hidden_buffer = torch.zeros(
      (buffer_size, num_envs, hidden_dim),
      device=device,
      dtype=torch.float32,
    )

    # Done flag buffer (for sequence boundaries)
    # 回合终止标志缓冲区 (用于序列截断与因果掩码遮蔽)
    self.done_buffer = torch.zeros(
      (buffer_size, num_envs),
      device=device,
      dtype=torch.bool,
    )

    # Importance weight buffer based on raycast change rate
    # Higher weight = more likely to be sampled
    # 基于射线变化率与障碍物距离的重要性权重缓冲区 (权重越大概率越高)
    self.importance_buffer = torch.ones(
      (buffer_size, num_envs),
      device=device,
      dtype=torch.float32,
    )

    # Previous raycast for computing change rate
    # 前一时步射线测距向量 (用于微分计算测距变化率)
    self._prev_raycast: torch.Tensor | None = None

    self.step_count = 0

  def add(
    self,
    obs: torch.Tensor,
    target: torch.Tensor,
    hidden_state: torch.Tensor,
    done: torch.Tensor,
  ) -> None:
    """Add experience to buffer with importance weight based on raycast change.
    向缓冲区写入单步经验，并基于射线动态变化率与近距程度计算重要性采样权重。

    Args:
      obs: Local planner observation [num_envs, obs_dim] / 局部规划器输入观测
      target: Training targets [num_envs, 2]: [delta_yaw, lin_vel] / 教师监督目标
      hidden_state: Current hidden state [num_envs, hidden_dim] / 当前 GRU 隐状态
      done: Episode termination flags [num_envs] / 回合终止掩码
    """
    # Extract raycast from observation / 从观测向量中切片提取射线测距数据
    raycast_start = self.raycast_offset
    raycast_end = raycast_start + self.raycast_dim
    current_raycast = obs[:, raycast_start:raycast_end]

    # Compute importance weight based on raycast change AND proximity
    # 基于射线变化率 (动态导数) 与障碍物接近度 (静态极小值) 联合计算重要性权重
    if self._prev_raycast is not None:
      # Compute L1 change rate of raycast / 计算射线平均绝对变化率 (L1 范数)
      raycast_change = (current_raycast - self._prev_raycast).abs().mean(dim=-1)
      # Also consider large corrections as important / 考虑大偏航角修正样本的关键性
      correction_magnitude = target[:, 0].abs()  # delta_yaw magnitude
      # CRITICAL: Also consider raycast absolute value (proximity to obstacles)
      # When raycast values are small (close to wall), importance should be HIGH
      # Use min raycast value - smaller = closer to obstacle = more important
      # 关键指标: 提取射线极小值 (距离障碍物越近，权重越高)
      #
      # Due to camera euler (0, -π/2, 0), image columns map to robot
      # vertical: col 0 = 24° downward (always hits ground at ~1.8m),
      # col 7 = 24° upward.  Skip the first 3 downward-pointing columns
      # to get only horizontal/upward rays for clearance estimation.
      # 由于相机欧拉角 (0, -π/2, 0) 安装方式，图像列映射到底盘垂直俯仰:
      # 列 0 为向下 24° (常击中约 1.8 米处地面)，列 7 为向上 24°。
      # 跳过前 3 列俯视向下的射线，仅保留水平与仰视射线用于水平避障净空评估。
      #
      # For multi-group raycast (n3): reshape each 64-dim group to 8x8,
      # compute per-group min, then take the overall min across groups.
      # 针对多组射线特征 (例如三频段多组 n3=3*64=192): 将每组 64 维重构为 8x8 网格计算极小值
      num_envs = obs.shape[0]
      num_groups = self.raycast_dim // 64 if self.raycast_dim > 64 else 1
      _grid = current_raycast.reshape(num_envs * num_groups, 8, 8)
      _horiz = _grid[:, :, 3:]  # skip 3 ground-hitting cols / 跳过打在地面上的前 3 列
      _min_per_group = _horiz.reshape(num_envs * num_groups, -1).min(dim=-1).values
      # Aggregate across groups: [num_envs * num_groups] -> [num_envs, num_groups] -> min
      # 聚合各组最小测距值
      min_raycast = (
        _min_per_group.reshape(num_envs, num_groups).min(dim=-1).values
      )  # [num_envs]
      # Proximity importance: high when close to obstacles (small raycast)
      # min_raycast is normalised [0, 1] (max_distance ≈ 4 m).
      # threshold=0.5 → activate below ~2 m physical distance.
      # 接近度重要性加权: 当物理距离小于 2 米 (归一化值 < 0.5) 时线性激活
      proximity_importance = torch.clamp(1.0 - min_raycast / 0.5, 0.0, 1.0)
      # Extra boost when very close (< 0.5 m physical ≈ 0.125 normalised)
      # 极近距离 (< 0.5 米，归一化值 < 0.125) 赋予额外的 5.0 倍突发强化增益
      proximity_importance = proximity_importance + 5.0 * torch.clamp(
        1.0 - min_raycast / 0.125, 0.0, 1.0
      )

      # Goal-seeking importance: reward samples where correction is large
      # AND space is clear (open-space goal-seeking samples).
      # Without this, open-space samples (small raycast change, small
      # proximity) get very low importance and the network never learns
      # goal-seeking behaviour.
      # 目标追踪重要性: 当空间开阔且存在较大航向转角需求时赋予权重奖励，
      # 防止网络在空旷场景中因避障权重过低而遗忘朝向目标导航的策略能力
      open_space_mask = (min_raycast > 0.6).float()  # 1 when clearly open (> ~2.4 m)
      goal_seeking_importance = open_space_mask * (1.0 + 2.0 * correction_magnitude)

      # Combined importance: change rate + proximity + correction + goal-seeking
      # 综合重要性权重: 基础值 1.0 + 变化率增益 + 修正幅度增益 + 接近度增益 + 目标寻优增益
      importance = (
        1.0
        + 5.0 * raycast_change
        + 3.0 * correction_magnitude
        + 4.0 * proximity_importance
        + 3.0 * goal_seeking_importance
      )
    else:
      importance = torch.ones(self.num_envs, device=self.device)

    # Reset importance for done environments (episode boundaries are important)
    # 对触发环境 reset 的时步赋予固定权重 (保证剧烈重置边界的学习)
    importance[done] = 2.0

    self.obs_buffer[self._write_idx] = obs
    self.target_buffer[self._write_idx] = target
    self.hidden_buffer[self._write_idx] = hidden_state
    self.done_buffer[self._write_idx] = done
    self.importance_buffer[self._write_idx] = importance

    # Update previous raycast / 更新前一时步射线记录
    self._prev_raycast = current_raycast.clone()
    # Reset prev_raycast for done envs so next step doesn't compute change
    if done.any():
      # We can't easily reset only some envs, so we'll handle this differently
      # by setting importance=1 after done in next step (already done above)
      pass

    # Advance circular pointer / 推进环形写指针
    self._write_idx = (self._write_idx + 1) % self.buffer_size
    if self._write_idx == 0:
      self._full = True
    self.step_count += 1

  def is_ready(self, min_samples: int) -> bool:
    """Check if buffer has enough samples for training.
    检查缓冲区中累积的样本数是否已达到训练启动阈值。
    """
    return self.step_count >= min_samples

  def sample_sequences(
    self,
    batch_size: int,
    sequence_length: int,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample sequences for recurrent training with importance weighting.
    基于重要性概率分布采样时序序列，用于循环神经网络 (GRU) 的截断 BPTT 训练。

    Sequences starting at timesteps with higher raycast change rates
    are more likely to be sampled.
    射线变化率与障碍物接近度更高的时段将以更大概率被采选为序列起点。

    Args:
      batch_size: Number of sequences to sample / 采样的序列批大小
      sequence_length: Length of each sequence / 每个序列的时间步长

    Returns:
      Tuple of (obs, target, initial_hidden, mask)
      - obs: [batch_size, sequence_length, obs_dim]
      - target: [batch_size, sequence_length, 2]
      - initial_hidden: [batch_size, hidden_dim]
      - mask: [batch_size, sequence_length] valid timestep mask
    """
    max_start = (
      self.buffer_size - sequence_length
      if self._full
      else self._write_idx - sequence_length
    )

    if max_start <= 0:
      raise ValueError("Not enough data in buffer for the requested sequence length")

    # Compute importance weights for sequence starting points
    # Use mean importance over sequence as weight
    # 计算各候选起始位置整个序列时间窗口内的平均重要性权重
    weights_list = []
    for start_idx in range(max_start):
      indices = torch.arange(sequence_length, device=self.device) + start_idx
      # Mean importance over all envs and all timesteps in sequence
      seq_importance = self.importance_buffer[indices].mean()
      weights_list.append(seq_importance)

    weights = torch.stack(weights_list)
    # Normalize to probability distribution / 归一化为多项分布采样概率
    probs = weights / weights.sum()

    # Sample start indices with importance weighting / 多项分布抽样序列起始索引
    start_indices = torch.multinomial(probs, batch_size, replacement=True)

    # Gather sequences / 抽取序列切片
    obs_seqs = []
    target_seqs = []
    hidden_seqs = []
    masks = []

    for _i, start_idx in enumerate(start_indices):
      # Get sequence indices / 计算时序步切片索引
      indices = torch.arange(sequence_length, device=self.device) + start_idx.item()

      # Sample env with importance weighting too / 依据环境维度的重要性分布抽样环境索引
      env_importance = self.importance_buffer[indices].mean(dim=0)
      env_probs = env_importance / env_importance.sum()
      env_idx = torch.multinomial(env_probs, 1).item()

      obs_seqs.append(self.obs_buffer[indices, int(env_idx)])
      target_seqs.append(self.target_buffer[indices, int(env_idx)])
      hidden_seqs.append(self.hidden_buffer[int(start_idx.item()), int(env_idx)])

      # Create mask (valid until done) / 构建有效时间步掩码 (在 done 之后的时间步全置 0)
      done_flags = self.done_buffer[indices, int(env_idx)]
      mask = (~done_flags).float()
      # Propagate mask: once done, all subsequent steps are invalid
      # 递归级联掩码: 一旦当前时步触发 done，其后所有时步梯度反传全部遮蔽
      for j in range(1, sequence_length):
        mask[j] = mask[j] * mask[j - 1]
      masks.append(mask)

    obs = torch.stack(obs_seqs, dim=0)
    targets = torch.stack(target_seqs, dim=0)
    initial_hidden = torch.stack(hidden_seqs, dim=0)
    mask = torch.stack(masks, dim=0)

    return obs, targets, initial_hidden, mask

  def sample_batch(
    self,
    batch_size: int,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a simple batch with importance weighting.
    扁平化经验回放的重要性加权随机采样 (用于预热阶段或前馈单步更新)。

    Args:
      batch_size: Number of samples / 采样批量

    Returns:
      Tuple of (obs, target) / 采样得到的观测与监督目标张量元组
    """
    max_idx = self.buffer_size if self._full else self._write_idx

    # Flatten importance weights / 展平重要性权重矩阵并归一化
    flat_importance = self.importance_buffer[:max_idx].reshape(-1)
    probs = flat_importance / flat_importance.sum()

    # Sample with importance weighting / 多项分布抽样扁平索引
    flat_indices = torch.multinomial(probs, batch_size, replacement=True)

    # Convert flat indices to (time_idx, env_idx) / 将展平索引还原为二维网格坐标
    time_indices = flat_indices // self.num_envs
    env_indices = flat_indices % self.num_envs

    obs = self.obs_buffer[time_indices, env_indices]
    targets = self.target_buffer[time_indices, env_indices]

    return obs, targets


class LocalPlannerTrainer:
  """Trainer for the steering local planner.
  局部规划器模仿学习训练管理器。

  Trains the local planner to imitate the path planner's steering corrections
  using behavior cloning.
  通过行为克隆 (Behavior Cloning, BC) 监督训练局部规划循环网络，
  模仿全局路径规划器或几何避障引导给出的目标转向修正角 Δyaw (以及线速度 lin_vel)。
  """

  def __init__(
    self,
    cfg: LocalPlannerTrainerCfg,
    num_envs: int,
    device: torch.device,
    network: nn.Module | None = None,
  ):
    """Initialize local planner trainer.
    初始化局部规划器训练器，配置网络结构、优化器、调度器与经验回放缓冲区。

    Args:
      cfg: Trainer configuration parameters / 训练器超参数配置
      num_envs: Number of parallel simulation environments / 并行仿真环境数量
      device: PyTorch tensor computation device / 训练张量所在设备
      network: Optional pre-constructed network instance / 可选的预构建网络模型实例
    """
    self.cfg = cfg
    self.num_envs = num_envs
    self.device = device

    # --- Odometry mode: propagate to network config ---
    # 里程计模式适配: 仅预测转向角修正 (output_dim=1)，关闭关节速度输入
    if cfg.use_odometry:
      cfg.network_cfg.output_dim = 1
      cfg.network_cfg.odom_vel_dim = cfg.odom_vel_dim
      if not cfg.include_joint_vel:
        cfg.network_cfg.joint_vel_dim = 0

    # Calculate observation dimension / 计算局部规划器观测特征总维度
    num_raycast_groups = len(cfg.raycast_obs_names)
    total_raycast_dim = cfg.raycast_dim * num_raycast_groups
    effective_joint_vel_dim = cfg.joint_vel_dim if cfg.include_joint_vel else 0
    effective_odom_vel_dim = cfg.odom_vel_dim if cfg.use_odometry else 0
    self.obs_dim = (
      cfg.heading_dim
      + effective_odom_vel_dim
      + effective_joint_vel_dim
      + total_raycast_dim
      + cfg.goal_direction_dim
    )
    self.target_dim = 1 if cfg.use_odometry else 2

    # Create or use provided network / 构建或采用传入的局部规划网络 (CNN + GRU)
    if network is None:
      self.network = LocalPlannerNetwork(cfg.network_cfg).to(device)
    else:
      self.network = network.to(device)

    # Optimizer / 配置带有解耦权重衰减的 AdamW 优化器
    self.optimizer = torch.optim.AdamW(
      self.network.parameters(),
      lr=cfg.lr,
      weight_decay=cfg.weight_decay,
    )

    # Learning rate scheduler / 余弦退火学习率调度器
    self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
      self.optimizer,
      T_max=10000,
      eta_min=cfg.lr * 0.1,
    )

    # Experience buffer with importance weighting based on raycast change
    # 实例化具备重要性采样机制的经验回放缓冲区
    raycast_offset = cfg.heading_dim + effective_odom_vel_dim + effective_joint_vel_dim
    self.buffer = SteeringExperienceBuffer(
      buffer_size=cfg.buffer_size,
      num_envs=num_envs,
      obs_dim=self.obs_dim,
      hidden_dim=cfg.network_cfg.state_dim,
      device=device,
      raycast_dim=total_raycast_dim,
      raycast_offset=raycast_offset,
      target_dim=self.target_dim,
    )

    # Observation builder / 观测向量组装器
    self.obs_builder = LocalPlannerObservationBuilder(
      heading_dim=cfg.heading_dim,
      joint_vel_dim=cfg.joint_vel_dim,
      raycast_dim=cfg.raycast_dim,
      goal_direction_dim=cfg.goal_direction_dim,
      decision_dt=cfg.decision_dt,
      raycast_obs_names=cfg.raycast_obs_names,
      joint_vel_indices=cfg.joint_vel_indices,
      joint_vel_noise_std=cfg.joint_vel_noise_std,
      use_odometry=cfg.use_odometry,
      odom_vel_dim=cfg.odom_vel_dim,
      include_joint_vel=cfg.include_joint_vel,
    )

    # Hidden state for each environment / 每个并行环境维护独立的 GRU 循环隐藏状态
    self._hidden_states = torch.zeros(
      num_envs, cfg.network_cfg.state_dim, device=device
    )

    # Training statistics / 训练步数与统计追踪指标
    self.step_count = 0
    self.update_count = 0
    self.training_stats: dict[str, float] = {}
    self.best_loss = float("inf")

  def collect_experience(
    self,
    env: ManagerBasedRlEnv,
    obs_dict: dict[str, torch.Tensor],
    target: torch.Tensor,
    done: torch.Tensor,
    new_goal_mask: torch.Tensor | None = None,
  ) -> None:
    """Collect experience from environment step.
    在每个仿真决策步收集局部规划器的输入观测、监督目标与隐状态，存入经验回放池。

    Args:
      env: The RL environment / 强化学习向量化仿真环境
      obs_dict: Observation dictionary / 环境底层原始观测字典
      target: Training targets [num_envs, 2]: [delta_yaw, lin_vel] / 教师策略计算的修正目标
      done: Episode termination flags [num_envs] / 回合终止布尔标志
      new_goal_mask: Mask indicating which environments got new goals / 新目标分配布尔掩码
    """
    # Update initial goal if new goals were assigned / 当环境分配了新导航目标时更新起始基准点
    if new_goal_mask is not None:
      self.obs_builder.update_initial_goal(env, new_goal_mask)
    elif done.any():
      # On episode reset, consider it as a new goal / 回合终止重置时同样触发基准点更新
      self.obs_builder.update_initial_goal(env, done)

    # Detect key goal progression (Goal 1 → Goal 2) and re-init DR
    # 检测多阶段目标切换事件 (例如中途路标通过) 并重置航位推算 (DR)
    self.obs_builder.check_key_goal_change(env)

    # Build local planner observation / 组装局部规划网络输入特征向量
    local_planner_obs = self.obs_builder.build(env, obs_dict)

    # Teacher forcing: replace goal direction with GT + noise.
    # In odometry mode, goal direction is already odom-derived (near GT),
    # so we add smaller noise calibrated for odom drift.
    # In DR mode, this breaks the chicken-and-egg dependency between
    # pred_lin_vel accuracy and DR quality.
    # 教师强制机制 (Teacher Forcing): 用加噪真实目标向量替换累积推算的目标向量
    # 在航位推算模式下，能打破“线速度预测精度差导致航位推算发散，进而导致输入目标方向错误”的死锁闭环。
    if self.cfg.use_gt_goal_inputs or self.cfg.use_odometry:
      if self.cfg.use_odometry:
        bearing_noise = self.cfg.odom_bearing_noise_std
        distance_noise = self.cfg.odom_distance_noise_frac
      else:
        bearing_noise = self.cfg.gt_bearing_noise_std
        distance_noise = self.cfg.gt_distance_noise_frac

      true_bearing, true_distance = self.obs_builder.compute_true_bearing_distance(env)
      if true_bearing is not None and true_distance is not None:
        # Bearing noise (radians) / 注入方位角高斯噪声 (弧度)
        if bearing_noise > 0:
          noise_b = torch.randn_like(true_bearing) * bearing_noise
        else:
          noise_b = torch.zeros_like(true_bearing)
        noisy_bearing = true_bearing + noise_b
        noisy_bearing = torch.atan2(torch.sin(noisy_bearing), torch.cos(noisy_bearing))

        # Distance noise (proportional to distance, with absolute floor)
        # 注入与实际距离成比例的测距噪声 (设定最小底限)
        if distance_noise > 0:
          noise_std_d = (true_distance * distance_noise).clamp(min=0.05)
          noise_d = torch.randn_like(true_distance) * noise_std_d
        else:
          noise_d = torch.zeros_like(true_distance)
        noisy_distance = (true_distance + noise_d).clamp(min=0.1)

        # Build 4D goal direction from noisy bearing and distance
        # 重新合成加噪后的 4 维目标方位特征: [dx_scaled, dy_scaled, cos(θ), sin(θ)]
        cos_b = torch.cos(noisy_bearing)  # [B, 1]
        sin_b = torch.sin(noisy_bearing)  # [B, 1]
        dx_scaled = noisy_distance * cos_b / 10.0
        dy_scaled = noisy_distance * sin_b / 10.0

        # Replace last 4 dims with GT-derived 4D goal direction
        # 替换观测向量末尾的 4 维目标方向切片
        local_planner_obs = local_planner_obs.clone()
        local_planner_obs[:, -4:] = torch.cat(
          [dx_scaled, dy_scaled, cos_b, sin_b], dim=-1
        )

    # Add to buffer / 将经验样本追加至回放缓冲区
    self.buffer.add(
      obs=local_planner_obs,
      target=target,
      hidden_state=self._hidden_states.clone(),
      done=done,
    )

    # Update hidden state (forward through network)
    # 前向计算当前步输出，并更新 GRU 隐状态
    with torch.no_grad():
      output, new_hidden = self.network(
        local_planner_obs,
        self._hidden_states,
        return_hidden=True,
      )
      self._hidden_states = new_hidden

      # Feed velocity back to obs_builder for dead reckoning
      # (no-op in odometry mode — obs_builder.update_dr returns immediately)
      # 将速度反馈给航位推算积分器 (里程计模式下直接返回)
      robot = env.scene["robot"]
      # Compute world-frame yaw from quaternion (always needed for done-reset)
      # 从基座四元数解析世界坐标系真实偏航角 yaw
      robot_quat = robot.data.root_link_quat_w
      robot_yaw = torch.atan2(
        2.0
        * (robot_quat[:, 0] * robot_quat[:, 3] + robot_quat[:, 1] * robot_quat[:, 2]),
        1.0 - 2.0 * (robot_quat[:, 2] ** 2 + robot_quat[:, 3] ** 2),
      )

      # Determine yaw rate source for DR heading integration
      # 确定用于航位推算积分的偏航角速度数据源
      if self.cfg.use_projected_yaw_rate:
        ang_vel_for_dr = LocalPlannerObservationBuilder.project_yaw_rate(
          robot.data.root_link_ang_vel_b, robot_quat
        )  # [B, 1] world yaw rate
      else:
        ang_vel_for_dr = robot.data.root_link_ang_vel_b[:, 2:3]  # body z

      if self.cfg.use_measured_velocity:
        # Use measured velocity from state estimator (less drift)
        # 使用状态估计器测量的线速度 (漂移较小)
        dr_vel = robot.data.root_link_lin_vel_b[:, 0:1]  # [B, 1]
      elif self.network.cfg.output_dim >= 2:
        # Use network's predicted velocity (legacy)
        # 使用神经网络自身预测的线速度 (传统模式)
        dr_vel = output[:, 1:2]
      else:
        # Odometry mode: no pred_lin_vel output, use measured as fallback
        # 里程计模式降级回退
        dr_vel = robot.data.root_link_lin_vel_b[:, 0:1]

      if self.cfg.use_ahrs_heading:
        # Use AHRS heading – no integration drift
        # 采用板载 AHRS 绝对航向角，消除积分漂移
        self.obs_builder.update_dr(
          dr_vel,
          ang_vel_for_dr,
          done,
          robot_yaw,
          measured_heading=robot_yaw,
        )
      else:
        # Legacy: integrate angular velocity (heading drifts)
        # 传统梯形积分模式
        self.obs_builder.update_dr(dr_vel, ang_vel_for_dr, done, robot_yaw)

    # Reset hidden state for done environments
    # 对终止环境重置 GRU 隐藏状态
    if done.any():
      self._hidden_states[done] = 0.0

    self.step_count += 1

    self.step_count += 1

  def update(self) -> dict[str, float] | None:
    """Perform training update if ready.
    若满足训练更新条件，执行一步 BPTT 反向传播梯度更新。

    Returns:
      Training statistics if update was performed, None otherwise.
      若执行了更新则返回包含各项损失与指标的字典，否则返回 None。
    """
    # Check if ready for update / 检查预热步数、更新周期与数据充足性
    if self.step_count < self.cfg.warmup_steps:
      return None
    if self.step_count % self.cfg.update_interval != 0:
      return None
    if not self.buffer.is_ready(self.cfg.batch_size * 2):
      return None

    self.network.train()

    # Sample batch / 从经验缓冲区中采样时序数据
    try:
      obs, targets, initial_hidden, mask = self.buffer.sample_sequences(
        batch_size=self.cfg.batch_size,
        sequence_length=self.cfg.sequence_length,
      )
    except ValueError:
      # Not enough data yet / 数据不足以展开完整时序时降级为单步独立采样
      obs, targets = self.buffer.sample_batch(self.cfg.batch_size)
      mask = None
      initial_hidden = None

    # Forward pass / 前向传播计算多时步预测输出
    if initial_hidden is not None and mask is not None:
      # Sequential training / 截断 BPTT 循环神经网络训练
      batch_size, seq_len = obs.shape[:2]
      hidden = initial_hidden

      predictions = []
      for t in range(seq_len):
        pred, hidden = self.network(obs[:, t], hidden, return_hidden=True)
        predictions.append(pred)

      predictions = torch.stack(predictions, dim=1)  # [B, T, output_dim]

      # Main task loss: delta_yaw prediction
      # 主任务损失: 目标偏航角转向修正误差 (MSE)
      yaw_pred = predictions[:, :, 0:1]
      yaw_target = targets[:, :, 0:1]
      correction_loss = ((yaw_pred - yaw_target) ** 2 * mask.unsqueeze(-1)).sum()
      correction_loss = correction_loss / (mask.sum() + 1e-8)

      # Auxiliary loss: linear velocity prediction (disabled in odom mode)
      # 辅助任务损失: 机体前向线速度预测误差 (里程计模式下禁用)
      if predictions.shape[-1] >= 2 and targets.shape[-1] >= 2:
        vel_pred = predictions[:, :, 1:2]
        vel_target = targets[:, :, 1:2]
        vel_pred_loss = ((vel_pred - vel_target) ** 2 * mask.unsqueeze(-1)).sum()
        vel_pred_loss = vel_pred_loss / (mask.sum() + 1e-8)
      else:
        vel_pred_loss = torch.tensor(0.0, device=self.device)

      # Smoothness loss (only on delta_yaw)
      # 时序平滑度正则化损失: 惩罚前后两帧偏航角修正的高频抖动
      # $\mathcal{L}_{smooth} = \frac{1}{T-1} \sum_{t=1}^{T-1} (\Delta \psi_t - \Delta \psi_{t-1})^2$
      yaw_diff = yaw_pred[:, 1:] - yaw_pred[:, :-1]
      smoothness_loss = (yaw_diff**2 * mask[:, 1:].unsqueeze(-1)).sum()
      smoothness_loss = smoothness_loss / (mask[:, 1:].sum() + 1e-8)

      # -- Proximity loss: amplify yaw error near obstacles ----------------
      # 距离感知强化损失: 在贴近障碍物危险区域时放大偏航角转向预测误差
      # Extract raycast from obs: [B, T, obs_dim] → [B, T, raycast_total]
      rc_start = self.buffer.raycast_offset
      rc_end = rc_start + self.buffer.raycast_dim
      raycast_seq = obs[:, :, rc_start:rc_end]  # [B, T, raycast_dim]
      num_groups = self.buffer.raycast_dim // 64 if self.buffer.raycast_dim > 64 else 1
      B, T = raycast_seq.shape[:2]
      # Reshape to per-group 8x8, skip 3 ground-hitting columns (same as
      # importance weighting logic), then take min across horizontal rays.
      # 跳过前 3 列地面反射射线，提取水平避障最小测距
      _grid = raycast_seq.reshape(B * T * num_groups, 8, 8)
      _horiz = _grid[:, :, 3:]  # skip 3 downward cols
      _flat_min = _horiz.reshape(B * T * num_groups, -1).min(dim=-1).values
      # Aggregate across groups → [B, T]
      min_ray = _flat_min.reshape(B, T, num_groups).min(dim=-1).values
      # Proximity weight: 1 when near real wall, 0 when far or occluded.
      # Near-field occlusion DR injects ~0.005–0.020 normalised values to
      # simulate the robot's own body blocking rays.  These are NOT real
      # obstacles, so zero out prox_w entirely when min_ray < floor.
      # 近场遮挡域随机化会注入极小虚假测距 (模拟机体自遮挡)，通过 floor 阈值滤除
      real_obstacle = (min_ray >= self.cfg.proximity_raycast_floor).float()
      prox_w = torch.clamp(1.0 - min_ray / self.cfg.proximity_loss_threshold, 0.0, 1.0)
      prox_w = prox_w * real_obstacle
      yaw_err_sq = (yaw_pred - yaw_target) ** 2  # [B, T, 1]
      proximity_loss = (yaw_err_sq.squeeze(-1) * prox_w * mask).sum()
      proximity_loss = proximity_loss / (mask.sum() + 1e-8)

    else:
      # Non-sequential training / 非时序单步独立回归
      predictions = self.network(obs)
      correction_loss = nn.functional.mse_loss(predictions[:, 0:1], targets[:, 0:1])
      if predictions.shape[-1] >= 2 and targets.shape[-1] >= 2:
        vel_pred_loss = nn.functional.mse_loss(predictions[:, 1:2], targets[:, 1:2])
      else:
        vel_pred_loss = torch.tensor(0.0, device=self.device)
      smoothness_loss = torch.tensor(0.0, device=self.device)
      proximity_loss = torch.tensor(0.0, device=self.device)

    # Total loss / 综合多任务损失计算
    # -- curriculum learning: per-task weight schedule ---------------------
    w_vel, w_corr = self._curriculum_weights()

    # In odom mode, use odom-specific loss weights
    # 里程计模式下应用专用的平滑度与近距损失超参数
    if self.cfg.use_odometry:
      smoothness_w = self.cfg.odom_smoothness_loss_weight
      proximity_w = self.cfg.odom_proximity_loss_weight
      vel_pred_w = 0.0  # no velocity prediction in odom mode
    else:
      smoothness_w = self.cfg.smoothness_loss_weight
      proximity_w = self.cfg.proximity_loss_weight
      vel_pred_w = self.cfg.vel_pred_loss_weight

    total_loss = (
      self.cfg.correction_loss_weight * w_corr * correction_loss
      + vel_pred_w * w_vel * vel_pred_loss
      + smoothness_w * w_corr * smoothness_loss
      + proximity_w * w_corr * proximity_loss
    )

    # Backward pass / 反向传播计算参数梯度
    self.optimizer.zero_grad()
    total_loss.backward()

    # Gradient clipping / 梯度范数裁剪，防止 RNN 梯度爆炸
    torch.nn.utils.clip_grad_norm_(
      self.network.parameters(),
      self.cfg.grad_clip,
    )

    self.optimizer.step()
    self.scheduler.step()

    self.network.eval()
    self.update_count += 1

    # ---- Compute detailed diagnostic metrics (no grad) ----
    # 计算无梯度诊断统计量 (RMSE 均方根误差)
    with torch.no_grad():
      vel_rmse = (
        vel_pred_loss.sqrt()
        if isinstance(vel_pred_loss, torch.Tensor)
        else torch.tensor(vel_pred_loss).sqrt()
      )
      yaw_rmse = (
        correction_loss.sqrt()
        if isinstance(correction_loss, torch.Tensor)
        else torch.tensor(correction_loss).sqrt()
      )

    # Update statistics / 记录训练指标日志
    self.training_stats = {
      "loss": total_loss.item(),
      "correction_loss": correction_loss.item(),
      "vel_pred_loss": vel_pred_loss.item(),
      "smoothness_loss": smoothness_loss.item(),
      "proximity_loss": proximity_loss.item(),
      "lr": self.optimizer.param_groups[0]["lr"],
      "cur_w_vel": w_vel,
      "cur_w_corr": w_corr,
      # Diagnostic RMSE metrics
      "vel_rmse": vel_rmse.item(),
      "yaw_rmse": yaw_rmse.item(),
    }

    # Track best loss / 追踪历史最低训练损失
    if total_loss.item() < self.best_loss:
      self.best_loss = total_loss.item()

    return self.training_stats

  def _curriculum_weights(self) -> tuple[float, float]:
    """Compute per-task curriculum scaling factors.
    计算各任务阶段的课程学习权重调度因子。

    Returns ``(w_vel, w_corr)`` each in [0, 1]:

    - **Phase 1** (update 0 … p1):  w_vel=1, w_corr=0
      → Only velocity estimation is trained.  The hidden state learns to
        map joint velocities → body linear velocity.
      阶段一: 仅训练线速度估计，使 GRU 隐状态建立从关节角速度到机体线速度的映射能力。
    - **Phase 2** (p1 … p1+p2):  w_vel=1, w_corr ramps 0→1
      → Correction (delta_yaw) and smoothness losses are linearly
        introduced.  The network learns obstacle-avoiding steering
        using goal bearing / distance computed analytically from the
        velocity it already knows.
      阶段二: 线性提升偏航角修正与平滑损失权重，引导模型学习基于自解算航向的局部几何避障。
    - **Phase 3** (after p1+p2):  all = 1
      → All losses at full configured weight.
      阶段三: 所有损失全权重联合优化。

    In odometry mode, curriculum is disabled (all weights = 1 from start)
    because there is no velocity estimation chicken-and-egg problem.
    里程计模式下直接绕过了速度估计依赖，因此课程学习自动旁路并全程采用 1.0 权重。
    """
    # Odometry mode: no curriculum needed
    if self.cfg.use_odometry:
      return 1.0, 1.0

    p1 = self.cfg.curriculum_phase1_updates
    p2 = self.cfg.curriculum_phase2_updates
    u = self.update_count

    if p1 + p2 <= 0:
      return 1.0, 1.0  # curriculum disabled

    # vel: always on (enabled from update 0)
    w_vel = 1.0

    # correction: ramp during phase 2
    if u < p1:
      w_corr = 0.0
    elif u < p1 + p2:
      w_corr = (u - p1) / max(p2, 1)
    else:
      w_corr = 1.0

    return w_vel, w_corr

  def save(self, save_dir: str, filename: str) -> str:
    """Save the trained network.
    序列化保存训练完成的网络权重、优化器与训练状态检查点。

    Args:
      save_dir: Directory to save to / 存储目标目录
      filename: Filename for the checkpoint / 检查点文件名

    Returns:
      Full path to saved file / 保存文件的绝对路径字符串
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    filepath = save_path / filename

    # Save full state / 写入权重字典与超参配置
    torch.save(
      {
        "network_state_dict": self.network.state_dict(),
        "optimizer_state_dict": self.optimizer.state_dict(),
        "scheduler_state_dict": self.scheduler.state_dict(),
        "config": self.cfg,
        "step_count": self.step_count,
        "update_count": self.update_count,
        "best_loss": self.best_loss,
      },
      filepath,
    )

    return str(filepath)

  # ------------------------------------------------------------------
  # Checkpoint compatibility helpers
  # 检查点兼容性与局部权重加载辅助函数
  # ------------------------------------------------------------------

  def _filter_ckpt_for_shape(
    self, ckpt_sd: dict[str, torch.Tensor]
  ) -> dict[str, torch.Tensor]:
    """Return a state-dict safe to pass to ``load_state_dict(strict=False)``.
    对检查点状态字典进行形状比对与部分维度切片适配，避免严格对齐失败。

    ``strict=False`` skips missing / unexpected *keys* but still raises on
    shape mismatches for the **same** key.  This helper detects those
    mismatches, partially copies the overlapping slice, and returns a
    filtered dict that will load cleanly.
    """
    model_sd = self.network.state_dict()
    filtered: dict[str, torch.Tensor] = {}

    for key, ckpt_val in ckpt_sd.items():
      if key not in model_sd:
        continue
      model_val = model_sd[key]
      if ckpt_val.shape == model_val.shape:
        filtered[key] = ckpt_val
      else:
        print(
          f"[WARN] Partial load '{key}': ckpt {list(ckpt_val.shape)} → "
          f"model {list(model_val.shape)}"
        )
        slices = tuple(
          slice(0, min(c, m))
          for c, m in zip(ckpt_val.shape, model_val.shape, strict=False)
        )
        model_val[slices] = ckpt_val[slices]
        filtered[key] = model_val

    return filtered

  def load(self, checkpoint_path: str) -> None:
    """Load a saved checkpoint.
    从磁盘反序列化并加载预训练检查点。

    Args:
      checkpoint_path: Path to the checkpoint file / 检查点权重文件路径
    """
    checkpoint = load_local_planner_checkpoint(
      checkpoint_path,
      map_location=self.device,
    )

    missing, unexpected = self.network.load_state_dict(
      self._filter_ckpt_for_shape(checkpoint["network_state_dict"]), strict=False
    )
    if missing:
      print(
        f"[WARN] Missing keys in checkpoint (new layers use random init): {missing}"
      )
    if unexpected:
      print(f"[WARN] Unexpected keys in checkpoint: {unexpected}")
    self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    self.step_count = checkpoint.get("step_count", 0)
    self.update_count = checkpoint.get("update_count", 0)
    self.best_loss = checkpoint.get("best_loss", float("inf"))

    print(f"Loaded checkpoint from {checkpoint_path}")
    print(f"  Step count: {self.step_count}")
    print(f"  Update count: {self.update_count}")
    print(f"  Best loss: {self.best_loss:.6f}")

  def print_stats(self) -> None:
    """Print training statistics.
    在终端格式化输出当前步数、课程阶段、损失细项与学习率指标。
    """
    if not self.training_stats:
      return

    s = self.training_stats
    w_corr = s.get("cur_w_corr", 1.0)

    # Determine curriculum phase label / 解析当前所处的课程阶段描述
    p1 = self.cfg.curriculum_phase1_updates
    p2 = self.cfg.curriculum_phase2_updates
    u = self.update_count
    if u <= p1:
      phase = f"P1-vel ({u}/{p1})"
    elif u <= p1 + p2:
      phase = f"P2-yaw ({u - p1}/{p2} w={w_corr:.2f})"
    else:
      phase = "Full"

    print(
      f"[LocalPlanner] Step {self.step_count:6d} | "
      f"Update {self.update_count:4d} | "
      f"{phase} | "
      f"Loss: {s['loss']:.4f} | "
      f"Yaw: {s['correction_loss']:.4f} | "
      f"Vel: {s['vel_pred_loss']:.4f} | "
      f"Smooth: {s['smoothness_loss']:.4f} | "
      f"Prox: {s.get('proximity_loss', 0.0):.4f} | "
      f"LR: {s['lr']:.6f}"
    )

  def should_save(self) -> bool:
    """Check if model should be saved (periodic saving).
    检查当前更新步数是否到达周期性保存间隔。
    """
    return self.update_count > 0 and self.update_count % self.cfg.save_interval == 0

  def reset_hidden_states(self, mask: torch.Tensor | None = None) -> None:
    """Reset hidden states for specified environments.
    将指定环境或全部环境的 GRU 隐藏状态清零复位。

    Args:
      mask: Boolean mask indicating which environments to reset.
            If None, reset all environments.
            指定重置环境的布尔掩码；若为 None 则全部重置。
    """
    if mask is None:
      self._hidden_states.zero_()
    else:
      self._hidden_states[mask] = 0.0
