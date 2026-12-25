"""Runtime inference for the steering local planner.
转向局部规划器的在线实时推理与指令修正模块。

架构概述：
本模块运行经过离线/在线模仿学习训练好的局部规划器神经网络，替代全局路径规划器，
直接输出用于机器人航向控制的 `delta_yaw` 偏航转向指令。

网络输出 2 维控制向量: [delta_yaw, pred_lin_vel]
1. `delta_yaw`: 作为高频航向控制量输入底层步态策略。
2. `pred_lin_vel`: 反馈至解析航位推算器 (Dead Reckoning, DR)，结合 IMU 航向角积分出机体在目标系下的当前相对位置，
   以纯本体闭环推演下一步所需的相对目标方位角 (goal bearing) 与距离 (goal distance)。

核心功能特性：
- 实时 delta_yaw 输出与饱和截断 (默认 [-1.7453, 1.7453] rad，约 ±100°)。
- 基于 DR 状态机自适应计算下一时刻的 4 维目标方位特征向量。
- 循环隐状态 (GRU hidden states) 的生命周期维护与跨回合重置。
- 一阶指数平滑滤波 (Exponential Moving Average) 与死区抑制。
- 与环境命令管理器无缝集成 (LocalPlannerCommandModifier)。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from mjlab.tasks.steering.local_planner_checkpoint_compat import (
  load_local_planner_checkpoint,
)
from mjlab.tasks.steering.local_planner_trainer import (
  G1_LOCAL_PLANNER_JOINT_VEL_INDICES,
  LocalPlannerObservationBuilder,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass
class LocalPlannerInferenceCfg:
  """Configuration for local planner inference.
  局部规划器推理运行时参数配置类。
  """

  # Correction parameters / 指令修正与平滑参数
  max_correction: float = 1.7453
  """Maximum delta_yaw correction in radians. Must match the network's
  max_yaw_correction (1.7453 rad ≈ 100°) to avoid clipping trained output.
  最大偏航修正角弧度 (默认 1.7453 rad ≈ 100°)，须与训练配置严格一致。
  """

  smoothing_alpha: float = 0.3
  """Exponential smoothing factor (0 = no smoothing, 1 = max smoothing).
  一阶指数滑动平均滤波系数 (0 表示无平滑即时响应，1 表示完全保持旧值)。
  """

  activation_threshold: float = 0.0
  """Minimum correction magnitude to apply (for deadband). Set to 0 to disable.
  死区阈值：绝对值小于此阈值的微小转向修正归零，消除平直行走时的航向抖颤。
  """

  # Confidence-based gating / 置信度门控
  use_confidence_gating: bool = False
  """Use confidence output to gate corrections.
  是否根据网络预测的置信度进行动作门控。
  """

  confidence_threshold: float = 0.5
  """Minimum confidence to apply correction.
  应用避障修正所需的最低置信度阈值。
  """

  # Observation configuration (must match training) / 观测项配置
  raycast_dim: int = 64
  """Dimension of a single raycast observation (8x8 = 64).
  单目射线检测网格维度 (8x8 = 64)。
  """

  raycast_obs_names: tuple[str, ...] = ("raycast",)
  """Observation key names for raycast groups.
  Single camera: ("raycast",)
  Three cameras: ("raycast", "raycast_left", "raycast_right")
  射线传感器观测键名称元组 (单目为 ("raycast",)，三目全景为 ("raycast", "raycast_left", "raycast_right"))。
  """

  heading_dim: int = 2
  """Dimension of robot heading from IMU quaternion: [cos_yaw, sin_yaw].
  Drift-free absolute orientation with no wrapping discontinuity.
  来自 IMU 四元数的基座朝向连续三角函数编码维度 (2 维)。
  """

  joint_vel_dim: int = 23
  """Dimension of joint velocities from motor encoders (23 for G1).
  Includes legs (12) + waist (3) + both upper arms (4+4).
  电机编码器关节角速度维度 (23 自由度)。
  """

  joint_vel_indices: tuple[int, ...] | None = G1_LOCAL_PLANNER_JOINT_VEL_INDICES
  """Indices into robot.data.joint_vel to select. When None, falls back to
  simple truncation [:joint_vel_dim]. Use G1_LOCAL_PLANNER_JOINT_VEL_INDICES for G1.
  从机器人关节速度数组中选取的索引映射序列。
  """

  goal_direction_dim: int = 4
  """Dimension of goal direction vector: [dx_scaled, dy_scaled, cos_bearing, sin_bearing].
  机体局部坐标系下的目标方向特征向量维度 (4 维)。
  """

  decision_dt: float = 0.02
  """Decision timestep for DR integration (1 / policy_freq). Default 50 Hz.
  航位推算积分决策时间步 (默认 0.02s，对应 50Hz 控制频率)。
  """

  # Observation noise – sim-to-real robustness / 观测噪声注入（提升 Sim2Real 鲁棒性）
  joint_vel_noise_std: float = 1.5
  """Std of uniform symmetric noise added to joint velocities during inference (rad/s).
  Matches the training noise range to avoid distribution shift on real hardware.
  推理时注入关节速度的均匀对称噪声标准差 (rad/s)，对齐实机编码器量化噪声。
  """

  # --- DR sensor source / 航位推算传感器源配置 ---
  use_measured_velocity: bool = False
  """Use measured forward velocity from the state estimator (leg kinematics
  + IMU fusion) instead of the network's pred_lin_vel for DR position.
  是否使用状态估计器测得的物理前向线速度代替网络预测的 pred_lin_vel。
  """

  use_ahrs_heading: bool = True
  """Use AHRS (IMU orientation → yaw) for DR heading instead of integrating angular velocity.
  Eliminates heading drift during turns.
  是否直接采用 IMU AHRS 解算的绝对偏航角作为 DR 航向（消除角速度积分漂移）。
  """

  use_projected_yaw_rate: bool = False
  """Project body-frame angular velocity to world yaw rate using IMU
  quaternion before DR heading integration. Corrects heading error when pitching/rolling.
  在进行角速度积分时，是否通过 IMU 四元数将机体三轴角速度投影到世界系垂直轴。
  """

  # --- Goal-seeking gate (inference-time only) / 目标导向解析门控 ---
  use_goal_seeking_gate: bool = False
  """Enable goal-seeking gate at inference time.
  是否开启推理阶段的解析目标导向门控融合。
  """

  goal_seek_gain: float = 0.8
  """P-controller gain: goal_yaw = clamp(bearing * gain, -max, max).
  目标跟踪纯比例控制器增益。
  """

  raycast_max_distance: float = 4.0
  """Max raycast sensor distance (m). Observations are normalised to [0, 1].
  射线传感器最大量程距离 (4.0 米)。
  """

  gate_clearance_threshold: float = 3.8
  """Raycast distance (m) below which avoidance dominates.
  Above this threshold the gate opens toward goal-seeking.
  避障门控净空距离阈值 (米)：测距小于该阈值时以避障网络修正为主，大于该阈值时转向目标追踪。
  """

  gate_scale: float = 3.0
  """Sigmoid steepness. Larger = sharper transition.
  门控 Sigmoid 函数过渡平滑度斜率。
  """

  gate_raycast_quantile: float = 0.5
  """Quantile (0–1) of all raycast distances used for gate clearance.
  计算空间净空时采样的射线距离分位数 (中位数 0.5)。
  """

  # --- Odometry mode / 里程计导航模式 ---
  use_odometry: bool = False
  """Enable odometry mode. When True the network outputs 1D (delta_yaw only),
  DR is disabled, and goal direction is computed from odometry position.
  是否启用里程计模式 (关闭内部 DR 积分，直接使用里程计测量定位)。
  """

  odom_vel_dim: int = 0
  """Dimension of odometry velocity observation (2 when use_odometry).
  里程计机体速度特征维度 (启用时为 2)。
  """

  include_joint_vel: bool = True
  """Include joint velocities in observations. Typically False in odom mode.
  观测中是否包含关节角速度。
  """

  enable_odom_goal_noise: bool = True
  """Add small Gaussian noise to odometry-mode goal direction at inference.
  里程计模式下是否在测试时注入微量高斯噪声以模拟真实定位波动。
  """

  odom_bearing_noise_std: float = 0.06
  """Std of Gaussian noise added to odom-derived bearing in radians.
  里程计方位角的高斯噪声标准差 (弧度)。
  """

  odom_distance_noise_frac: float = 0.03
  """Distance noise std as a fraction of odom-derived goal distance.
  目标距离乘性噪声比例系数。
  """

  odom_distance_noise_min: float = 0.05
  """Minimum std in metres for odom-derived distance noise.
  目标距离加性噪声最小标准差 (米)。
  """


@dataclass
class LocalPlannerMetrics:
  """Metrics for local planner inference monitoring.
  局部规划器在线推理监控指标结构体。
  """

  correction_magnitude: float = 0.0
  """Average correction magnitude (post-clamp).
  限幅后的平均转向修正幅度。
  """

  raw_correction: float = 0.0
  """Raw correction value before smoothing/clamping (delta_yaw, dim 0).
  滤波与限幅前的网络原始偏航输出值。
  """

  smoothed_correction: float = 0.0
  """Smoothed correction value before clamping.
  指数平滑后、限幅前的偏航修正值。
  """

  full_output: tuple[float, float] = (0.0, 0.0)
  """Full 2D network output: (delta_yaw, pred_lin_vel).
  网络完整的 2 维原始输出元组：(偏航修正量, 预测线速度)。
  """

  correction_count: int = 0
  """Number of corrections applied.
  触发有效修正的环境数量计数。
  """

  confidence_mean: float = 0.0
  """Average confidence value.
  网络预测置信度平均值。
  """

  hidden_state_norm: float = 0.0
  """Average hidden state norm.
  时序循环隐状态的平均 L2 范数。
  """

  goal_seek_gate: float = 0.0
  """Current gate value: 1 = avoidance mode, 0 = goal-seeking mode.
  当前门控融合权重：1 表示全避障，0 表示全追踪目标。
  """

  goal_seek_yaw: float = 0.0
  """Analytical goal-seeking delta_yaw (before gating).
  解析目标追踪控制器输出的偏航修正角度。
  """

  avoidance_yaw: float = 0.0
  """Network avoidance delta_yaw (before gating).
  神经网络避障分支输出的偏航修正角度。
  """


class LocalPlannerInference:
  """Runtime inference for the steering local planner.
  转向局部规划器的在线推理执行引擎。

  This class manages the runtime inference of the local planner network as a
  navigation planner. The network directly outputs delta_yaw commands for
  the Actor, replacing the path planner's heading command.
  本类管理局部规划器网络的实时推理过程。网络直接输出 delta_yaw 偏航角指令给底层 Actor 步态策略，
  取代传统全局路径规划器给出的粗粒度航向。

  The network outputs [delta_yaw, pred_lin_vel].
  - delta_yaw (dim 0) is used for steering.
  - pred_lin_vel (dim 1) feeds back into analytic dead reckoning to
    compute goal bearing and distance for the next observation.
  网络输出 [delta_yaw, pred_lin_vel]：
  - delta_yaw (维度 0)：用于机器人高频转向。
  - pred_lin_vel (维度 1)：反馈给机载航位推算器 (DR)，闭环积分更新下一步的目标朝向角与距离。

  Post-processing / 后处理流程：
  - 指数滑动平均滤波 (Smoothing)
  - 抑制微小抖动的死区滤波 (Deadband)
  - 置信度门控与解析目标导向融合 (Goal-seeking Gate Blending)
  """

  def __init__(
    self,
    cfg: LocalPlannerInferenceCfg,
    local_planner_network: nn.Module,
    device: torch.device | str = "cuda",
  ):
    """Initialize local planner runtime inference engine.
    初始化局部规划器在线推理引擎。

    Args:
      cfg: Inference configuration.
        推理参数配置对象。
      local_planner_network: Trained neural network model.
        训练完成的局部规划器神经网络模型。
      device: Computation device ('cpu', 'cuda', etc.).
        推理计算设备。
    """
    self.cfg = cfg
    self.device = torch.device(device)

    # Local planner network
    self.local_planner_network = local_planner_network.to(self.device)
    self.local_planner_network.eval()

    # State management
    self._hidden_states: torch.Tensor | None = None
    self._prev_correction: torch.Tensor | None = None
    self._num_envs: int | None = None

    # Observation builder
    _jv_dim = (
      0 if (cfg.use_odometry and not cfg.include_joint_vel) else cfg.joint_vel_dim
    )
    self.obs_builder = LocalPlannerObservationBuilder(
      heading_dim=cfg.heading_dim,
      joint_vel_dim=_jv_dim,
      raycast_dim=cfg.raycast_dim,
      goal_direction_dim=cfg.goal_direction_dim,
      decision_dt=cfg.decision_dt,
      raycast_obs_names=cfg.raycast_obs_names,
      joint_vel_indices=cfg.joint_vel_indices if _jv_dim > 0 else None,
      joint_vel_noise_std=cfg.joint_vel_noise_std if _jv_dim > 0 else 0.0,
      use_odometry=cfg.use_odometry,
      odom_vel_dim=cfg.odom_vel_dim,
    )
    self._last_local_planner_obs: torch.Tensor | None = None

    # Metrics
    self.metrics = LocalPlannerMetrics()

  def initialize(self, num_envs: int) -> None:
    """Initialize inference state for given number of parallel environments.
    为指定数量的并行仿真环境初始化推理隐状态与历史平滑缓冲区。

    Args:
      num_envs: Number of parallel environments.
        并行仿真环境实例数量。
    """
    self._num_envs = num_envs
    state_dim = getattr(self.local_planner_network, "cfg", None)
    if state_dim is not None:
      state_dim = state_dim.state_dim
    else:
      # Try to infer from network
      state_dim = 32  # Default

    self._hidden_states = torch.zeros(num_envs, state_dim, device=self.device)
    self._prev_correction = torch.zeros(num_envs, 1, device=self.device)
    self.obs_builder.reset(num_envs, self.device)

  def reset(
    self,
    env_ids: torch.Tensor | None = None,
    initial_heading: torch.Tensor | None = None,
  ) -> None:
    """Reset inference state for specified environments.
    重置指定环境实例的推理状态、历史修正值及航位推算位姿。

    Args:
      env_ids: Environment indices to reset. If None, reset all.
        需要重置的环境索引张量。若为 None 则全部重置。
      initial_heading: World-frame yaw angles for DR heading initialisation.
        世界系初始偏航角，用于航位推算朝向的绝对基准校准。
    """
    if self._hidden_states is None or self._prev_correction is None:
      return

    if env_ids is None:
      self._hidden_states.zero_()
      self._prev_correction.zero_()
      self.obs_builder.reset_dr(initial_heading=initial_heading)
    else:
      self._hidden_states[env_ids] = 0.0
      self._prev_correction[env_ids] = 0.0
      self.obs_builder.reset_dr(env_ids, initial_heading=initial_heading)

  def load_network(self, path: str) -> None:
    """Load local planner network weights from checkpoint file.
    从模型权重检查点文件中加载局部规划器网络参数。

    Args:
      path: Path to saved local planner checkpoint.
        模型检查点文件路径 (.pt)。
    """
    checkpoint = load_local_planner_checkpoint(path, map_location=self.device)

    if "network_state_dict" in checkpoint:
      self.local_planner_network.load_state_dict(checkpoint["network_state_dict"])
    else:
      # Assume it's just the state dict
      self.local_planner_network.load_state_dict(checkpoint)

    self.local_planner_network.eval()
    print(f"Loaded local planner network from {path}")

  def compute_correction(
    self,
    env: ManagerBasedRlEnv,
    obs_dict: dict[str, torch.Tensor],
    new_goal_mask: torch.Tensor | None = None,
    min_goal_bias: float = 0.0,
  ) -> torch.Tensor:
    """Compute steering correction from current observations.
    根据当前仿真环境观测计算并输出偏航角修正量。

    计算管线：
    1. 检测环境回合重置，并同步清空对应环境的隐状态与 DR 位姿。
    2. 调用 LocalPlannerObservationBuilder 构建包含 IMU 朝向、关节速度、射线网格及目标特征的张量。
    3. 前向推理网络，获得原始 [delta_yaw, pred_lin_vel] 及新隐状态。
    4. 将预测线速度 pred_lin_vel 反馈至航位推算器 DR，推演下一步目标相对坐标。
    5. 执行一阶指数平滑、死区滤波及门控融合 (Goal-Seeking Gate)。

    Args:
      env: The RL environment instance.
        仿真环境实例。
      obs_dict: Current observation dictionary.
        当前观测字典。
      new_goal_mask: Mask indicating which environments got new goals.
        新目标点分配掩码。
      min_goal_bias: Minimum goal-seeking component added even when gate=1.
        最低目标追踪偏置权重，防止陷入局部极小避障死循环。

    Returns:
      Yaw rate correction [num_envs, 1].
      偏航角修正量张量 [num_envs, 1]。
    """
    if self._num_envs is None or self._num_envs != env.num_envs:
      self.initialize(env.num_envs)

    # ------------------------------------------------------------------
    # Detect episode resets and reset DR / hidden state BEFORE building
    # observations so the first post-reset obs has DR = [0, 0].
    # 检测环境重置并同步清空 DR 与隐状态。
    # ------------------------------------------------------------------
    robot = env.scene["robot"]
    _reset_mask = env.episode_length_buf == 0
    if _reset_mask.any():
      _reset_ids = _reset_mask.nonzero(as_tuple=False).squeeze(-1)
      if not self.cfg.use_odometry:
        # Compute world-frame yaw for DR heading initialisation
        _quat = robot.data.root_link_quat_w
        _robot_yaw = torch.atan2(
          2.0 * (_quat[:, 0] * _quat[:, 3] + _quat[:, 1] * _quat[:, 2]),
          1.0 - 2.0 * (_quat[:, 2] ** 2 + _quat[:, 3] ** 2),
        )
        self.reset(_reset_ids, initial_heading=_robot_yaw[_reset_ids])
      else:
        self.reset(_reset_ids)
      # Update initial goal for reset environments
      self.obs_builder.update_initial_goal(env, _reset_mask)

    # Update initial goal if new goals were assigned
    if new_goal_mask is not None:
      self.obs_builder.update_initial_goal(env, new_goal_mask)

    # Detect key goal progression (Goal 1 → Goal 2) and re-init DR
    if not self.cfg.use_odometry:
      self.obs_builder.check_key_goal_change(env)

    # Build local planner observation
    local_planner_obs = self.obs_builder.build(env, obs_dict)
    local_planner_obs = self._apply_odom_goal_noise(local_planner_obs)
    self._last_local_planner_obs = local_planner_obs.detach()

    # Forward pass through network
    with torch.no_grad():
      if hasattr(self.local_planner_network, "forward"):
        result = self.local_planner_network(
          local_planner_obs,
          self._hidden_states,
          return_hidden=True,
        )
        if isinstance(result, tuple):
          full_output, new_hidden = result
          raw_correction = full_output[:, 0:1]  # Only delta_yaw for steering
          confidence = None
        elif isinstance(result, dict):
          raw_correction = result.get("delta_yaw", result.get("yaw_correction"))
          if raw_correction is None:
            raise KeyError(
              "Local planner output dict missing 'delta_yaw' and 'yaw_correction' keys"
            )
          new_hidden = result["hidden_state"]
          confidence = result.get("confidence", None)
          full_output = None
        else:
          raw_correction = result[:, 0:1] if result.shape[-1] > 1 else result
          new_hidden = self._hidden_states
          confidence = None
          full_output = result if result.shape[-1] >= 2 else None
      else:
        result = self.local_planner_network(local_planner_obs)
        raw_correction = result[:, 0:1] if result.shape[-1] > 1 else result
        new_hidden = self._hidden_states
        confidence = None
        full_output = result if result.shape[-1] >= 2 else None

    # Update hidden state
    self._hidden_states = new_hidden

    # Update dead reckoning (skip in odometry mode)
    # 航位推算闭环更新（里程计模式下跳过）
    if not self.cfg.use_odometry:
      # Determine yaw rate source for DR heading integration
      if self.cfg.use_projected_yaw_rate:
        _quat_dr = robot.data.root_link_quat_w
        ang_vel_for_dr = LocalPlannerObservationBuilder.project_yaw_rate(
          robot.data.root_link_ang_vel_b, _quat_dr
        )  # [B, 1] world yaw rate
      else:
        ang_vel_for_dr = robot.data.root_link_ang_vel_b[:, 2:3]  # body z

      # Determine velocity source
      if self.cfg.use_measured_velocity:
        dr_vel = robot.data.root_link_lin_vel_b[:, 0:1]  # [B, 1]
      elif full_output is not None and full_output.shape[-1] >= 2:
        dr_vel = full_output[:, 1:2]
      else:
        dr_vel = None

      if dr_vel is not None:
        # Determine heading source
        if self.cfg.use_ahrs_heading:
          _quat = robot.data.root_link_quat_w
          measured_heading = torch.atan2(
            2.0 * (_quat[:, 0] * _quat[:, 3] + _quat[:, 1] * _quat[:, 2]),
            1.0 - 2.0 * (_quat[:, 2] ** 2 + _quat[:, 3] ** 2),
          )  # [B]
          self.obs_builder.update_dr(
            dr_vel,
            ang_vel_for_dr,
            measured_heading=measured_heading,
          )
        else:
          # Legacy: integrate angular velocity (heading drifts)
          self.obs_builder.update_dr(dr_vel, ang_vel_for_dr)

    # Store raw correction value before any processing
    self.metrics.raw_correction = raw_correction[0, 0].item()

    # Store full 2D output if available
    if full_output is not None and full_output.shape[-1] >= 2:
      self.metrics.full_output = (
        full_output[0, 0].item(),
        full_output[0, 1].item(),
      )

    # Apply smoothing
    alpha = self.cfg.smoothing_alpha
    if self._prev_correction is None:
      self._prev_correction = raw_correction.clone()
    assert self._prev_correction is not None
    smoothed_correction = (1 - alpha) * raw_correction + alpha * self._prev_correction
    self._prev_correction = smoothed_correction.clone()

    # Store smoothed value before clamping
    self.metrics.smoothed_correction = smoothed_correction[0, 0].item()

    # Apply deadband
    correction = torch.where(
      torch.abs(smoothed_correction) < self.cfg.activation_threshold,
      torch.zeros_like(smoothed_correction),
      smoothed_correction,
    )

    # Apply confidence gating
    if self.cfg.use_confidence_gating and confidence is not None:
      gate = (confidence > self.cfg.confidence_threshold).float()
      correction = correction * gate

    # Clamp to max correction
    correction = torch.clamp(
      correction,
      -self.cfg.max_correction,
      self.cfg.max_correction,
    )

    # --- Goal-seeking gate: blend avoidance with analytical P-controller ---
    # 目标追踪门控：基于视场净空融合避障网络与解析比例控制器
    if self.cfg.use_goal_seeking_gate:
      cos_b = local_planner_obs[:, -2:-1]  # cos_bearing [B, 1]
      sin_b = local_planner_obs[:, -1:]  # sin_bearing [B, 1]
      bearing = torch.atan2(sin_b, cos_b)  # [B, 1]

      # Analytical goal-seeking: simple P-controller on bearing
      goal_yaw = torch.clamp(
        bearing * self.cfg.goal_seek_gain,
        -self.cfg.max_correction,
        self.cfg.max_correction,
      )  # [B, 1]

      # Compute gate from raycast clearance (quantile of all rays)
      _jv = (
        0
        if (self.cfg.use_odometry and not self.cfg.include_joint_vel)
        else self.cfg.joint_vel_dim
      )
      _ray_s = self.cfg.heading_dim + _jv + self.cfg.odom_vel_dim
      _total_ray_dim = self.cfg.raycast_dim * len(self.cfg.raycast_obs_names)
      _ray_e = _ray_s + _total_ray_dim
      raycast_all = local_planner_obs[:, _ray_s:_ray_e]  # [B, total_raycast_dim]
      _q_idx = int(self.cfg.gate_raycast_quantile * raycast_all.shape[-1])
      _q_idx = min(_q_idx, raycast_all.shape[-1] - 1)
      _sorted_ray, _ = raycast_all.sort(dim=-1)
      min_ray = _sorted_ray[:, _q_idx : _q_idx + 1]  # [B, 1] normalised
      min_ray = min_ray * self.cfg.raycast_max_distance  # → metres

      # gate ~ 1 when obstacle close (avoidance), ~ 0 when clear (goal-seeking)
      gate = torch.sigmoid(
        (self.cfg.gate_clearance_threshold - min_ray) * self.cfg.gate_scale
      )  # [B, 1]

      # Store pre-blend values for metrics
      self.metrics.avoidance_yaw = correction[0, 0].item()
      self.metrics.goal_seek_yaw = goal_yaw[0, 0].item()
      self.metrics.goal_seek_gate = gate[0, 0].item()

      # Blend: final = gate * avoidance + (1 - gate + min_bias) * goal
      correction = gate * correction + (1.0 - gate + min_goal_bias) * goal_yaw
    else:
      self.metrics.avoidance_yaw = correction[0, 0].item()
      self.metrics.goal_seek_yaw = 0.0
      self.metrics.goal_seek_gate = 1.0

    # Update metrics
    self.metrics.correction_magnitude = correction.abs().mean().item()
    self.metrics.correction_count = int((correction.abs() > 0.01).sum().item())
    if self._hidden_states is not None:
      self.metrics.hidden_state_norm = self._hidden_states.norm(dim=-1).mean().item()
    if confidence is not None:
      self.metrics.confidence_mean = confidence.mean().item()

    return correction

  def _apply_odom_goal_noise(self, obs: torch.Tensor) -> torch.Tensor:
    """Apply inference-time odometry noise to the final 4D goal direction.
    在推理阶段向 4 维目标特征注入模拟测量噪声。
    """
    if not (self.cfg.use_odometry and self.cfg.enable_odom_goal_noise):
      return obs

    bearing_std = float(self.cfg.odom_bearing_noise_std)
    distance_frac = float(self.cfg.odom_distance_noise_frac)
    if bearing_std <= 0.0 and distance_frac <= 0.0:
      return obs

    goal_dir = obs[:, -4:]
    dx_scaled = goal_dir[:, 0:1]
    dy_scaled = goal_dir[:, 1:2]
    cos_b = goal_dir[:, 2:3]
    sin_b = goal_dir[:, 3:4]

    bearing = torch.atan2(sin_b, cos_b)
    distance = (torch.sqrt(dx_scaled**2 + dy_scaled**2) * 10.0).clamp(min=0.1)

    if bearing_std > 0.0:
      noisy_bearing = bearing + torch.randn_like(bearing) * bearing_std
      noisy_bearing = torch.atan2(torch.sin(noisy_bearing), torch.cos(noisy_bearing))
    else:
      noisy_bearing = bearing

    if distance_frac > 0.0:
      distance_std = (distance * distance_frac).clamp(
        min=float(self.cfg.odom_distance_noise_min)
      )
      noisy_distance = (distance + torch.randn_like(distance) * distance_std).clamp(
        min=0.1
      )
    else:
      noisy_distance = distance

    noisy_cos = torch.cos(noisy_bearing)
    noisy_sin = torch.sin(noisy_bearing)
    noisy_goal_dir = torch.cat(
      [
        noisy_distance * noisy_cos / 10.0,
        noisy_distance * noisy_sin / 10.0,
        noisy_cos,
        noisy_sin,
      ],
      dim=-1,
    )

    noisy_obs = obs.clone()
    noisy_obs[:, -4:] = noisy_goal_dir
    return noisy_obs

  def apply_correction(
    self,
    original_wz: torch.Tensor,
    env: ManagerBasedRlEnv,
    obs_dict: dict[str, torch.Tensor],
    new_goal_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Get local planner delta_yaw output as navigation command.
    获取局部规划器 delta_yaw 输出作为最终导航控制指令。

    In the local planner paradigm, the network output directly provides
    the heading command rather than being added to the original.
    在局部规划器架构中，网络输出直接提供最终朝向角，而非简单叠加到原指令上。

    Args:
      original_wz: Original angular velocity command [num_envs] or [num_envs, 1].
        上层原始角速度指令 (供形状对齐)。
      env: The RL environment instance.
        仿真环境实例。
      obs_dict: Observation dictionary.
        环境观测字典。
      new_goal_mask: Mask indicating which environments got new goals.
        新目标点掩码。

    Returns:
      Delta yaw command [num_envs] or [num_envs, 1].
      偏航角修正控制量。
    """
    delta_yaw = self.compute_correction(env, obs_dict, new_goal_mask)

    # Handle input shape
    if original_wz.dim() == 1:
      delta_yaw = delta_yaw.squeeze(-1)

    return delta_yaw

  def get_correction_only(
    self,
    local_planner_obs: torch.Tensor,
  ) -> torch.Tensor:
    """Get correction from pre-built observation (no environment needed).
    从预先构建好的观测特征张量中直接推理获取偏航角修正（无需仿真环境对象，便于离线回放或独立实机推理）。

    Useful for batch inference or deployment.

    Args:
      local_planner_obs: Local planner observation tensor [B, obs_dim].
        预先拼接的观测特征张量 [B, obs_dim]。

    Returns:
      Yaw rate correction [B, 1].
      偏航转向修正张量 [B, 1]。
    """
    B = local_planner_obs.shape[0]

    # Initialize hidden state if needed
    if self._hidden_states is None or self._hidden_states.shape[0] != B:
      state_dim = getattr(self.local_planner_network, "cfg", None)
      if state_dim is not None:
        state_dim = state_dim.state_dim
      else:
        state_dim = 32
      self._hidden_states = torch.zeros(B, state_dim, device=self.device)
      self._prev_correction = torch.zeros(B, 1, device=self.device)

    with torch.no_grad():
      result = self.local_planner_network(
        local_planner_obs,
        self._hidden_states,
        return_hidden=True,
      )
      if isinstance(result, tuple):
        full_output, new_hidden = result
        raw_correction = full_output[:, 0:1]  # Only delta_yaw
      else:
        raw_correction = result[:, 0:1] if result.shape[-1] > 1 else result
        new_hidden = self._hidden_states

    self._hidden_states = new_hidden

    # Apply smoothing
    alpha = self.cfg.smoothing_alpha
    if self._prev_correction is None:
      self._prev_correction = raw_correction.clone()
    assert self._prev_correction is not None
    smoothed = (1 - alpha) * raw_correction + alpha * self._prev_correction
    self._prev_correction = smoothed.clone()

    return torch.clamp(smoothed, -self.cfg.max_correction, self.cfg.max_correction)

  def get_metrics(self) -> dict[str, float | tuple[float, float]]:
    """Get current inference metrics.
    获取当前在线推理监控遥测指标字典。

    Returns:
      Dictionary of metrics including raw/smoothed corrections and full output.
      指标字典。
    """
    return {
      "correction_magnitude": self.metrics.correction_magnitude,
      "raw_correction": self.metrics.raw_correction,
      "smoothed_correction": self.metrics.smoothed_correction,
      "full_output": self.metrics.full_output,
      "correction_count": self.metrics.correction_count,
      "confidence_mean": self.metrics.confidence_mean,
      "hidden_state_norm": self.metrics.hidden_state_norm,
      "goal_seek_gate": self.metrics.goal_seek_gate,
      "goal_seek_yaw": self.metrics.goal_seek_yaw,
      "avoidance_yaw": self.metrics.avoidance_yaw,
    }


class LocalPlannerCommandModifier:
  """Command modifier that integrates local planner correction with commands.
  指令修正拦截器：在仿真控制循环中将局部规划器的避障修正动态注入机器人速度指令中。

  This class wraps local planner inference and provides a clean interface for
  modifying velocity commands in the control loop.
  """

  def __init__(
    self,
    local_planner_inference: LocalPlannerInference,
  ):
    """Initialize command modifier wrapper.
    初始化指令修正器。

    Args:
      local_planner_inference: Underlying inference engine.
        底层局部规划器在线推理引擎实例。
    """
    self.local_planner_inference = local_planner_inference
    self._enabled = True

  def enable(self) -> None:
    """Enable local planner correction.
    启用局部规划器转向修正拦截。
    """
    self._enabled = True

  def disable(self) -> None:
    """Disable local planner correction.
    停用局部规划器修正，透传原始指令。
    """
    self._enabled = False

  @property
  def enabled(self) -> bool:
    """Check if correction is enabled.
    检查当前修正开关状态。
    """
    return self._enabled

  def modify_command(
    self,
    command: torch.Tensor,
    env: ManagerBasedRlEnv,
    obs_dict: dict[str, torch.Tensor],
    new_goal_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Modify velocity command with local planner correction.
    用局部规划器计算的 delta_yaw 替换原始指令中的偏航控制分量。

    Args:
      command: Original velocity command [B, 3] (vx, vy, wz).
        原始速度指令张量 [B, 3]。
      env: The RL environment instance.
        仿真环境实例。
      obs_dict: Observation dictionary.
        环境观测字典。
      new_goal_mask: Mask indicating which environments got new goals.
        新目标点分配掩码。

    Returns:
      Modified velocity command [B, 3].
      修正后的速度指令张量 [B, 3]。
    """
    if not self._enabled:
      return command

    # Get local planner delta_yaw and replace heading component
    correction = self.local_planner_inference.compute_correction(
      env,
      obs_dict,
      new_goal_mask,
    )

    # Replace delta_yaw (heading) component with the local planner output
    modified_command = command.clone()
    modified_command[:, 0:1] = correction

    return modified_command

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    """Reset modifier state.
    重置修正器内部维护的推理与推算状态。

    Args:
      env_ids: Environment indices to reset.
        需要重置的环境索引张量。
    """
    self.local_planner_inference.reset(env_ids)
