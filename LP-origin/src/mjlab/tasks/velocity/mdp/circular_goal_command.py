"""Circular goal tracking command for stable goal-based training.

圆形目标追踪指令生成器 (用于平滑稳定的强化学习导航与避障训练):
本模块实现了一种圆周目标引导机制，目标点实时分布在以机器人当前位置为圆心、固定半径 $R$ 的圆周上。
与离散航路点 (Waypoint-based) 导航相比，该方法提供类似于速度跟踪的连续平滑奖励信号:

核心设计原理 (Key design principles):
1. 目标位置在世界坐标系 (WORLD frame) 下定义，与机器人保持恒定标称半径 $R$:
   $$\mathbf{p}_{\text{goal}}^{w} = \mathbf{p}_{\text{robot}}^{w} + \begin{bmatrix} R \cos(\psi_{\text{goal}}) \\ R \sin(\psi_{\text{goal}}) \\ 0 \end{bmatrix}$$
2. 目标方位角 $\psi_{\text{goal}}$ 周期性平滑重采样 (类似于速度指令每 3~8 秒重采样):
   $$\psi_{\text{goal}} = \text{wrap\_to\_pi}(\psi_{\text{robot}} + \Delta \psi_{\text{sample}}), \quad \Delta \psi_{\text{sample}} \sim \mathcal{U}(-\theta_{\text{range}}, \theta_{\text{range}})$$
3. 机器人需对齐目标方向 (偏航角对齐: $\Delta \psi = \text{wrap\_to\_pi}(\psi_{\text{goal}} - \psi_{\text{robot}})$) 并保持前向线速度
4. 目标随机器人平移，但不随机器人瞬时朝向抖动旋转，彻底消除离散路标切换引发的奖励阶跃震荡
5. 深度融合前向/侧向安全速度包络 (Safety Velocity Envelope) 与转向阻尼抑制
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import wrap_to_pi

from .safety_velocity import (
  compute_safe_speed_limit,
  damp_blocked_delta_yaw,
  min_raycast_clearance,
)

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


class CircularGoalTrackingCommand(CommandTerm):
  """Command term for circular goal tracking.

  圆周目标跟踪指令管理器:
  目标点始终位于以机器人当前位置为中心的恒定半径圆周上，由世界坐标系下的绝对航向角 `goal_angle_w` 确定。
  该设计保证了强化学习训练过程中极佳的数值稳定性:
  - 目标距离恒定为 $R$，避免由于距离衰减导致的奖励尺度剧烈变化
  - 目标角度周期性均匀采样，机器人保持连续的循迹导向
  - 机器人平移时目标同步跟随时空平移，但方向解耦

  输出指令张量格式为 $[\Delta \psi, v_{\text{target}}]$:
  - $\Delta \psi$: 机器人航向与目标方向的角偏差 (航向对齐目标)
  - $v_{\text{target}}$: 机器人朝向目标前进的期望线速度
  """

  cfg: CircularGoalTrackingCommandCfg

  def __init__(self, cfg: CircularGoalTrackingCommandCfg, env: ManagerBasedRlEnv):
    """Initialize circular goal tracking command term.

    初始化圆周目标追踪指令发生器并分配张量缓冲。
    """
    super().__init__(cfg, env)

    self.robot: Entity = env.scene[cfg.entity_name]
    self._env = env

    # Goal angle in WORLD frame (not relative to robot heading)
    # 世界坐标系下的目标绝对航向角 (解耦机器人瞬时偏航震荡的关键)
    self.goal_angle_w = torch.zeros(self.num_envs, device=self.device)

    # Target velocity (forward speed towards goal)
    # 基准与实际有效目标线速度缓冲区
    self._base_target_velocity_cmd = torch.full(
      (self.num_envs,), float(cfg.target_velocity), device=self.device
    )
    self._target_velocity_cmd = torch.full(
      (self.num_envs,), float(cfg.target_velocity), device=self.device
    )
    self.target_velocity = self._target_velocity_cmd

    # Computed values for observations / 观测与几何状态张量
    self.delta_yaw = torch.zeros(self.num_envs, device=self.device)
    self.goal_pos_w = torch.zeros(self.num_envs, 3, device=self.device)

    # Command output: [delta_yaw, target_velocity]
    # 输出指令张量: [num_envs, 2] -> (delta_yaw, target_velocity)
    self._command = torch.zeros(self.num_envs, 2, device=self.device)
    self._command[:, 1] = self._target_velocity_cmd

    # Metrics / 跟踪性能监控指标
    self.metrics["heading_error"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["velocity_error"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    """Return the command tensor [delta_yaw, target_velocity].

    获取指令张量 [num_envs, 2]: (偏航角误差, 目标线速度)。
    """
    return self._command

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    """Resample goal angle for specified environments.

    为指定环境重新采样目标角度与线速度:
    - 相对机器人当前朝向在 $[-\theta_{\text{range}}, \theta_{\text{range}}]$ 范围内均匀采样
    - 转换至世界系: $\psi_{\text{goal}}^{w} = \text{wrap\_to\_pi}(\psi_{\text{robot}}^{w} + \Delta \theta)$
    - 在目标速度区间内重新采样线速度大小
    """
    n = len(env_ids)
    if n == 0:
      return

    # Get current robot heading for these environments
    # 获取机器人当前世界系航向角
    robot_yaw = self.robot.data.heading_w[env_ids]

    # Sample relative angle within configured range
    # 相对航向采样: 确保新目标落在机器人前方视场扇形内
    angle_range = self.cfg.goal_angle_range
    relative_angle = torch.empty(n, device=self.device).uniform_(
      -angle_range, angle_range
    )

    # Convert to world frame: goal_angle_w = robot_yaw + relative_angle
    self.goal_angle_w[env_ids] = wrap_to_pi(robot_yaw + relative_angle)

    # Resample target velocity from configured range
    self._base_target_velocity_cmd[env_ids] = torch.empty(
      n, device=self.device
    ).uniform_(self.cfg.target_velocity_range[0], self.cfg.target_velocity_range[1])
    self._target_velocity_cmd[env_ids] = self._base_target_velocity_cmd[env_ids]

    # Initial update / 立即刷新派生几何量
    self._update_command()

  def _get_raycast_clearance(self, sensor_name: str) -> torch.Tensor:
    """Return the minimum horizontal clearance for one raycast sensor.

    从指定光线投射传感器获取最小水平障碍物净空距离:
    - 自动过滤俯视地面的下倾射线列 (skip_ground_cols)
    """
    sensor = self._env.scene[sensor_name]
    if hasattr(sensor, "clearance"):
      return sensor.clearance(
        self.robot.data.root_link_pos_w[:, :2], self.robot.data.heading_w
      )
    return min_raycast_clearance(
      sensor.data.distances,
      skip_ground_cols=self.cfg.safety_velocity_envelope.skip_ground_cols,
    )

  def _apply_safety_velocity_envelope(
    self, delta_yaw: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Clip target velocity using direction-aware time-to-stop limits.

    应用安全速度包络限制前向速度并阻尼危险转向:
    1. 根据前向传感器净空计算制动安全速度上限:
       $$v_{\text{safe}} = \frac{\max(d_{\text{front}} - d_{\text{margin}}, 0)}{t_{\text{react}} + 0.5 t_{\text{brake}}}$$
    2. 若前方受阻但左右侧存在净空且机器人需要大角度转弯，保留最小转向逃逸速度 `min_turn_velocity`
    3. 若侧向距离过近且转向意图朝向障碍物，对偏航指令进行阻尼缩放 `damp_blocked_delta_yaw`
    """
    safety_cfg = self.cfg.safety_velocity_envelope
    if not safety_cfg.enabled:
      self._target_velocity_cmd.copy_(self._base_target_velocity_cmd)
      return delta_yaw, self._target_velocity_cmd

    front_clearance = self._get_raycast_clearance(safety_cfg.forward_sensor_name)
    left_clearance = self._get_raycast_clearance(safety_cfg.left_sensor_name)
    right_clearance = self._get_raycast_clearance(safety_cfg.right_sensor_name)

    safe_speed_limit = compute_safe_speed_limit(
      front_clearance,
      safety_margin_m=safety_cfg.safety_margin_m,
      reaction_time_s=safety_cfg.reaction_time_s,
      braking_time_s=safety_cfg.braking_time_s,
    )

    clipped_target_velocity = torch.minimum(
      self._base_target_velocity_cmd, safe_speed_limit
    )

    abs_yaw = torch.abs(delta_yaw)
    turn_needed = abs_yaw > safety_cfg.turn_threshold_rad
    front_blocked = front_clearance < (
      safety_cfg.safety_margin_m + safety_cfg.stop_velocity_epsilon
    )
    side_clear = (left_clearance > safety_cfg.hard_stop_distance_m) | (
      right_clearance > safety_cfg.hard_stop_distance_m
    )
    allow_turn = turn_needed & front_blocked & side_clear
    min_turn_vel = safety_cfg.min_turn_velocity
    clipped_target_velocity = torch.where(
      allow_turn & (clipped_target_velocity < min_turn_vel),
      torch.full_like(clipped_target_velocity, min_turn_vel),
      clipped_target_velocity,
    )

    clipped_target_velocity = torch.where(
      ~allow_turn & (clipped_target_velocity < safety_cfg.stop_velocity_epsilon),
      torch.zeros_like(clipped_target_velocity),
      clipped_target_velocity,
    )

    delta_yaw = damp_blocked_delta_yaw(
      delta_yaw,
      front_clearance_m=front_clearance,
      left_clearance_m=left_clearance,
      right_clearance_m=right_clearance,
      stop_distance_m=safety_cfg.hard_stop_distance_m,
      blocked_turn_scale=safety_cfg.blocked_turn_scale,
    )

    self._target_velocity_cmd.copy_(clipped_target_velocity)
    return delta_yaw, clipped_target_velocity

  def _update_command(self) -> None:
    """Update command based on current robot state.

    根据机器人当前实时位姿计算世界系目标坐标与航向偏差:
    1. 计算目标点世界坐标:
       $$\mathbf{p}_{\text{goal}} = \mathbf{p}_{\text{robot}} + [R \cos(\psi_{\text{goal}}), R \sin(\psi_{\text{goal}}), 0]^T$$
    2. 计算朝向角偏差 $\Delta \psi = \text{wrap\_to\_pi}(\psi_{\text{goal}} - \psi_{\text{robot}})$
    3. 经安全包络截断后写入指令缓冲区
    """
    # Get robot position and heading
    robot_pos = self.robot.data.root_link_pos_w[:, :2]  # [num_envs, 2]
    robot_yaw = self.robot.data.heading_w  # [num_envs]

    # Compute goal position in world frame
    # Goal is at fixed radius from robot, at angle goal_angle_w in world frame
    goal_x = robot_pos[:, 0] + self.cfg.goal_radius * torch.cos(self.goal_angle_w)
    goal_y = robot_pos[:, 1] + self.cfg.goal_radius * torch.sin(self.goal_angle_w)
    self.goal_pos_w[:, 0] = goal_x
    self.goal_pos_w[:, 1] = goal_y
    self.goal_pos_w[:, 2] = self.robot.data.root_link_pos_w[
      :, 2
    ]  # Same height as robot

    # Compute delta_yaw: difference between robot heading and goal direction
    # Goal direction is goal_angle_w (in world frame)
    self.delta_yaw = wrap_to_pi(self.goal_angle_w - robot_yaw)
    self.delta_yaw, target_velocity = self._apply_safety_velocity_envelope(
      self.delta_yaw
    )

    # Update command tensor
    self._command[:, 0] = self.delta_yaw
    self._command[:, 1] = target_velocity

    # Update metrics
    self.metrics["heading_error"] = torch.abs(self.delta_yaw)

  def _update_metrics(self) -> None:
    """Update tracking metrics.

    计算向目标方向投影的实际线速度与速度跟踪绝对误差:
    $$v_{\text{toward}} = v_x^b \cos(\Delta \psi) + v_y^b \sin(\Delta \psi)$$
    $$e_{\text{vel}} = |v_{\text{toward}} - v_{\text{target}}|$$
    """
    # Velocity towards goal direction
    lin_vel_b = self.robot.data.root_link_lin_vel_b[:, :2]

    # Project velocity onto goal direction (in robot frame)
    # Goal direction in robot frame is delta_yaw
    vel_towards_goal = lin_vel_b[:, 0] * torch.cos(self.delta_yaw) + lin_vel_b[
      :, 1
    ] * torch.sin(self.delta_yaw)

    self.metrics["velocity_error"] = torch.abs(
      vel_towards_goal - self._target_velocity_cmd
    )

    # Store actual velocity for visualization
    self._actual_velocity = vel_towards_goal

  def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
    """Visualize goal point, heading vector, and velocity information.

    可视化调试实现:
    - 绿色小球: 圆周目标点位置 (Goal Position)
    - 青色箭头: 机器人至目标连线
    - 橙色箭头: 机器人当前偏航朝向
    - 紫色箭头: 期望目标线速度矢量
    - 青色箭头: 实际朝向线速度矢量
    - 机器人上方质量指示球: 跟踪误差等级 (<0.2m/s 绿色, <0.5m/s 黄色, 否则红色)
    """
    batch = visualizer.env_idx
    if batch >= self.num_envs:
      return

    robot_pos = self.robot.data.root_link_pos_w[batch].cpu().numpy()
    goal_pos = self.goal_pos_w[batch].cpu().numpy()
    target_vel = float(self.target_velocity[batch].item())

    # Get actual velocity towards goal
    if hasattr(self, "_actual_velocity"):
      actual_vel = float(self._actual_velocity[batch].item())
    else:
      # Compute actual velocity if not yet computed
      lin_vel_b = self.robot.data.root_link_lin_vel_b[batch, :2].cpu().numpy()
      delta_yaw = float(self.delta_yaw[batch].item())
      actual_vel = float(
        lin_vel_b[0] * np.cos(delta_yaw) + lin_vel_b[1] * np.sin(delta_yaw)
      )

    velocity_error = actual_vel - target_vel

    # Skip if robot appears uninitialized
    if np.linalg.norm(robot_pos) < 1e-6:
      return

    z_offset = self.cfg.viz.z_offset

    # Print velocity information to console
    print(
      f"\r[Velocity] Target: {target_vel:+.2f} m/s | "
      f"Actual: {actual_vel:+.2f} m/s | "
      f"Error: {velocity_error:+.2f} m/s | "
      f"Heading Error: {np.degrees(float(self.delta_yaw[batch].item())):+.1f}°",
      end="",
    )

    # Draw goal point as a sphere
    goal_vis_pos = goal_pos.copy()
    goal_vis_pos[2] += z_offset
    visualizer.add_sphere(
      center=goal_vis_pos,
      radius=0.15,
      color=(0.2, 0.8, 0.2, 0.8),  # Green
    )

    # Draw line from robot to goal
    robot_vis_pos = robot_pos.copy()
    robot_vis_pos[2] += z_offset
    visualizer.add_arrow(
      robot_vis_pos,
      goal_vis_pos,
      color=(0.2, 0.6, 0.8, 0.6),  # Cyan
      width=0.02,
    )

    # Draw robot heading direction
    robot_yaw = float(self.robot.data.heading_w[batch].item())
    heading_end = robot_pos.copy()
    heading_end[0] += 0.8 * np.cos(robot_yaw)
    heading_end[1] += 0.8 * np.sin(robot_yaw)
    heading_end[2] += z_offset
    visualizer.add_arrow(
      robot_vis_pos,
      heading_end,
      color=(1.0, 0.5, 0.0, 0.8),  # Orange - robot heading
      width=0.02,
    )

    # Draw target velocity indicator (purple arrow - command velocity)
    # Arrow length proportional to target velocity
    vel_scale = 0.3 * target_vel
    target_vel_end = robot_pos.copy()
    target_vel_end[0] += vel_scale * np.cos(robot_yaw)
    target_vel_end[1] += vel_scale * np.sin(robot_yaw)
    target_vel_end[2] += z_offset + 0.25
    visualizer.add_arrow(
      np.array([robot_vis_pos[0], robot_vis_pos[1], robot_vis_pos[2] + 0.25]),
      target_vel_end,
      color=(0.8, 0.2, 0.8, 0.7),  # Purple - target velocity
      width=0.015,
      label="target_vel",
    )

    # Draw actual velocity indicator (cyan arrow - actual velocity)
    # Arrow length proportional to actual velocity
    actual_vel_scale = 0.3 * actual_vel
    actual_vel_end = robot_pos.copy()
    actual_vel_end[0] += actual_vel_scale * np.cos(robot_yaw)
    actual_vel_end[1] += actual_vel_scale * np.sin(robot_yaw)
    actual_vel_end[2] += z_offset + 0.35
    visualizer.add_arrow(
      np.array([robot_vis_pos[0], robot_vis_pos[1], robot_vis_pos[2] + 0.35]),
      actual_vel_end,
      color=(0.2, 0.8, 0.8, 0.7),  # Cyan - actual velocity
      width=0.015,
      label="actual_vel",
    )

    # Draw velocity error indicator
    # Green if error < 0.2, yellow if < 0.5, red otherwise
    abs_error = abs(velocity_error)
    if abs_error < 0.2:
      error_color = (0.2, 0.9, 0.2, 0.8)  # Green - good tracking
    elif abs_error < 0.5:
      error_color = (0.9, 0.9, 0.2, 0.8)  # Yellow - moderate error
    else:
      error_color = (0.9, 0.2, 0.2, 0.8)  # Red - large error

    # Draw a small sphere above robot indicating tracking quality
    error_indicator_pos = robot_pos.copy()
    error_indicator_pos[2] += z_offset + 0.5
    visualizer.add_sphere(
      center=error_indicator_pos,
      radius=0.08,
      color=error_color,
      label="tracking_quality",
    )


@dataclass(kw_only=True)
class CircularGoalTrackingCommandCfg(CommandTermCfg):
  """Configuration for circular goal tracking command.

  圆周目标跟踪指令配置项:
  - `entity_name`: 追踪实体/机器人名称
  - `goal_radius`: 目标圆周标称半径 $R$ (米)
  - `goal_angle_range`: 相对当前航向的重采样开角范围 $[-\theta_{\text{range}}, \theta_{\text{range}}]$
  - `target_velocity`: 默认标称线速度
  - `target_velocity_range`: 课程学习或重采样时的线速度区间
  - `safety_velocity_envelope`: 基于碰撞制动时间预测的安全降速与防撞阻尼配置
  """

  entity_name: str

  # Goal radius (fixed distance from robot to goal)
  goal_radius: float = 3.0

  # Goal angle range relative to robot heading (radians)
  # Goal will be sampled in [-goal_angle_range, +goal_angle_range]
  # e.g., pi/6 (~30 deg) means goal is within ±30° of robot heading
  goal_angle_range: float = math.pi / 6  # ±30 degrees by default

  # Target velocity (forward speed towards goal)
  target_velocity: float = 0.5

  # Target velocity range for curriculum
  target_velocity_range: tuple[float, float] = (0.0, 1.0)

  @dataclass
  class SafetyVelocityEnvelopeCfg:
    """Configuration for time-to-stop-based obstacle braking.

    基于制动停止时间的障碍物减速安全包络配置:
    - `enabled`: 是否启用安全速度截断
    - `forward_sensor_name`: 前方探测光线传感器名称
    - `left_sensor_name`: 左侧探测光线传感器名称
    - `right_sensor_name`: 右侧探测光线传感器名称
    - `skip_ground_cols`: 射线网格底部跳过的地面探测射线列数
    - `safety_margin_m`: 最终静态停车安全间隙 $d_{\text{margin}}$
    - `reaction_time_s`: 控制器制动响应滞后时间 $t_{\text{react}}$
    - `braking_time_s`: 减速制动动态时间 $t_{\text{brake}}$
    - `stop_velocity_epsilon`: 零速死区阈值，低于此值直接置 0
    - `side_point_forward_offset_m`: 侧向碰撞预测的前向力臂偏移 $L$
    - `hard_stop_distance_m`: 侧向危险转向抑制距离阈值
    - `blocked_turn_scale`: 朝向近处障碍物转向时的偏航指令缩放阻尼
    - `min_turn_velocity`: 正前方受阻但侧向畅通脱困时保留的最小转弯速度
    - `turn_threshold_rad`: 判定为需要大角度转弯逃逸的角误差阈值
    """

    enabled: bool = False
    """Whether to enable command-side safety clipping."""

    forward_sensor_name: str = "raycast"
    """Front raycast sensor name used for frontal clearance."""

    left_sensor_name: str = "raycast_left"
    """Left raycast sensor name used for blocked-side detection."""

    right_sensor_name: str = "raycast_right"
    """Right raycast sensor name used for blocked-side detection."""

    skip_ground_cols: int = 3
    """Ignore the downward-looking raycast columns when computing clearance."""

    safety_margin_m: float = 0.25
    """Final standstill clearance that should remain after braking [m]."""

    reaction_time_s: float = 0.15
    """Reaction delay before braking starts [s]."""

    braking_time_s: float = 0.8
    """Assumed time to decay to zero velocity once braking begins [s]."""

    stop_velocity_epsilon: float = 0.15
    """Snap small clipped speeds to zero to avoid unsafe creeping [m/s]."""

    side_point_forward_offset_m: float = 0.35
    """Forward lever arm kept for config parity with reachable-goal safety."""

    hard_stop_distance_m: float = 0.40
    """Distance at which yaw commands into the blocked side are damped [m]."""

    blocked_turn_scale: float = 0.0
    """Multiplier for yaw commands that rotate into a blocked direction."""

    min_turn_velocity: float = 0.20
    """Minimum target velocity preserved when turning away from obstacles [m/s]."""

    turn_threshold_rad: float = 0.35
    """delta_yaw above which the robot is considered to need turning [rad]."""

  safety_velocity_envelope: SafetyVelocityEnvelopeCfg = field(
    default_factory=SafetyVelocityEnvelopeCfg
  )
  """Time-to-stop safety-envelope configuration."""

  @dataclass
  class VizCfg:
    z_offset: float = 0.3

  viz: VizCfg = field(default_factory=VizCfg)

  def build(self, env: "ManagerBasedRlEnv") -> CircularGoalTrackingCommand:
    return CircularGoalTrackingCommand(self, env)
