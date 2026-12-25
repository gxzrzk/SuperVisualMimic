"""Safety velocity envelope and collision avoidance utilities.
安全制动速度包络与局部几何避障阻尼限速算法工具模块。

Provides dynamic velocity clipping and turning dampening based on raycast clearance
and kinematic stopping-time models:
$$v_{\text{safe}} = \frac{\max(d - d_{\text{margin}}, 0)}{t_{\text{react}} + 0.5 t_{\text{brake}}}$$
$$v_{\text{sweep}} = v_y + \omega_z \cdot L_{\text{offset}}$$
"""

from __future__ import annotations

import torch


def min_raycast_clearance(
  distances: torch.Tensor,
  skip_ground_cols: int = 3,
) -> torch.Tensor:
  """Return the minimum horizontal clearance from an 8x8 raycast image.
  从 8x8 射线点云网格中提取水平避障方向的最小净空距离。

  Skips downward-pointing columns that hit the floor during normal walking.
  跳过打在地面的俯视向射线列 (默认跳过前 3 列)，提取有效水平与仰视视场的空间极小值。

  Args:
    distances: Raycast depth tensor [num_envs, num_rays] / 测距深度张量
    skip_ground_cols: Number of ground-hitting columns to ignore / 忽略的前部地面射线列数

  Returns:
    Minimum clearance tensor [num_envs] / 各环境最小水平净空距离 (米)
  """
  if distances.ndim != 2:
    raise ValueError(
      f"Expected raycast distances with shape [num_envs, num_rays], got {tuple(distances.shape)}."
    )

  num_envs, num_rays = distances.shape
  if num_rays % 64 != 0:
    raise ValueError(
      f"Expected raycast distances to be a multiple of 64, got {num_rays}."
    )

  start_col = min(max(int(skip_ground_cols), 0), 7)
  num_groups = num_rays // 64
  grid = distances.reshape(num_envs, num_groups, 8, 8)
  return grid[..., start_col:].amin(dim=(-1, -2)).amin(dim=-1)


def compute_directional_approach_speeds(
  lin_vel_b: torch.Tensor,
  yaw_rate_b: torch.Tensor,
  side_point_forward_offset_m: float = 0.35,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Estimate approach speeds for front, left, and right obstacle bands.
  估算机器人机体系朝向前向、左侧与右侧障碍物保护带的相对接近速度。

  Accounts for rigid body rotation: sweep speed at forward offset point:
  $$v_{\text{side}} = v_y + \omega_z \cdot L_{\text{offset}}$$

  Args:
    lin_vel_b: Linear velocity in body frame [num_envs, 3] / 机体系线速度
    yaw_rate_b: Yaw angular velocity in body frame [num_envs, 1] / 机体系偏航角速度
    side_point_forward_offset_m: Longitudinal lever arm for sweep estimation / 扫掠杠杆臂长度 (米)

  Returns:
    Tuple of (forward_speed, left_speed, right_speed) / 前向、左侧向、右侧向接近速率
  """
  forward_speed = torch.clamp(lin_vel_b[:, 0], min=0.0)
  side_sweep_speed = lin_vel_b[:, 1] + yaw_rate_b * float(side_point_forward_offset_m)
  left_speed = torch.clamp(side_sweep_speed, min=0.0)
  right_speed = torch.clamp(-side_sweep_speed, min=0.0)
  return forward_speed, left_speed, right_speed


def compute_safe_speed_limit(
  clearance_m: torch.Tensor,
  safety_margin_m: float,
  reaction_time_s: float,
  braking_time_s: float,
) -> torch.Tensor:
  """Convert available clearance into a speed limit using a stopping-time model.
  基于运动学恒定减速制动时间模型，将可用物理净空距离转化为安全线速度上限。

  $$v_{\text{limit}} = \frac{\max(d - d_{\text{margin}}, 0)}{t_{\text{react}} + 0.5 t_{\text{brake}}}$$

  Args:
    clearance_m: Measured obstacle clearance distance / 实测障碍物净空 (米)
    safety_margin_m: Buffer distance to preserve at full stop / 停稳时保留的安全裕度缓冲距离 (米)
    reaction_time_s: Controller and latency dead-time delay / 决策与系统延迟反应时间 (秒)
    braking_time_s: Deceleration braking interval / 减速制动阶段时长 (秒)

  Returns:
    Upper bound on safe forward velocity / 安全前向线速度上限张量 (米/秒)
  """
  stop_horizon = max(float(reaction_time_s) + 0.5 * float(braking_time_s), 1e-6)
  available_distance = torch.clamp(clearance_m - float(safety_margin_m), min=0.0)
  return available_distance / stop_horizon


def compute_required_stop_distance(
  approach_speed_mps: torch.Tensor,
  safety_margin_m: float,
  reaction_time_s: float,
  braking_time_s: float,
) -> torch.Tensor:
  """Return the clearance needed to stop while leaving the safety margin.
  计算在当前接近速度下完全停稳所需的最小安全净空刹车距离。

  $$d_{\text{stop}} = d_{\text{margin}} + v_{\text{approach}} \cdot (t_{\text{react}} + 0.5 t_{\text{brake}})$$

  Args:
    approach_speed_mps: Current approach speed / 当前朝向障碍物的接近速度 (米/秒)
    safety_margin_m: Residual safety distance buffer / 期望停稳余量 (米)
    reaction_time_s: System reaction time delay / 反应死区时间 (秒)
    braking_time_s: Braking deceleration time / 制动减速时间 (秒)

  Returns:
    Required safe stopping distance / 必需的安全刹车距离 (米)
  """
  stop_horizon = max(float(reaction_time_s) + 0.5 * float(braking_time_s), 1e-6)
  return (
    float(safety_margin_m) + torch.clamp(approach_speed_mps, min=0.0) * stop_horizon
  )


def damp_blocked_delta_yaw(
  delta_yaw: torch.Tensor,
  front_clearance_m: torch.Tensor,
  left_clearance_m: torch.Tensor,
  right_clearance_m: torch.Tensor,
  stop_distance_m: float,
  blocked_turn_scale: float = 0.0,
) -> torch.Tensor:
  """Damp yaw commands that would rotate further into a blocked direction.
  对朝向障碍物阻挡侧继续转向的偏航角指令施加缩放阻尼抑制。

  Front blocking does NOT suppress turning — only forward velocity is clipped
  (handled separately by ``compute_safe_speed_limit``).  This keeps the robot
  able to turn away from a wall it is facing.
  前向障碍物不抑制偏航转向 (前向仅截断线速度)，从而保留机器人面朝墙体时自转脱困的能力。

  Only side blocking is enforced:
  仅对侧向贴近障碍物的朝向执行阻尼惩罚:
  - left blocked + positive yaw (turning left)  → damped (左侧受阻且期望左转时阻尼)
  - right blocked + negative yaw (turning right) → damped (右侧受阻且期望右转时阻尼)

  Args:
    delta_yaw: Commanded yaw adjustment angle [num_envs] / 原始偏航角修正量
    front_clearance_m: Front clearance [num_envs] / 前向净空距离
    left_clearance_m: Left clearance [num_envs] / 左侧净空距离
    right_clearance_m: Right clearance [num_envs] / 右侧净空距离
    stop_distance_m: Threshold distance below which side is blocked / 侧向判定阻塞的距离门限
    blocked_turn_scale: Scale factor for blocked turn (0.0=stop turn) / 阻尼缩放系数 (0.0为完全禁止转入)

  Returns:
    Adjusted delta_yaw commands / 经过侧向防碰撞阻尼调节后的偏航指令
  """
  del front_clearance_m  # Unused for turning damping / 前向不抑制自旋转向
  turn_scale = min(max(float(blocked_turn_scale), 0.0), 1.0)
  adjusted = delta_yaw.clone()

  left_blocked = (left_clearance_m <= float(stop_distance_m)) & (adjusted > 0.0)
  if left_blocked.any():
    adjusted[left_blocked] = adjusted[left_blocked] * turn_scale

  right_blocked = (right_clearance_m <= float(stop_distance_m)) & (adjusted < 0.0)
  if right_blocked.any():
    adjusted[right_blocked] = adjusted[right_blocked] * turn_scale

  return adjusted
