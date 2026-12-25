from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.lab_api.string import (
  resolve_matching_names_values,
)

from .safety_velocity import (
  compute_directional_approach_speeds,
  compute_safe_speed_limit,
  min_raycast_clearance,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _get_command_speed(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  """Extract effective speed from any command type.

  从任意类型的命令项中统一提取标量期望速度值 $v_{\\text{cmd}}$。

  Works with:
  - Velocity commands: sqrt(lin_x^2 + lin_y^2) + |ang_z|
  - CircularGoalTrackingCommand: target_velocity
  - ReachableGoalCommand: target_velocity
  - GoalTrackingCommand: target_velocity

  Returns:
    Tensor of shape [num_envs] with speed values.
    形状为 [num_envs] 的环境期望速度张量。
  """
  from .circular_goal_command import CircularGoalTrackingCommand
  from .goal_command import GoalTrackingCommand
  from .keyboard_command import (
    KeyboardCircularGoalTrackingCommand,
    KeyboardGoalTrackingCommand,
  )
  from .reachable_goal_command import FixedSequentialGoalCommand, ReachableGoalCommand

  command_term = env.command_manager.get_term(command_name)
  if command_term is None:
    return torch.zeros(env.num_envs, device=env.device)

  if isinstance(
    command_term,
    (
      CircularGoalTrackingCommand,
      KeyboardCircularGoalTrackingCommand,
      ReachableGoalCommand,
      FixedSequentialGoalCommand,
    ),
  ):
    target_vel = command_term.target_velocity
    if isinstance(target_vel, float):
      return torch.full((env.num_envs,), target_vel, device=env.device)
    return target_vel
  elif isinstance(command_term, (GoalTrackingCommand, KeyboardGoalTrackingCommand)):
    return command_term.target_velocity
  else:
    # Standard velocity command / 标准速度命令：合成线速度与角速度范数
    command = env.command_manager.get_command(command_name)
    if command is None:
      return torch.zeros(env.num_envs, device=env.device)
    linear_norm = torch.norm(command[:, :2], dim=1)
    angular_norm = torch.abs(command[:, 2])
    return linear_norm + angular_norm


def track_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for tracking the commanded base linear velocity.

  基座 2D 线速度跟踪奖励，同时惩罚非期望的垂直 Z 向运动。

  The commanded z velocity is assumed to be zero.
  数学公式：
    $$r = \\exp\\left(-\\frac{\\|\\mathbf{v}_{xy}^* - \\mathbf{v}_{xy}\\|^2 + v_z^2}{\\sigma^2}\\right)$$
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_lin_vel_b
  xy_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
  z_error = torch.square(actual[:, 2])
  lin_vel_error = xy_error + z_error
  return torch.exp(-lin_vel_error / std**2)


def track_linear_velocity_z(
  env: ManagerBasedRlEnv,
  std: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for keeping z-axis linear velocity close to zero.

  保持 Z 轴垂直线速度接近零的高斯奖励项。

  This is useful for goal tracking tasks where xy velocity is controlled
  by goal direction but z velocity should remain zero (no vertical motion).
  适用于目标点追踪导航任务，约束机器人躯干保持高度稳定，避免上下剧烈跳动：
    $$r = \\exp\\left(-\\frac{v_z^2}{\\sigma^2}\\right)$$
  """
  asset: Entity = env.scene[asset_cfg.name]
  actual = asset.data.root_link_lin_vel_b
  z_error = torch.square(actual[:, 2])
  return torch.exp(-z_error / std**2)


def track_angular_velocity_xy(
  env: ManagerBasedRlEnv,
  std: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for keeping xy-axis angular velocities close to zero.

  惩罚基座在横滚 (Roll) 与俯仰 (Pitch) 轴向上的摇晃角速度。

  This penalizes roll and pitch angular velocities, which helps prevent
  the robot from wobbling/oscillating up and down during locomotion.
  This is especially important for goal tracking tasks where the yaw
  is controlled separately but xy angular velocities should be minimized.
  数学公式：
    $$r = \\exp\\left(-\\frac{\\omega_x^2 + \\omega_y^2}{\\sigma^2}\\right)$$
  """
  asset: Entity = env.scene[asset_cfg.name]
  actual = asset.data.root_link_ang_vel_b
  xy_error = torch.sum(torch.square(actual[:, :2]), dim=1)
  return torch.exp(-xy_error / std**2)


def track_angular_velocity_z(
  env: ManagerBasedRlEnv,
  std: float,
  threshold: float = 0.5,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for keeping z-axis angular velocity smooth and controlled.

  带死区阈值的偏航 (Yaw) 角速度平滑约束奖励。

  This penalizes excessive yaw angular velocity to encourage smooth turning.
  Unlike heading_rate_penalty which penalizes heading changes towards a target,
  this simply limits how fast the robot can rotate around the z-axis.

  This is useful for goal tracking with obstacle avoidance where:
  - The robot needs to turn to face goals (tracking_yaw reward)
  - The robot needs to turn to avoid obstacles
  - But all turns should be smooth, not jerky

  Mathematical form: r = exp(-max(0, |omega_z| - threshold)^2 / std^2)
  - When |omega_z| <= threshold: reward = 1 (no penalty, free to turn)
  - When |omega_z| > threshold: reward decays exponentially

  数学形式：
    $$r = \\exp\\left(-\\frac{\\max(0, |\\omega_z| - \\omega_{\\text{thresh}})^2}{\\sigma^2}\\right)$$
    - 当 $|\\omega_z| \\le \\omega_{\\text{thresh}}$ 时：奖励为 1.0（无惩罚，允许平稳转向）；
    - 当 $|\\omega_z| > \\omega_{\\text{thresh}}$ 时：奖励指数衰减，抑制猛烈甩头。

  Args:
    env: The environment instance. / 仿真强化学习环境实例。
    std: Standard deviation controlling sensitivity beyond threshold. / 敏感度标准差。
    threshold: Angular velocity threshold (rad/s) below which no penalty applies.
      Default 0.5 rad/s (~29 deg/s) allows normal turning without penalty.
      免受惩罚的偏航角速度死区阈值 [rad/s]（默认 0.5 rad/s ≈ 29 deg/s）。
    asset_cfg: Configuration for the robot entity. / 机器人实体配置。
  """
  asset: Entity = env.scene[asset_cfg.name]
  actual = asset.data.root_link_ang_vel_b
  omega_z_abs = torch.abs(actual[:, 2])
  # Only penalize angular velocity exceeding the threshold
  # 仅惩罚超出死区阈值的过度角速度
  excess = torch.clamp(omega_z_abs - threshold, min=0.0)
  z_error = torch.square(excess)
  return torch.exp(-z_error / std**2)


def track_lateral_velocity(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for minimizing lateral velocity perpendicular to goal direction.

  最小化与目标前进方向正交的横向侧滑速度奖励。

  For goal tracking tasks, this penalizes velocity components that are
  perpendicular to the direction towards the goal. This encourages the
  robot to move directly towards the goal without excessive side-to-side
  motion, resulting in smoother and more efficient locomotion.

  设指向目标的单位向量为 $\\hat{\\mathbf{d}} = \\frac{\\mathbf{p}_{\\text{goal}} - \\mathbf{p}}{\\|\\mathbf{p}_{\\text{goal}} - \\mathbf{p}\\|}$，
  其正交单位向量为 $\\mathbf{u}_{\\perp} = [-\\hat{d}_y, \\hat{d}_x]^T$。
  侧向横移速度标量为 $v_{\\text{lat}} = |\\mathbf{u}_{\\perp} \\cdot \\mathbf{v}|$，高斯奖励函数为：
    $$r = \\exp\\left(-\\frac{v_{\\text{lat}}^2}{\\sigma^2}\\right)$$
  """
  from .goal_command import GoalTrackingCommand
  from .keyboard_command import KeyboardGoalTrackingCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, (GoalTrackingCommand, KeyboardGoalTrackingCommand)), (
    f"Command '{command_name}' is not a GoalTrackingCommand or KeyboardGoalTrackingCommand."
  )

  asset: Entity = env.scene[asset_cfg.name]

  # Get relative position to goal
  # KeyboardGoalTrackingCommand stores goal_pos_rel in robot frame
  # 提取目标相对位置坐标（区分机体局部系与世界系）
  if isinstance(command_term, KeyboardGoalTrackingCommand):
    target_pos_rel = command_term.goal_pos_rel  # [num_envs, 2] in robot frame
    # Transform robot velocity to robot frame for consistency
    cur_vel = asset.data.root_link_lin_vel_b[:, :2]  # [num_envs, 2]
  else:
    target_pos_rel = command_term.target_pos_rel  # [num_envs, 2] in world frame
    cur_vel = asset.data.root_link_lin_vel_w[:, :2]  # [num_envs, 2]

  norm = torch.norm(target_pos_rel, dim=-1, keepdim=True)
  target_vec_norm = target_pos_rel / (norm + 1e-5)

  # Compute lateral velocity (perpendicular to goal direction)
  # Perpendicular direction: rotate target_vec_norm by 90 degrees
  # 计算正交法向向量并投影求侧向速度分量
  perp_vec = torch.stack([-target_vec_norm[:, 1], target_vec_norm[:, 0]], dim=-1)
  lateral_vel = torch.abs(torch.sum(perp_vec * cur_vel, dim=-1))  # [num_envs]

  # Use exponential reward for smooth gradients
  # 指数高斯平滑奖励
  lateral_error = torch.square(lateral_vel)
  return torch.exp(-lateral_error / (std**2))


def track_angular_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward heading error for heading-controlled envs, angular velocity for others.

  基座三维角速度跟踪奖励（Z 轴跟踪指令，XY 轴约束归零）。

  The commanded xy angular velocities are assumed to be zero.
  数学公式：
    $$r = \\exp\\left(-\\frac{(\\omega_z^* - \\omega_z)^2 + \\omega_x^2 + \\omega_y^2}{\\sigma^2}\\right)$$
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_ang_vel_b
  z_error = torch.square(command[:, 2] - actual[:, 2])
  xy_error = torch.sum(torch.square(actual[:, :2]), dim=1)
  ang_vel_error = z_error + xy_error
  return torch.exp(-ang_vel_error / std**2)


def flat_orientation(
  env: ManagerBasedRlEnv,
  std: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward flat base orientation (robot being upright).

  保持机器人躯干直立（重力对齐）的高斯奖励。

  If asset_cfg has body_ids specified, computes the projected gravity
  for that specific body. Otherwise, uses the root link projected gravity.

  通过四元数反向旋转求机体坐标系下的重力投影：$\\mathbf{g}_b = \\mathbf{q}^* \\odot \\mathbf{g}_w \\odot \\mathbf{q}$。
  当完全直立时，$\\mathbf{g}_b = [0, 0, -g]^T$，$g_{bx} = g_{by} = 0$。
  数学公式：
    $$r = \\exp\\left(-\\frac{g_{bx}^2 + g_{by}^2}{\\sigma^2}\\right)$$
  """
  asset: Entity = env.scene[asset_cfg.name]

  # If body_ids are specified, compute projected gravity for that body.
  # 若指定特定刚体 ID 则计算该刚体坐标系的投影重力向量
  if asset_cfg.body_ids:
    body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # [B, N, 4]
    body_quat_w = body_quat_w.squeeze(1)  # [B, 4]
    gravity_w = asset.data.gravity_vec_w  # [3]
    projected_gravity_b = quat_apply_inverse(body_quat_w, gravity_w)  # [B, 3]
    xy_squared = torch.sum(torch.square(projected_gravity_b[:, :2]), dim=1)
  else:
    # Use root link projected gravity / 默认使用根节点投影重力
    xy_squared = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
  return torch.exp(-xy_squared / std**2)


def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Penalize self-collisions.

  惩罚机器人自身连杆之间的自碰撞 (Self-Collision Cost)。

  When the sensor provides force history (from ``history_length > 0``),
  counts substeps where any contact force exceeds *force_threshold*.
  Falls back to the instantaneous ``found`` count otherwise.

  若接触传感器配置了历史缓冲，则统计接触力超过 force_threshold (默认 10N) 的物理子步数；
  否则退化为使用瞬时触碰标志布尔值。
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3] / 历史接触力张量
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
    return hit.sum(dim=-1).float()  # [B]
  assert data.found is not None
  return data.found.squeeze(-1)


def body_collision_penalty(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Penalize body collisions (excluding feet).

  惩罚非足部躯干连杆碰撞（如大腿、小腿、髋部、躯干撞击地面或障碍物）。

  This reward penalizes collisions of body parts like thigh, shin, hip, and torso
  with any object (ground, obstacles, etc.). Based on ABS training reward design.

  Args:
    env: The environment. / 仿真环境实例。
    sensor_name: Name of the contact sensor that tracks body collisions. / 躯干碰撞传感器名称。

  Returns:
    Tensor of shape [num_envs] with collision count (number of body parts in contact).
    处于碰撞接触状态的躯干部件计数张量。
  """
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  # Check if any body part has contact force above threshold
  # 检查是否有躯干部件接触力超过微小阈值 (0.1 N)
  # Shape: [num_envs, num_bodies, 3]
  contact_force_magnitude = torch.norm(sensor.data.force, dim=-1)
  # Count bodies with significant contact (force > 0.1 N)
  in_contact = (contact_force_magnitude > 0.1).float()
  return torch.sum(in_contact, dim=-1)


def feet_collision_penalty(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Penalize feet horizontal collisions (kicking obstacles/walls).

  惩罚足部水平侧向猛烈碰撞（如踢撞台阶立面、墙壁或障碍物侧面）。

  This reward detects when feet hit obstacles with large horizontal forces,
  such as kicking a step or wall. Based on ABS training reward design.

  The penalty triggers when horizontal force > 2 * vertical force + 10.0,
  indicating the foot is pushing sideways against something rather than
  standing on ground.

  触发几何判据：
    $$F_{\\text{horiz}} > 2 F_{\\text{vert}} + 10.0\\text{ N}$$
    表示足部侧向剪切力远超垂直支撑力，判定为绊倒或横向踢墙而非正常接地。

  Args:
    env: The environment. / 仿真环境。
    sensor_name: Name of the contact sensor that tracks feet contact forces. / 足部受力传感器名称。

  Returns:
    Tensor of shape [num_envs] with 1.0 if any foot has horizontal collision, 0.0 otherwise.
    布尔浮点张量，若任一足发生侧向撞击则为 1.0，否则为 0.0。
  """
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  # Force shape: [num_envs, num_feet, 3]
  # Horizontal force: XY components / 水平受力分量模长
  hor_footforce = torch.norm(sensor.data.force[:, :, 0:2], dim=-1)
  # Vertical force: Z component (absolute value) / 垂直受力分量绝对值
  ver_footforce = torch.abs(sensor.data.force[:, :, 2])
  # Detect horizontal collision: horizontal > 2 * vertical + 10
  # 判定侧向猛烈撞击
  foot_hor_col = torch.any(hor_footforce > 2 * ver_footforce + 10.0, dim=-1)
  return foot_hor_col.float()


def body_angular_velocity_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize excessive body angular velocities.

  惩罚躯干刚体过度的横滚与俯仰角速度：
    $$\\text{cost} = \\omega_x^2 + \\omega_y^2$$
  """
  asset: Entity = env.scene[asset_cfg.name]
  ang_vel = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :]
  ang_vel = ang_vel.squeeze(1)
  ang_vel_xy = ang_vel[:, :2]  # Don't penalize z-angular velocity / 仅惩罚横滚与俯仰，不惩罚偏航
  return torch.sum(torch.square(ang_vel_xy), dim=1)


def angular_momentum_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Penalize whole-body angular momentum to encourage natural arm swing.

  惩罚全身角动量平方，促成双臂自然反向摆动平衡躯干转矩：
    $$\\text{cost} = \\|\\mathbf{L}\\|^2$$
  """
  angmom_sensor: BuiltinSensor = env.scene[sensor_name]
  angmom = angmom_sensor.data
  angmom_magnitude_sq = torch.sum(torch.square(angmom), dim=-1)
  angmom_magnitude = torch.sqrt(angmom_magnitude_sq)
  env.extras["log"]["Metrics/angular_momentum_mean"] = torch.mean(angmom_magnitude)
  return angmom_magnitude_sq


def feet_air_time(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold_min: float = 0.05,
  threshold_max: float = 0.5,
  command_name: str | None = None,
  command_threshold: float = 0.5,
) -> torch.Tensor:
  """Reward feet air time.

  摆动足滞空时间奖励，鼓励形成节律规整的交替双足步态。

  当足部滞空时间落在适度步态窗口 $[t_{\\min}, t_{\\max}]$ 内时给予奖励；
  若机器人处于静止站立状态（期望速度低于阈值）则门控屏蔽该奖励，防止原地抬脚跺脚。
  """
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  current_air_time = sensor_data.current_air_time
  assert current_air_time is not None
  in_range = (current_air_time > threshold_min) & (current_air_time < threshold_max)
  reward = torch.sum(in_range.float(), dim=1)
  in_air = current_air_time > 0
  num_in_air = torch.sum(in_air.float())
  mean_air_time = torch.sum(current_air_time * in_air.float()) / torch.clamp(
    num_in_air, min=1
  )
  env.extras["log"]["Metrics/air_time_mean"] = mean_air_time
  if command_name is not None:
    total_command = _get_command_speed(env, command_name)
    scale = (total_command > command_threshold).float()
    reward *= scale
  return reward


def feet_clearance(
  env: ManagerBasedRlEnv,
  target_height: float,
  command_name: str | None = None,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize deviation from target clearance height, weighted by foot velocity.

  足部离地抬升高度偏差惩罚，以足部水平速度加权：
    $$\\text{cost} = \\sum_{i} |z_i - z_{\\text{target}}| \\cdot \\|\\mathbf{v}_{xy, i}\\|$$
  当足部水平运动剧烈（摆动相中期）时要求充分抬足跨越障碍，支撑相贴地时不受罚。
  """
  asset: Entity = env.scene[asset_cfg.name]
  foot_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]  # [B, N]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  delta = torch.abs(foot_z - target_height)  # [B, N]
  cost = torch.sum(delta * vel_norm, dim=1)  # [B]
  if command_name is not None:
    total_command = _get_command_speed(env, command_name)
    active = (total_command > command_threshold).float()
    cost = cost * active
  return cost


class feet_swing_height:
  """Penalize deviation from target swing height, evaluated at landing.

  触地着陆瞬间判定的摆动相足部峰值高度惩罚类。
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.sensor_name = cfg.params["sensor_name"]
    self.site_names = cfg.params["asset_cfg"].site_names
    self.peak_heights = torch.zeros(
      (env.num_envs, len(self.site_names)), device=env.device, dtype=torch.float32
    )
    self.step_dt = env.step_dt

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    target_height: float,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene[sensor_name]
    foot_heights = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
    in_air = contact_sensor.data.found == 0
    self.peak_heights = torch.where(
      in_air,
      torch.maximum(self.peak_heights, foot_heights),
      self.peak_heights,
    )
    first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)
    total_command = _get_command_speed(env, command_name)
    active = (total_command > command_threshold).float()
    error = self.peak_heights / target_height - 1.0
    cost = torch.sum(torch.square(error) * first_contact.float(), dim=1) * active
    num_landings = torch.sum(first_contact.float())
    peak_heights_at_landing = self.peak_heights * first_contact.float()
    mean_peak_height = torch.sum(peak_heights_at_landing) / torch.clamp(
      num_landings, min=1
    )
    env.extras["log"]["Metrics/peak_height_mean"] = mean_peak_height
    self.peak_heights = torch.where(
      first_contact,
      torch.zeros_like(self.peak_heights),
      self.peak_heights,
    )
    return cost


def feet_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize foot sliding (xy velocity while in contact).

  惩罚支撑相足部水平滑动（打滑成本）：
    $$\\text{cost} = \\sum_{i} \\|\\mathbf{v}_{xy, i}\\|^2 \\cdot \\mathbb{I}(\\text{contact}_i)$$
  有效消除拖脚与抓地打滑现象。
  """
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  total_command = _get_command_speed(env, command_name)
  active = (total_command > command_threshold).float()
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()  # [B, N]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_xy_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  vel_xy_norm_sq = torch.square(vel_xy_norm)  # [B, N]
  cost = torch.sum(vel_xy_norm_sq * in_contact, dim=1) * active
  num_in_contact = torch.sum(in_contact)
  mean_slip_vel = torch.sum(vel_xy_norm * in_contact) / torch.clamp(
    num_in_contact, min=1
  )
  env.extras["log"]["Metrics/slip_velocity_mean"] = mean_slip_vel
  return cost


def soft_landing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize high impact forces at landing to encourage soft footfalls.

  惩罚着陆瞬间的高接触碰撞冲击力，促成轻柔触地减振。
  """
  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force  # [B, N, 3]
  force_magnitude = torch.norm(forces, dim=-1)  # [B, N]
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)  # [B, N]
  landing_impact = force_magnitude * first_contact.float()  # [B, N]
  cost = torch.sum(landing_impact, dim=1)  # [B]
  num_landings = torch.sum(first_contact.float())
  mean_landing_force = torch.sum(landing_impact) / torch.clamp(num_landings, min=1)
  env.extras["log"]["Metrics/landing_force_mean"] = mean_landing_force
  if command_name is not None:
    total_command = _get_command_speed(env, command_name)
    active = (total_command > command_threshold).float()
    cost = cost * active
  return cost


class variable_posture:
  """Penalize deviation from default pose with speed-dependent tolerance.

  速度自适应默认姿态保持奖励类。

  Uses per-joint standard deviations to control how much each joint can deviate
  from default pose. Smaller std = stricter (less deviation allowed), larger
  std = more forgiving. The reward is: exp(-mean(error² / std²))

  根据前向运动线速度与角速度的大小动态切换三个速度区间的容差方差 $\\sigma_j$：
    1. 静止站立 (Standing, $v < v_{\\text{walk}}$)：严格保持默认站姿，方差极小；
    2. 行走 (Walking, $v_{\\text{walk}} \\le v < v_{\\text{run}}$)：适度容差，允许小腿大腿有规律摆动；
    3. 奔跑 (Running, $v \\ge v_{\\text{run}}$)：宽容差，允许大幅跨步与深屈膝。

  数学公式：
    $$r = \\exp\\left(-\\frac{1}{N_{\\text{joints}}} \\sum_{j=1}^{N_{\\text{joints}}} \\frac{(q_j - q_{0, j})^2}{\\sigma_j^2(v)}\\right)$$
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    self.default_joint_pos = default_joint_pos

    _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)

    _, _, std_standing = resolve_matching_names_values(
      data=cfg.params["std_standing"],
      list_of_strings=joint_names,
    )
    self.std_standing = torch.tensor(
      std_standing, device=env.device, dtype=torch.float32
    )

    _, _, std_walking = resolve_matching_names_values(
      data=cfg.params["std_walking"],
      list_of_strings=joint_names,
    )
    self.std_walking = torch.tensor(std_walking, device=env.device, dtype=torch.float32)

    _, _, std_running = resolve_matching_names_values(
      data=cfg.params["std_running"],
      list_of_strings=joint_names,
    )
    self.std_running = torch.tensor(std_running, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std_standing,
    std_walking,
    std_running,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    walking_threshold: float = 0.5,
    running_threshold: float = 1.5,
  ) -> torch.Tensor:
    del std_standing, std_walking, std_running  # Unused.
    from .circular_goal_command import CircularGoalTrackingCommand
    from .keyboard_command import KeyboardCircularGoalTrackingCommand
    from .reachable_goal_command import FixedSequentialGoalCommand, ReachableGoalCommand

    asset: Entity = env.scene[asset_cfg.name]
    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None

    # Handle different command types / 兼容提取不同命令项的综合行进速度
    if isinstance(
      command_term,
      (
        CircularGoalTrackingCommand,
        KeyboardCircularGoalTrackingCommand,
        ReachableGoalCommand,
        FixedSequentialGoalCommand,
      ),
    ):
      # CircularGoalTrackingCommand/ReachableGoalCommand/FixedSequentialGoalCommand:
      # use target_velocity directly
      total_speed = command_term.target_velocity
      if isinstance(total_speed, float):
        total_speed = torch.full((env.num_envs,), total_speed, device=env.device)
    else:
      # Standard velocity command: [lin_x, lin_y, ang_z]
      command = env.command_manager.get_command(command_name)
      assert command is not None
      linear_speed = torch.norm(command[:, :2], dim=1)
      angular_speed = torch.abs(command[:, 2])
      total_speed = linear_speed + angular_speed

    standing_mask = (total_speed < walking_threshold).float()
    walking_mask = (
      (total_speed >= walking_threshold) & (total_speed < running_threshold)
    ).float()
    running_mask = (total_speed >= running_threshold).float()

    std = (
      self.std_standing * standing_mask.unsqueeze(1)
      + self.std_walking * walking_mask.unsqueeze(1)
      + self.std_running * running_mask.unsqueeze(1)
    )

    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    desired_joint_pos = self.default_joint_pos[:, asset_cfg.joint_ids]
    error_squared = torch.square(current_joint_pos - desired_joint_pos)

    return torch.exp(-torch.mean(error_squared / (std**2), dim=1))


# ============================================================================
# Circular Goal Tracking Rewards / 圆弧及路径跟踪奖励函数族
# ============================================================================


def circular_goal_tracking_yaw(
  env: ManagerBasedRlEnv,
  command_name: str = "goal",
  std: float = 0.5,
) -> torch.Tensor:
  """Reward for tracking heading towards the goal.

  圆弧及自适应路径导航中面向当前目标的航向对齐高斯奖励。

  Works with CircularGoalTrackingCommand and ReachableGoalCommand which
  provide stable delta_yaw because the goal angle is in world frame.

  适用于 CircularGoalTrackingCommand 与 ReachableGoalCommand，两者在世界系下解算得到稳定的 $\\Delta \\psi$：
    $$r = \\exp\\left(-\\frac{\\Delta \\psi^2}{\\sigma^2}\\right)$$

  Args:
    env: The environment instance. / 仿真环境实例。
    command_name: Name of the goal tracking command term. / 目标命令项名称。
    std: Standard deviation for the exponential reward. / 高斯奖励标准差。

  Returns:
    Reward tensor of shape [num_envs] in range [0, 1].
    形状为 [num_envs]、取值范围在 [0, 1] 的奖励张量。
  """
  from .circular_goal_command import CircularGoalTrackingCommand
  from .keyboard_command import KeyboardCircularGoalTrackingCommand
  from .reachable_goal_command import FixedSequentialGoalCommand, ReachableGoalCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(
    command_term,
    (
      CircularGoalTrackingCommand,
      KeyboardCircularGoalTrackingCommand,
      ReachableGoalCommand,
      FixedSequentialGoalCommand,
    ),
  ), (
    f"Command '{command_name}' is not a CircularGoalTrackingCommand, "
    f"KeyboardCircularGoalTrackingCommand, ReachableGoalCommand, or FixedSequentialGoalCommand."
  )

  delta_yaw = command_term.delta_yaw  # [num_envs]
  return torch.exp(-torch.square(delta_yaw) / (std**2))


def circular_goal_tracking_velocity(
  env: ManagerBasedRlEnv,
  command_name: str = "goal",
  std: float = 0.5,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for tracking velocity towards the goal.

  沿目标前进方向投影线速度跟踪奖励。

  Unlike waypoint-based tracking, this rewards forward velocity in the
  direction of the goal.
  不同于传统单纯前向线速度追踪，该奖励将机体 2D 速度投影至当前目标方向角 $\\Delta \\psi$ 上：
    $$v_{\\text{proj}} = v_{bx} \\cos(\\Delta \\psi) + v_{by} \\sin(\\Delta \\psi)$$
    $$r = \\exp\\left(-\\frac{(v_{\\text{proj}} - v^*)^2}{\\sigma^2}\\right)$$

  Args:
    env: The environment instance. / 仿真环境实例。
    command_name: Name of the goal tracking command term. / 命令项名称。
    std: Standard deviation for the exponential reward. / 高斯方差。
    asset_cfg: Configuration for the robot entity. / 机器人配置。

  Returns:
    Reward tensor of shape [num_envs] in range [0, 1].
    标量奖励张量。
  """
  from .circular_goal_command import CircularGoalTrackingCommand
  from .keyboard_command import KeyboardCircularGoalTrackingCommand
  from .reachable_goal_command import FixedSequentialGoalCommand, ReachableGoalCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(
    command_term,
    (
      CircularGoalTrackingCommand,
      KeyboardCircularGoalTrackingCommand,
      ReachableGoalCommand,
      FixedSequentialGoalCommand,
    ),
  ), (
    f"Command '{command_name}' is not a CircularGoalTrackingCommand, "
    f"KeyboardCircularGoalTrackingCommand, ReachableGoalCommand, or FixedSequentialGoalCommand."
  )

  asset: Entity = env.scene[asset_cfg.name]

  # Get robot forward velocity / 提取机体坐标系下的 2D 线速度
  lin_vel_b = asset.data.root_link_lin_vel_b  # [num_envs, 3]

  # Get delta_yaw (angle from robot heading to goal direction)
  # 提取指向目标的相对偏航偏角
  delta_yaw = command_term.delta_yaw  # [num_envs]

  # Project velocity onto goal direction
  # In robot frame: goal direction is at angle delta_yaw from forward
  # 沿目标方向投影线速度
  vel_towards_goal = lin_vel_b[:, 0] * torch.cos(delta_yaw) + lin_vel_b[
    :, 1
  ] * torch.sin(delta_yaw)

  # Target velocity / 期望标量速度
  target_vel = command_term.target_velocity  # [num_envs]
  if isinstance(target_vel, float):
    target_vel = torch.full((env.num_envs,), target_vel, device=env.device)

  # Compute error / 计算投影速度跟踪误差
  vel_error = torch.square(vel_towards_goal - target_vel)

  return torch.exp(-vel_error / (std**2))


def circular_goal_ang_vel_tracking(
  env: ManagerBasedRlEnv,
  command_name: str = "goal",
  std: float = 0.5,
  heading_control_stiffness: float = 0.5,
  max_ang_vel: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for tracking angular velocity command derived from heading error.

  基于航向误差生成的平滑角速度指令跟踪奖励（训练稳定的核心机制）。

  This is the KEY reward for stable training. Instead of directly penalizing
  the heading error (which produces noisy gradients), we:
  1. Convert heading error to an angular velocity command
  2. Clip it to a reasonable range
  3. Reward matching the actual angular velocity to this command

  控制律映射机理：
    $$\\omega_z^* = \\text{clamp}(K_{\\text{stiff}} \\cdot \\Delta \\psi, -\\omega_{\\max}, \\omega_{\\max})$$
    $$r = \\exp\\left(-\\frac{(\\omega_z^* - \\omega_z)^2}{\\sigma^2}\\right)$$
  彻底避免直接对动态跳变的航向误差施加惩罚引发剧烈梯度噪声与转向震荡。

  Args:
    env: The environment instance. / 仿真环境实例。
    command_name: Name of the goal tracking command term. / 目标命令项名称。
    std: Standard deviation for the exponential reward. / 高斯方差。
    heading_control_stiffness: Gain for heading error to ang_vel conversion. / 偏航角速度比例刚度系数 $K_{\\text{stiff}}$。
    max_ang_vel: Maximum angular velocity command [rad/s]. / 期望角速度上限幅值 [rad/s]。
    asset_cfg: Configuration for the robot entity. / 机器人配置。

  Returns:
    Reward tensor of shape [num_envs] in range [0, 1].
    高斯跟踪奖励张量。
  """
  from .circular_goal_command import CircularGoalTrackingCommand
  from .keyboard_command import KeyboardCircularGoalTrackingCommand
  from .reachable_goal_command import FixedSequentialGoalCommand, ReachableGoalCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(
    command_term,
    (
      CircularGoalTrackingCommand,
      KeyboardCircularGoalTrackingCommand,
      ReachableGoalCommand,
      FixedSequentialGoalCommand,
    ),
  ), (
    f"Command '{command_name}' is not a CircularGoalTrackingCommand, "
    f"KeyboardCircularGoalTrackingCommand, ReachableGoalCommand, or FixedSequentialGoalCommand."
  )

  asset: Entity = env.scene[asset_cfg.name]

  # Convert heading error to angular velocity command
  # 将航向误差角线性转化为有界角速度跟踪指令
  delta_yaw = command_term.delta_yaw  # [num_envs]
  ang_vel_command = torch.clamp(
    heading_control_stiffness * delta_yaw,
    min=-max_ang_vel,
    max=max_ang_vel,
  )

  # Get actual angular velocity / 获取实际机体绕 Z 轴角速度
  actual_ang_vel_z = asset.data.root_link_ang_vel_b[:, 2]

  # Compute error / 计算角速度匹配误差
  ang_vel_error = torch.square(ang_vel_command - actual_ang_vel_z)

  return torch.exp(-ang_vel_error / (std**2))


def in_place_turn_bonus(
  env: ManagerBasedRlEnv,
  command_name: str = "goal",
  heading_threshold: float = 0.8,
  max_ang_vel: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for turning in place when heading error is large.

  当偏航误差显著偏大时激励原地快速自旋对准目标的前向门控奖励。

  Provides an additional reward signal specifically for rotating toward the goal
  when the heading error exceeds ``heading_threshold``.  The bonus scales
  linearly from zero at the threshold up to 1.0 at ±π, and is further
  multiplied by how well the robot is actually rotating in the goal direction.

  数学公式：
    $$\\text{gate} = \\text{clamp}\\left(\\frac{|\\Delta \\psi| - \\psi_{\\text{thresh}}}{\\pi - \\psi_{\\text{thresh}}}, 0, 1\\right)$$
    $$\\text{turn} = \\text{clamp}\\left(\\frac{\\omega_z \\cdot \\text{sgn}(\\Delta \\psi)}{\\omega_{\\max}}, 0, 1\\right)$$
    $$r = \\text{gate} \\cdot \\text{turn}$$

  Args:
    env: The environment instance. / 仿真环境实例。
    command_name: Name of the goal tracking command term. / 目标命令项名称。
    heading_threshold: Heading error below which no bonus is given [rad].
      Default 0.8 rad (≈ 46°). / 门控死区角度（默认 0.8 rad ≈ 46°）。
    max_ang_vel: Angular velocity normalisation factor [rad/s]. Default 1.0. / 归一化角速度基准值。
    asset_cfg: Configuration for the robot entity. / 机器人实体配置。

  Returns:
    Reward tensor of shape [num_envs] in range [0, 1].
    原地自旋对齐奖励张量。
  """
  import math

  from .circular_goal_command import CircularGoalTrackingCommand
  from .keyboard_command import KeyboardCircularGoalTrackingCommand
  from .reachable_goal_command import FixedSequentialGoalCommand, ReachableGoalCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(
    command_term,
    (
      CircularGoalTrackingCommand,
      KeyboardCircularGoalTrackingCommand,
      ReachableGoalCommand,
      FixedSequentialGoalCommand,
    ),
  ), (
    f"Command '{command_name}' is not a recognised goal command type. "
    f"Got {type(command_term).__name__}."
  )

  asset: Entity = env.scene[asset_cfg.name]
  delta_yaw = command_term.delta_yaw  # [num_envs], range [−π, π]
  actual_ang_vel_z = asset.data.root_link_ang_vel_b[:, 2]  # [num_envs]

  # Gate: 0 when |delta_yaw| <= threshold, grows linearly to 1 at ±π.
  # 门控因子：误差小于阈值时为 0，线性增长至 ±π 处为 1.0
  denominator = math.pi - heading_threshold
  gate = ((delta_yaw.abs() - heading_threshold) / denominator).clamp(min=0.0, max=1.0)

  # Correct-turn ratio: how well the robot rotates toward the goal.
  # 1.0 when turning at max_ang_vel in the right direction, 0 otherwise.
  # 有效自旋比率：同向旋转且转速达到 max_ang_vel 时为 1.0
  correct_turn = (actual_ang_vel_z * delta_yaw.sign() / max_ang_vel).clamp(
    min=0.0, max=1.0
  )

  return gate * correct_turn


# ============================================================================
# Goal Tracking Rewards / 通用目标点追踪奖励函数族
# ============================================================================


def tracking_goal_velocity(
  env: ManagerBasedRlEnv,
  command_name: str = "goal",
  std: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for tracking velocity towards the goal.

  通用目标导航任务中，沿目标连线方向的投影线速度跟踪奖励。

  Uses exponential reward similar to track_linear_velocity for smooth gradients
  and stable training. Computes error between current velocity projection
  onto goal direction and target velocity magnitude.

  数学公式：
    $$\\hat{\\mathbf{d}} = \\frac{\\mathbf{p}_{\\text{goal}} - \\mathbf{p}}{\\|\\mathbf{p}_{\\text{goal}} - \\mathbf{p}\\|}$$
    $$v_{\\text{proj}} = \\hat{\\mathbf{d}} \\cdot \\mathbf{v}_{xy}$$
    $$r = \\exp\\left(-\\frac{(v_{\\text{proj}} - v^*)^2}{\\sigma^2}\\right)$$

  Args:
    env: The environment instance. / 仿真环境实例。
    command_name: Name of the goal tracking command term. / 目标命令项名称。
    std: Standard deviation for the exponential reward (controls sensitivity). / 高斯标准差。
    asset_cfg: Configuration for the robot entity. / 机器人实体配置。

  Returns:
    Reward tensor of shape [num_envs] in range [0, 1].
    目标方向线速度匹配奖励张量。
  """
  from .goal_command import GoalTrackingCommand
  from .keyboard_command import KeyboardGoalTrackingCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, (GoalTrackingCommand, KeyboardGoalTrackingCommand)), (
    f"Command '{command_name}' is not a GoalTrackingCommand or KeyboardGoalTrackingCommand."
  )

  asset: Entity = env.scene[asset_cfg.name]

  # Get relative position to goal
  # KeyboardGoalTrackingCommand stores goal_pos_rel in robot frame
  # 提取目标相对向量与机器人速度
  if isinstance(command_term, KeyboardGoalTrackingCommand):
    target_pos_rel = command_term.goal_pos_rel  # [num_envs, 2] in robot frame
    # Transform robot velocity to robot frame for consistency
    cur_vel = asset.data.root_link_lin_vel_b[:, :2]  # [num_envs, 2]
  else:
    target_pos_rel = command_term.target_pos_rel  # [num_envs, 2] in world frame
    cur_vel = asset.data.root_link_lin_vel_w[:, :2]  # [num_envs, 2]

  norm = torch.norm(target_pos_rel, dim=-1, keepdim=True)
  target_vec_norm = target_pos_rel / (norm + 1e-5)

  # Project velocity onto goal direction
  # 投影速度至目标连线方向
  vel_projection = torch.sum(target_vec_norm * cur_vel, dim=-1)  # [num_envs]

  # Get target velocity magnitude (speed towards goal, always >= 0)
  target_vel = command_term.target_velocity  # [num_envs]

  # Compute velocity error (difference between projected and target)
  vel_error = torch.square(vel_projection - target_vel)

  # Use exponential reward for smooth gradients (same form as track_linear_velocity)
  reward = torch.exp(-vel_error / (std**2))

  return reward


def tracking_yaw(
  env: ManagerBasedRlEnv,
  command_name: str = "goal",
  std: float = 0.5,
) -> torch.Tensor:
  """Reward for tracking the heading towards the goal.

  通用目标追踪中面向目标的偏航角对准高斯奖励：
    $$r = \\exp\\left(-\\frac{\\Delta \\psi^2}{\\sigma^2}\\right)$$
  """
  from .goal_command import GoalTrackingCommand
  from .keyboard_command import KeyboardGoalTrackingCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, (GoalTrackingCommand, KeyboardGoalTrackingCommand)), (
    f"Command '{command_name}' is not a GoalTrackingCommand or KeyboardGoalTrackingCommand."
  )

  delta_yaw = command_term.delta_yaw  # [num_envs]
  return torch.exp(-torch.square(delta_yaw) / (std**2))


def tracking_ang_vel_yaw(
  env: ManagerBasedRlEnv,
  command_name: str = "goal",
  std: float = 0.5,
  heading_control_stiffness: float = 1.0,
  max_ang_vel: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for tracking yaw via angular velocity command (like velocity tracking).

  将目标偏航角误差转化为有界期望角速度指令并追踪的平滑控制奖励。

  This converts heading error to an angular velocity command, then rewards
  tracking that command. This is the SAME mechanism used in velocity tracking
  with heading_command=True, which produces much smoother training curves.

  控制律公式：
    $$\\omega_z^* = \\text{clamp}(K_{\\text{stiff}} \\cdot \\Delta \\psi, -\\omega_{\\max}, \\omega_{\\max})$$
    $$r = \\exp\\left(-\\frac{(\\omega_z^* - \\omega_z)^2}{\\sigma^2}\\right)$$
  """
  from .goal_command import GoalTrackingCommand
  from .keyboard_command import KeyboardGoalTrackingCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, (GoalTrackingCommand, KeyboardGoalTrackingCommand)), (
    f"Command '{command_name}' is not a GoalTrackingCommand or KeyboardGoalTrackingCommand."
  )

  asset: Entity = env.scene[asset_cfg.name]

  # Convert heading error to angular velocity command (same as velocity tracking)
  delta_yaw = command_term.delta_yaw  # [num_envs]
  ang_vel_command = torch.clamp(
    heading_control_stiffness * delta_yaw,
    min=-max_ang_vel,
    max=max_ang_vel,
  )

  # Get actual angular velocity
  actual_ang_vel_z = asset.data.root_link_ang_vel_b[:, 2]

  # Compute error between command and actual (same form as track_angular_velocity)
  ang_vel_error = torch.square(ang_vel_command - actual_ang_vel_z)

  return torch.exp(-ang_vel_error / (std**2))


def goal_approach_reward(
  env: ManagerBasedRlEnv,
  command_name: str = "goal",
  scale: float = 2.0,
) -> torch.Tensor:
  """Smooth reward for approaching the goal based on distance reduction.

  基于目标距离连续衰减的势能引导型平滑接近奖励 (Potential-based Reward Shaping)。

  This implements potential-based reward shaping for stable PPO training:
  - Uses exponential decay based on distance to goal
  - Provides dense, continuous gradient signal (no sparse jumps)
  - Scales reward based on how close the robot is to the goal

  数学形式：
    $$r = \\exp\\left(-\\frac{d_{\\text{goal}}}{d_{\\text{scale}}}\\right)$$
  距离目标越近奖励越大，提供全局连续密集的策略梯度更新引导。
  """
  from .goal_command import GoalTrackingCommand
  from .keyboard_command import KeyboardGoalTrackingCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, (GoalTrackingCommand, KeyboardGoalTrackingCommand)), (
    f"Command '{command_name}' is not a GoalTrackingCommand or KeyboardGoalTrackingCommand."
  )

  # Get distance to current goal / 提取当前至目标的几何欧氏距离
  distance = command_term.target_distance  # [num_envs]

  # Exponential reward: closer = higher reward, with smooth gradients
  reward = torch.exp(-distance / scale)

  return reward


def goal_reached_bonus(
  env: ManagerBasedRlEnv,
  command_name: str = "goal",
) -> torch.Tensor:
  """Bonus reward for reaching a goal.

  目标成功到达瞬时触发稀疏奖励 (Sparse Milestone Bonus)。

  Gives a one-time bonus when the robot reaches a goal (detected by
  reach_goal_timer transitioning from 0 to positive).
  """
  from .goal_command import GoalTrackingCommand
  from .keyboard_command import KeyboardGoalTrackingCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, (GoalTrackingCommand, KeyboardGoalTrackingCommand)), (
    f"Command '{command_name}' is not a GoalTrackingCommand or KeyboardGoalTrackingCommand."
  )

  # KeyboardGoalTrackingCommand doesn't track goal reaching
  if isinstance(command_term, KeyboardGoalTrackingCommand):
    return torch.zeros(env.num_envs, device=env.device)

  # Reward when newly reached (timer is at exactly dt)
  just_reached = (command_term.reach_goal_timer > 0) & (
    command_term.reach_goal_timer <= env.step_dt * 1.5
  )
  return just_reached.float()


def heading_rate_penalty(
  env: ManagerBasedRlEnv,
  command_name: str = "goal",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize excessive angular velocity when not needing to turn.

  在无需大幅转向（偏航误差极小）时惩罚机体高频晃动转矩。

  Encourages smooth turning by penalizing high yaw rate when heading
  error is small.

  数学公式：
    $$\\text{scale} = \\text{clamp}\\left(1.0 - \\frac{|\\Delta \\psi|}{0.5}, 0, 1\\right)$$
    $$\\text{penalty} = \\omega_z^2 \\cdot \\text{scale}$$
  """
  from .goal_command import GoalTrackingCommand
  from .keyboard_command import KeyboardGoalTrackingCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, (GoalTrackingCommand, KeyboardGoalTrackingCommand)), (
    f"Command '{command_name}' is not a GoalTrackingCommand or KeyboardGoalTrackingCommand."
  )

  asset: Entity = env.scene[asset_cfg.name]

  # Get heading error and angular velocity
  delta_yaw = torch.abs(command_term.delta_yaw)  # [num_envs]
  yaw_rate = asset.data.root_link_ang_vel_b[:, 2]  # [num_envs]

  # Penalize high yaw rate when heading error is small
  # Scale factor decreases penalty when large turn is needed
  turn_needed_scale = torch.clamp(1.0 - delta_yaw / 0.5, min=0.0, max=1.0)
  penalty = torch.square(yaw_rate) * turn_needed_scale

  return penalty


class goal_tracking_posture:
  """Penalize deviation from default pose for goal tracking tasks.

  目标导航跟踪任务下的速度自适应关节姿态保持正则项。

  Similar to variable_posture but adapted for goal tracking where the command
  format is [delta_yaw, delta_next_yaw, target_velocity] instead of
  [lin_vel_x, lin_vel_y, ang_vel_z].
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    self.default_joint_pos = default_joint_pos

    _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)

    _, _, std_standing = resolve_matching_names_values(
      data=cfg.params["std_standing"],
      list_of_strings=joint_names,
    )
    self.std_standing = torch.tensor(
      std_standing, device=env.device, dtype=torch.float32
    )

    _, _, std_walking = resolve_matching_names_values(
      data=cfg.params["std_walking"],
      list_of_strings=joint_names,
    )
    self.std_walking = torch.tensor(std_walking, device=env.device, dtype=torch.float32)

    _, _, std_running = resolve_matching_names_values(
      data=cfg.params["std_running"],
      list_of_strings=joint_names,
    )
    self.std_running = torch.tensor(std_running, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std_standing,
    std_walking,
    std_running,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    walking_threshold: float = 0.5,
    running_threshold: float = 1.5,
  ) -> torch.Tensor:
    del std_standing, std_walking, std_running  # Unused.
    from .goal_command import GoalTrackingCommand
    from .keyboard_command import KeyboardGoalTrackingCommand

    asset: Entity = env.scene[asset_cfg.name]

    # Get command term to access target velocity
    command_term = env.command_manager.get_term(command_name)

    if isinstance(command_term, (GoalTrackingCommand, KeyboardGoalTrackingCommand)):
      # For goal tracking: use target_velocity as the speed indicator
      total_speed = command_term.target_velocity.clone()
    else:
      # Fallback for velocity commands
      command = env.command_manager.get_command(command_name)
      assert command is not None
      linear_speed = torch.norm(command[:, :2], dim=1)
      angular_speed = torch.abs(command[:, 2])
      total_speed = linear_speed + angular_speed

    standing_mask = (total_speed < walking_threshold).float()
    walking_mask = (
      (total_speed >= walking_threshold) & (total_speed < running_threshold)
    ).float()
    running_mask = (total_speed >= running_threshold).float()

    std = (
      self.std_standing * standing_mask.unsqueeze(1)
      + self.std_walking * walking_mask.unsqueeze(1)
      + self.std_running * running_mask.unsqueeze(1)
    )

    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    desired_joint_pos = self.default_joint_pos[:, asset_cfg.joint_ids]
    error_squared = torch.square(current_joint_pos - desired_joint_pos)

    return torch.exp(-torch.mean(error_squared / (std**2), dim=1))


# ============================================================================
# Velocity Tracking Metrics Logging (Zero-weight reward for WandB logging)
# ============================================================================


def circular_goal_velocity_tracking_log(
  env: ManagerBasedRlEnv,
  command_name: str = "goal",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Compute and log velocity tracking metrics for goal tasks.

  计算并向实验监控平台 (WandB) 记录速度与航向跟踪状态指标（权重为零，仅作为日志回调函数）。

  The metrics logged are:
  - Metrics/actual_forward_velocity: Robot's actual forward velocity (m/s)
  - Metrics/target_velocity: Commanded target velocity (m/s)
  - Metrics/velocity_error: Absolute difference between actual and target (m/s)
  - Metrics/velocity_error_signed: Signed difference (actual - target) (m/s)
  - Metrics/heading_error: Heading error in radians

  Args:
    env: The environment instance. / 仿真环境实例。
    command_name: Name of the goal tracking command term. / 目标命令项名称。
    asset_cfg: Configuration for the robot asset. / 机器人资源配置。

  Returns:
    Tensor of shape [num_envs] with zeros (this is purely for logging).
    全零张量（不影响总收益更新）。
  """
  from .circular_goal_command import CircularGoalTrackingCommand
  from .keyboard_command import KeyboardCircularGoalTrackingCommand
  from .reachable_goal_command import FixedSequentialGoalCommand, ReachableGoalCommand

  command_term = env.command_manager.get_term(command_name)
  if not isinstance(
    command_term,
    (
      CircularGoalTrackingCommand,
      KeyboardCircularGoalTrackingCommand,
      ReachableGoalCommand,
      FixedSequentialGoalCommand,
    ),
  ):
    return torch.zeros(env.num_envs, device=env.device)

  # Get robot entity / 获取机器人场景实体
  asset: Entity = env.scene[asset_cfg.name]

  # Get robot's linear velocity in body frame / 机体坐标系下的 2D 线速度
  lin_vel_b = asset.data.root_link_lin_vel_b[:, :2]  # [num_envs, 2]

  # Get heading error (delta_yaw) / 航向误差角
  delta_yaw = command_term.delta_yaw  # [num_envs]

  # Compute velocity towards goal direction (projected onto goal direction)
  # Forward velocity component in goal direction
  actual_velocity = lin_vel_b[:, 0] * torch.cos(delta_yaw) + lin_vel_b[
    :, 1
  ] * torch.sin(delta_yaw)

  # Get target velocity / 期望目标标量线速度
  target_velocity = command_term.target_velocity  # [num_envs]

  # Compute velocity errors / 计算绝对与有符号速度误差
  velocity_error = torch.abs(actual_velocity - target_velocity)
  velocity_error_signed = actual_velocity - target_velocity

  # Log metrics to WandB via env.extras["log"]
  if "log" in env.extras:
    env.extras["log"]["Metrics/actual_forward_velocity"] = torch.mean(actual_velocity)
    env.extras["log"]["Metrics/target_velocity"] = torch.mean(target_velocity)
    env.extras["log"]["Metrics/velocity_error"] = torch.mean(velocity_error)
    env.extras["log"]["Metrics/velocity_error_signed"] = torch.mean(
      velocity_error_signed
    )

    # Also log heading error for completeness
    heading_error = torch.abs(delta_yaw)
    env.extras["log"]["Metrics/heading_error"] = torch.mean(heading_error)

  # Return zeros (this reward has weight=0, used only for logging)
  return torch.zeros(env.num_envs, device=env.device)


def directional_safety_speed_penalty(
  env: ManagerBasedRlEnv,
  forward_sensor_name: str = "raycast",
  left_sensor_name: str = "raycast_left",
  right_sensor_name: str = "raycast_right",
  skip_ground_cols: int = 3,
  safety_margin_m: float = 0.10,
  reaction_time_s: float = 0.02,
  braking_time_s: float = 0.25,
  side_point_forward_offset_m: float = 0.35,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize directional approach speed that exceeds the stop-time envelope.

  方向感知安全速度超标碰撞惩罚项（Directional Safety Velocity Envelope Penalty）。

  根据前向、左向、右向激光雷达传感器实时测距净空，计算各方向安全速度极限：
    $$v_{\\text{limit}, k} = \\frac{d_{\\text{clearance}, k} - d_{\\text{margin}}}{t_{\\text{react}} + t_{\\text{brake}}}$$
  结合刚体线速度与旋转角速度推导前向与左右两翼在障碍物方向的瞬时逼近速率，
  惩罚超出安全速度极限的侵入分量：
    $$\\text{penalty} = \\max_{k \\in \\{\\text{front}, \\text{left}, \\text{right}\\}} \\max(0, v_k - v_{\\text{limit}, k})$$
  """
  asset: Entity = env.scene[asset_cfg.name]

  front_clearance = min_raycast_clearance(
    env.scene[forward_sensor_name].data.distances,
    skip_ground_cols=skip_ground_cols,
  )
  left_clearance = min_raycast_clearance(
    env.scene[left_sensor_name].data.distances,
    skip_ground_cols=skip_ground_cols,
  )
  right_clearance = min_raycast_clearance(
    env.scene[right_sensor_name].data.distances,
    skip_ground_cols=skip_ground_cols,
  )

  front_speed, left_speed, right_speed = compute_directional_approach_speeds(
    asset.data.root_link_lin_vel_b[:, :2],
    asset.data.root_link_ang_vel_b[:, 2],
    side_point_forward_offset_m=side_point_forward_offset_m,
  )

  speed_limits = torch.stack(
    [
      compute_safe_speed_limit(
        front_clearance,
        safety_margin_m=safety_margin_m,
        reaction_time_s=reaction_time_s,
        braking_time_s=braking_time_s,
      ),
      compute_safe_speed_limit(
        left_clearance,
        safety_margin_m=safety_margin_m,
        reaction_time_s=reaction_time_s,
        braking_time_s=braking_time_s,
      ),
      compute_safe_speed_limit(
        right_clearance,
        safety_margin_m=safety_margin_m,
        reaction_time_s=reaction_time_s,
        braking_time_s=braking_time_s,
      ),
    ],
    dim=1,
  )
  directional_speeds = torch.stack([front_speed, left_speed, right_speed], dim=1)
  return torch.clamp(directional_speeds - speed_limits, min=0.0).amax(dim=1)
  asset: Entity = env.scene[asset_cfg.name]

  front_clearance = min_raycast_clearance(
    env.scene[forward_sensor_name].data.distances,
    skip_ground_cols=skip_ground_cols,
  )
  left_clearance = min_raycast_clearance(
    env.scene[left_sensor_name].data.distances,
    skip_ground_cols=skip_ground_cols,
  )
  right_clearance = min_raycast_clearance(
    env.scene[right_sensor_name].data.distances,
    skip_ground_cols=skip_ground_cols,
  )

  front_speed, left_speed, right_speed = compute_directional_approach_speeds(
    asset.data.root_link_lin_vel_b[:, :2],
    asset.data.root_link_ang_vel_b[:, 2],
    side_point_forward_offset_m=side_point_forward_offset_m,
  )

  speed_limits = torch.stack(
    [
      compute_safe_speed_limit(
        front_clearance,
        safety_margin_m=safety_margin_m,
        reaction_time_s=reaction_time_s,
        braking_time_s=braking_time_s,
      ),
      compute_safe_speed_limit(
        left_clearance,
        safety_margin_m=safety_margin_m,
        reaction_time_s=reaction_time_s,
        braking_time_s=braking_time_s,
      ),
      compute_safe_speed_limit(
        right_clearance,
        safety_margin_m=safety_margin_m,
        reaction_time_s=reaction_time_s,
        braking_time_s=braking_time_s,
      ),
    ],
    dim=1,
  )
  directional_speeds = torch.stack([front_speed, left_speed, right_speed], dim=1)
  return torch.clamp(directional_speeds - speed_limits, min=0.0).amax(dim=1)
