"""Observation terms for locomotion, goal tracking, raycast perception, and sensor noise simulation.

观测项算子集合 (涵盖运动学、光线投射感知、航路点追踪与真实传感器噪声仿真):
1. 足底状态与接触观测 (Foot & Contact Observations):
   - `foot_height`: 足端参考点在世界系下的高度 $z$
   - `foot_air_time`: 足端在空中的腾空持续时间 (Air Time)
   - `foot_contact`: 触地二值指示观测 $(F > 0)$
   - `foot_contact_forces`: 对数压缩接触力特征 $\text{sign}(F) \cdot \ln(1 + |F|)$
2. 测距与地形感知观测 (Raycast & Terrain Perception):
   - `raycast_distances`: 归一化深度网格感知，注入 VL53L8CX ToF 测距噪声模型、近场遮挡 DR 与假极大值 (False-Max) 尖峰模拟
   - `height_scan_observations`: 基于垂直射线网格的地表起伏相对高度扫描特征
3. 目标与航向追踪观测 (Goal & Heading Commands):
   - `goal_heading_command` / `circular_goal_command` / `reachable_goal_command`: 航向偏差与期望线速度观测
   - `goal_relative_position`: 机体坐标系下的目标相对 2D 坐标
   - `goal_distance`: 目标欧氏距离标量
4. 实机对齐与日志项 (Deployment Alignment & Logging):
   - `ball_observation_placeholder`: 7 维全零观测槽位，保持强化学习策略输入维度与部署 ONNX 模型一致
   - `circular_goal_velocity_tracking_metrics`: 实时前向投影速度跟踪误差计算并输出至 WandB
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, RayCastSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _raycast_corner_mask(
  num_rays: int,
  sensor_width: int,
  corner_width: int,
  device: torch.device,
) -> torch.Tensor:
  """Return a per-ray mask for square-grid corner zones.

  计算二维正方形传感器阵列四个角落区域的布尔掩码 (用于模拟角落区域透镜畸变与信噪比劣化):
  - 判定条件: 行索引属于前/后 `corner_width` 行，且列索引属于左/右 `corner_width` 列
  """
  corner_mask = torch.zeros(num_rays, dtype=torch.bool, device=device)
  if sensor_width <= 0 or num_rays % sensor_width != 0:
    return corner_mask

  sensor_height = num_rays // sensor_width
  corner_width = max(0, min(corner_width, sensor_width, sensor_height))
  if corner_width <= 0:
    return corner_mask

  ray_ids = torch.arange(num_rays, device=device)
  rows = ray_ids // sensor_width
  cols = ray_ids % sensor_width
  row_corner = (rows < corner_width) | (rows >= sensor_height - corner_width)
  col_corner = (cols < corner_width) | (cols >= sensor_width - corner_width)
  return row_corner & col_corner


def _vl53l8cx_false_max_probability(
  distances_m: torch.Tensor,
  max_distance: float,
  hit_mask: torch.Tensor,
  corner_mask: torch.Tensor,
  ray_dirs_w: torch.Tensor | None = None,
  normals_w: torch.Tensor | None = None,
  invalid_distance_start_m: float = 0.0,
  invalid_prob_at_max: float = 0.0,
  corner_invalid_prob_extra: float = 0.0,
  shallow_incidence_invalid_prob: float = 0.0,
  shallow_incidence_cos_start: float = 0.35,
  shallow_incidence_cos_full: float = 0.08,
) -> torch.Tensor:
  """Approximate false-max probability for low-confidence VL53L8CX hits.

  真实 VL53L8CX ToF 传感器低置信度测距假极大值 (False-Max / 8.0m 无碰撞误报) 概率建模:
  1. 远距离衰减项: 距离越远，返回信号越微弱，触发无障碍误报的概率线性增加
  2. 视场边缘与角落项: 传感器四个角落透镜边缘光通量衰减，施加额外误报偏置
  3. 掠射角 (Grazing / Shallow Incidence) 项:
     $$\cos(\theta) = \left|\frac{\mathbf{v}_{\text{ray}}}{\|\mathbf{v}_{\text{ray}}\|} \cdot \frac{\mathbf{n}}{\|\mathbf{n}\|}\right|$$
     当光线与表面法向量夹角接近 90 度 ($\cos(\theta) \to 0$) 时，漫反射返回光斑微弱，极易丢失目标并突变至最大测量距离
  """
  invalid_prob = distances_m.new_zeros(distances_m.shape)

  if invalid_prob_at_max > 0.0:
    invalid_start_m = max(0.0, min(invalid_distance_start_m, max_distance))
    ramp_den = max(max_distance - invalid_start_m, 1e-6)
    distance_ramp = ((distances_m - invalid_start_m) / ramp_den).clamp(0.0, 1.0)
    invalid_prob = invalid_prob + distance_ramp * invalid_prob_at_max

  if corner_invalid_prob_extra > 0.0 and bool(torch.any(corner_mask)):
    invalid_prob = invalid_prob + (
      corner_mask.to(distances_m.dtype).unsqueeze(0) * corner_invalid_prob_extra
    )

  if (
    shallow_incidence_invalid_prob > 0.0
    and ray_dirs_w is not None
    and normals_w is not None
  ):
    ray_dirs_unit = ray_dirs_w / ray_dirs_w.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    normals_unit = normals_w / normals_w.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    normal_alignment = torch.abs(torch.sum(ray_dirs_unit * normals_unit, dim=-1))
    shallow_den = max(
      shallow_incidence_cos_start - shallow_incidence_cos_full,
      1e-6,
    )
    shallow_ramp = (
      (shallow_incidence_cos_start - normal_alignment) / shallow_den
    ).clamp(0.0, 1.0)
    invalid_prob = invalid_prob + shallow_ramp * shallow_incidence_invalid_prob

  return torch.where(hit_mask, invalid_prob.clamp(0.0, 1.0), invalid_prob.new_zeros(()))


def foot_height(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Get foot sites vertical height in world coordinates.

  获取机器人各足底 Site 在世界坐标系下的绝对 Z 轴高度 (num_envs, num_sites)。
  """
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.site_pos_w[:, asset_cfg.site_ids, 2]  # (num_envs, num_sites)


def foot_air_time(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Get elapsed air time since last ground contact for each foot.

  获取每个脚自上一次触地以来的腾空持续时间 (秒)。
  """
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  current_air_time = sensor_data.current_air_time
  assert current_air_time is not None
  return current_air_time


def foot_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Get binary foot contact status (1.0 for contact, 0.0 for in-air).

  获取各足端触地状态的二值布尔指示特征 (1.0 触地, 0.0 腾空)。
  """
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.found is not None
  return (sensor_data.found > 0).float()


def foot_contact_forces(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Get log-scaled foot contact force observations.

  获取经过对数压缩变换后的足端三维接触反作用力:
  $$f_{\text{obs}} = \text{sign}(F) \cdot \ln(1 + |F|)$$
  避免冲击接触力极大值破坏神经网络梯度的数值稳定性。
  """
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.force is not None
  forces_flat = sensor_data.force.flatten(start_dim=1)  # [B, N*3]
  return torch.sign(forces_flat) * torch.log1p(torch.abs(forces_flat))


def raycast_distances(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  near_occlusion_prob: float = 0.0,
  near_occlusion_distance_range: tuple[float, float] = (0.02, 0.08),
  near_occlusion_ray_prob: float = 0.9,
  near_occlusion_full_frame_prob: float = 0.35,
  spike_max_prob: float = 0.0,
  spike_bottom_rows_prob: float = 0.0,
  sensor_width: int = 8,
  vl53l8cx_noise_std_min_m: float = 0.0,
  vl53l8cx_noise_rel_std: float = 0.0,
  vl53l8cx_corner_rel_std_extra: float = 0.0,
  vl53l8cx_invalid_distance_start_m: float = 0.0,
  vl53l8cx_invalid_prob_at_max: float = 0.0,
  vl53l8cx_corner_invalid_prob_extra: float = 0.0,
  vl53l8cx_corner_width: int = 2,
  vl53l8cx_shallow_incidence_invalid_prob: float = 0.0,
  vl53l8cx_shallow_incidence_cos_start: float = 0.35,
  vl53l8cx_shallow_incidence_cos_full: float = 0.08,
) -> torch.Tensor:
  """Get normalized raycast distances with domain randomization and ToF sensor noise.

  获取归一化光线投射 (Raycast) 测距观测特征:
  - 测距值以 `max_distance` 归一化至 $[0, 1]$: 0 表示原点碰撞，1 表示无障碍物探测 (达到最大量程)
  - 集成 VL53L8CX 8x8 固态 ToF 多区深度传感器的真实噪声退化模型:
    1. 距离成正比的标准差高斯测量噪声与角落区域附加方差
    2. 掠射角与远距离导致的低置信度假极大值 (False-Max / 8m) 突变率
  - 集成近场遮挡域随机化 (Near-Field Occlusion DR): 模拟身体结构或近处杂物遮挡
  - 集成底部射线行接地尖峰噪声 (Spike DR): 模拟地面接近导致的 ToF 测距失真
  """
  sensor: RayCastSensor = env.scene[sensor_name]
  distances = sensor.data.distances
  max_distance = sensor.cfg.max_distance

  distances_m = distances
  if distances.ndim == 2 and (
    vl53l8cx_noise_std_min_m > 0.0
    or vl53l8cx_noise_rel_std > 0.0
    or vl53l8cx_corner_rel_std_extra > 0.0
    or vl53l8cx_invalid_prob_at_max > 0.0
    or vl53l8cx_corner_invalid_prob_extra > 0.0
    or vl53l8cx_shallow_incidence_invalid_prob > 0.0
  ):
    num_envs, num_rays = distances.shape
    if num_envs > 0 and num_rays > 0:
      distances_m = distances.clone()
      hit_mask = distances_m < max_distance

      corner_mask = _raycast_corner_mask(
        num_rays,
        sensor_width,
        vl53l8cx_corner_width,
        distances.device,
      )

      if (
        vl53l8cx_noise_std_min_m > 0.0
        or vl53l8cx_noise_rel_std > 0.0
        or vl53l8cx_corner_rel_std_extra > 0.0
      ):
        rel_std = distances_m.new_full((num_rays,), vl53l8cx_noise_rel_std)
        if vl53l8cx_corner_rel_std_extra > 0.0:
          rel_std = rel_std.clone()
          rel_std[corner_mask] += vl53l8cx_corner_rel_std_extra
        noise_std_m = torch.maximum(
          distances_m * rel_std.unsqueeze(0),
          distances_m.new_full(distances_m.shape, vl53l8cx_noise_std_min_m),
        )
        noise = torch.randn_like(distances_m) * noise_std_m
        distances_m = torch.where(hit_mask, distances_m + noise, distances_m)
        distances_m = distances_m.clamp(0.0, max_distance)

      if (
        vl53l8cx_invalid_prob_at_max > 0.0
        or vl53l8cx_corner_invalid_prob_extra > 0.0
        or vl53l8cx_shallow_incidence_invalid_prob > 0.0
      ):
        ray_dirs_w = sensor.data.hit_pos_w - sensor.data.pos_w.unsqueeze(1)
        invalid_prob = _vl53l8cx_false_max_probability(
          distances_m=distances_m,
          max_distance=float(max_distance),
          hit_mask=hit_mask,
          corner_mask=corner_mask,
          ray_dirs_w=ray_dirs_w,
          normals_w=sensor.data.normals_w,
          invalid_distance_start_m=vl53l8cx_invalid_distance_start_m,
          invalid_prob_at_max=vl53l8cx_invalid_prob_at_max,
          corner_invalid_prob_extra=vl53l8cx_corner_invalid_prob_extra,
          shallow_incidence_invalid_prob=vl53l8cx_shallow_incidence_invalid_prob,
          shallow_incidence_cos_start=vl53l8cx_shallow_incidence_cos_start,
          shallow_incidence_cos_full=vl53l8cx_shallow_incidence_cos_full,
        )
        invalid_mask = (torch.rand_like(distances_m) < invalid_prob) & hit_mask
        distances_m = torch.where(
          invalid_mask,
          distances_m.new_full(distances_m.shape, max_distance),
          distances_m,
        )

  # Normalize to [0, 1] range.
  normalized = distances_m / max_distance

  # --- Near-field occlusion DR ---
  result = normalized
  if near_occlusion_prob > 0.0 and normalized.ndim == 2:
    num_envs, num_rays = normalized.shape
    if num_envs > 0 and num_rays > 0:
      trigger_mask = (
        torch.rand(num_envs, device=normalized.device) < near_occlusion_prob
      )
      if bool(torch.any(trigger_mask)):
        lo_m, hi_m = near_occlusion_distance_range
        lo_m = max(0.0, min(float(lo_m), float(max_distance)))
        hi_m = max(lo_m + 1e-6, min(float(hi_m), float(max_distance)))
        lo_n = lo_m / max_distance
        hi_n = hi_m / max_distance

        occluded = normalized.clone()
        trigger_ids = torch.nonzero(trigger_mask, as_tuple=False).squeeze(1)
        n_trigger = int(trigger_ids.numel())
        if n_trigger > 0:
          # Per-ray random distances for realism.
          near_values = (
            torch.rand((n_trigger, num_rays), device=normalized.device) * (hi_n - lo_n)
            + lo_n
          )
          full_mask = (
            torch.rand(n_trigger, device=normalized.device)
            < near_occlusion_full_frame_prob
          )
          if bool(torch.any(full_mask)):
            full_ids = trigger_ids[full_mask]
            occluded[full_ids, :] = near_values[full_mask]
          partial_mask = ~full_mask
          if bool(torch.any(partial_mask)):
            partial_ids = trigger_ids[partial_mask]
            ray_mask = (
              torch.rand((partial_ids.numel(), num_rays), device=normalized.device)
              < near_occlusion_ray_prob
            )
            partial_obs = occluded[partial_ids, :]
            occluded[partial_ids, :] = torch.where(
              ray_mask, near_values[partial_mask], partial_obs
            )
        result = occluded

  # --- Spike DR: random pixels jump to 1.0 (max-distance / no-obstacle) ---
  # Bottom 2 rows have higher probability due to ground-proximity false-max
  # readings observed on the real sensor.
  if (spike_max_prob > 0.0 or spike_bottom_rows_prob > 0.0) and result.ndim == 2:
    num_envs, num_rays = result.shape
    if num_envs > 0 and num_rays > 0:
      spike_probs = result.new_full((num_rays,), spike_max_prob)
      n_bottom = 2 * sensor_width
      if spike_bottom_rows_prob > 0.0 and 0 < n_bottom <= num_rays:
        spike_probs[-n_bottom:] = spike_bottom_rows_prob
      spike_mask = torch.rand(
        num_envs, num_rays, device=result.device
      ) < spike_probs.unsqueeze(0)
      result = torch.where(spike_mask, result.new_ones(result.shape), result)

  return result.clamp(0.0, 1.0)


def height_scan_observations(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  base_height: float = 0.9,
) -> torch.Tensor:
  """Get terrain height observations relative to robot base height.

  获取地表高度相对扫描特征 (主要供 Critic 评价网络进行特权学习 Privileged Learning):
  - 下向垂直射线测量地表距离 $d$
  - 相对标称高度偏移: $h_{\text{rel}} = h_{\text{base}} - d$
  - 正值表示凸起障碍物，负值表示坑洼凹陷，截断在 $[-1, 1]$ 米区间
  """
  sensor: RayCastSensor = env.scene[sensor_name]

  # Get ray distances (distance from sensor to ground)
  distances = sensor.data.distances  # [num_envs, num_rays]

  # Compute terrain heights relative to expected base height
  relative_heights = base_height - distances

  # Clip to [-1, 1] range for normalization
  return torch.clip(relative_heights, -1.0, 1.0)


# ============================================================================
# Goal Tracking Observations
# ============================================================================


def goal_heading_command(
  env: ManagerBasedRlEnv, command_name: str = "goal"
) -> torch.Tensor:
  """Get the goal tracking command [delta_yaw, delta_next_yaw, target_velocity].

  获取航路点追踪主指令观测 [num_envs, 3]: (当前航向偏差, 下一路标航向偏差, 期望线速度)。
  """
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  return command


def goal_relative_position(
  env: ManagerBasedRlEnv, command_name: str = "goal"
) -> torch.Tensor:
  """Get relative position to current goal in robot frame.

  获取当前目标航路点在机器人局部坐标系下的二维相对位置 $(x_b, y_b)$:
  $$\mathbf{p}_{\text{goal}}^b = \mathbf{R}_{\text{robot}}^{-1} (\mathbf{p}_{\text{goal}}^w - \mathbf{p}_{\text{robot}}^w)$$
  """
  from .goal_command import GoalTrackingCommand
  from .keyboard_command import KeyboardGoalTrackingCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, (GoalTrackingCommand, KeyboardGoalTrackingCommand)), (
    f"Command '{command_name}' is not a GoalTrackingCommand or KeyboardGoalTrackingCommand."
  )

  # KeyboardGoalTrackingCommand stores goal_pos_rel directly in robot frame
  if isinstance(command_term, KeyboardGoalTrackingCommand):
    return command_term.goal_pos_rel

  # GoalTrackingCommand: Get relative position in world frame
  target_pos_rel_w = command_term.target_pos_rel  # [num_envs, 2]

  # Transform to robot frame
  robot: Entity = env.scene[command_term.cfg.entity_name]
  robot_quat = robot.data.root_link_quat_w  # [num_envs, 4]

  # Create 3D vector for transformation
  target_pos_3d = torch.zeros(env.num_envs, 3, device=env.device, dtype=torch.float32)
  target_pos_3d[:, :2] = target_pos_rel_w

  # Transform to robot frame
  from mjlab.utils.lab_api.math import quat_apply_inverse

  target_pos_b = quat_apply_inverse(robot_quat, target_pos_3d)

  return target_pos_b[:, :2]


def goal_distance(env: ManagerBasedRlEnv, command_name: str = "goal") -> torch.Tensor:
  """Get distance to current goal.

  获取机器人至当前目标点的水平欧氏距离标量 [num_envs, 1]。
  """
  from .goal_command import GoalTrackingCommand
  from .keyboard_command import KeyboardGoalTrackingCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, (GoalTrackingCommand, KeyboardGoalTrackingCommand)), (
    f"Command '{command_name}' is not a GoalTrackingCommand or KeyboardGoalTrackingCommand."
  )
  return command_term.target_distance.unsqueeze(-1)


def goal_heading_error(
  env: ManagerBasedRlEnv, command_name: str = "goal"
) -> torch.Tensor:
  """Get heading error to current and next goal.

  获取针对当前目标与预瞄下一目标的偏航角航向偏差特征 [num_envs, 2]: [delta_yaw, delta_next_yaw]。
  """
  from .goal_command import GoalTrackingCommand
  from .keyboard_command import KeyboardGoalTrackingCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, (GoalTrackingCommand, KeyboardGoalTrackingCommand)), (
    f"Command '{command_name}' is not a GoalTrackingCommand or KeyboardGoalTrackingCommand."
  )

  # KeyboardGoalTrackingCommand uses delta_yaw for both (no next goal concept)
  if isinstance(command_term, KeyboardGoalTrackingCommand):
    return torch.stack([command_term.delta_yaw, command_term.delta_yaw], dim=-1)

  return torch.stack([command_term.delta_yaw, command_term.delta_next_yaw], dim=-1)


def goal_reached(env: ManagerBasedRlEnv, command_name: str = "goal") -> torch.Tensor:
  """Get whether the current goal is reached.

  获取当前航路点是否到达的二值指示张量 [num_envs, 1] (到达为 1.0，否则为 0.0)。
  """
  from .goal_command import GoalTrackingCommand
  from .keyboard_command import KeyboardGoalTrackingCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, (GoalTrackingCommand, KeyboardGoalTrackingCommand)), (
    f"Command '{command_name}' is not a GoalTrackingCommand or KeyboardGoalTrackingCommand."
  )

  # KeyboardGoalTrackingCommand doesn't have reached_goal concept
  if isinstance(command_term, KeyboardGoalTrackingCommand):
    return torch.zeros(env.num_envs, 1, device=env.device)

  return command_term.reached_goal.float().unsqueeze(-1)


# ============================================================================
# Circular Goal Tracking Observations
# ============================================================================


def circular_goal_command(
  env: ManagerBasedRlEnv, command_name: str = "goal"
) -> torch.Tensor:
  """Get the circular goal tracking command [delta_yaw, target_velocity].

  获取圆周目标追踪主指令观测 [num_envs, 2]: (偏航角误差, 期望前向线速度)。
  """
  from .circular_goal_command import CircularGoalTrackingCommand
  from .keyboard_command import KeyboardCircularGoalTrackingCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(
    command_term, (CircularGoalTrackingCommand, KeyboardCircularGoalTrackingCommand)
  ), (
    f"Command '{command_name}' is not a CircularGoalTrackingCommand "
    f"or KeyboardCircularGoalTrackingCommand."
  )
  return command_term.command


# ============================================================================
# Reachable Goal Tracking Observations
# ============================================================================


def reachable_goal_command(
  env: ManagerBasedRlEnv, command_name: str = "goal"
) -> torch.Tensor:
  """Get the reachable goal tracking command [delta_yaw, target_velocity].

  获取固定绝对可达目标追踪主指令观测 [num_envs, 2]: (偏航角误差, 期望前向线速度)。
  """
  from .reachable_goal_command import ReachableGoalCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, ReachableGoalCommand), (
    f"Command '{command_name}' is not a ReachableGoalCommand."
  )
  return command_term.command


def fixed_sequential_goal_command(
  env: ManagerBasedRlEnv, command_name: str = "goal"
) -> torch.Tensor:
  """Get the fixed sequential goal tracking command [delta_yaw, target_velocity].

  获取固定序列路标目标追踪主指令观测 [num_envs, 2]: (偏航角误差, 期望前向线速度)。
  """
  from .reachable_goal_command import FixedSequentialGoalCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, FixedSequentialGoalCommand), (
    f"Command '{command_name}' is not a FixedSequentialGoalCommand."
  )
  return command_term.command


def reachable_goal_distance(
  env: ManagerBasedRlEnv, command_name: str = "goal"
) -> torch.Tensor:
  """Get the distance to the reachable goal.

  获取机器人至可达目标点的欧氏距离标量 [num_envs, 1]。
  """
  from .reachable_goal_command import ReachableGoalCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, ReachableGoalCommand), (
    f"Command '{command_name}' is not a ReachableGoalCommand."
  )
  return command_term.distance_to_goal.unsqueeze(-1)


def reachable_goal_reached(
  env: ManagerBasedRlEnv, command_name: str = "goal"
) -> torch.Tensor:
  """Check if the reachable goal has been reached.

  判定可达目标是否已成功达成 [num_envs, 1]。
  """
  from .reachable_goal_command import ReachableGoalCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, ReachableGoalCommand), (
    f"Command '{command_name}' is not a ReachableGoalCommand."
  )
  return command_term.goal_reached.float().unsqueeze(-1)


# ============================================================================
# Deployment observation layout
# ============================================================================


def ball_observation_placeholder(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Reserve a zero-filled observation slot in the deployed actor layout.

  在部署 Actor 网络观测布局中保留 7 维全零占位特征:
  LP-NavOA Actor 观测向量采用固定的拼接次序，此全零占位符保证网络输入维度与实机 C++ / ONNX 部署端接口严格对齐。
  """
  return torch.zeros(env.num_envs, 7, device=env.device, dtype=torch.float32)


# ============================================================================
# Velocity Tracking Metrics (WandB Logging)
# ============================================================================


def circular_goal_velocity_tracking_metrics(
  env: ManagerBasedRlEnv,
  command_name: str = "goal",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Compute and log velocity tracking metrics for circular goal tasks.

  计算圆周目标追踪任务的速度跟踪性能指标并记录至 WandB 日志:
  - 机器人在目标方向上的实际投影前向速度:
    $$v_{\text{actual}} = v_x^b \cos(\Delta \psi) + v_y^b \sin(\Delta \psi)$$
  - 跟踪绝对误差与带符号误差: $|v_{\text{actual}} - v_{\text{target}}|$, $(v_{\text{actual}} - v_{\text{target}})$
  - 偏航对齐误差: $|\Delta \psi|$
  - 返回全零占位张量 (仅执行指标记录，不参与策略计算)
  """
  from .circular_goal_command import CircularGoalTrackingCommand
  from .keyboard_command import KeyboardCircularGoalTrackingCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(
    command_term, (CircularGoalTrackingCommand, KeyboardCircularGoalTrackingCommand)
  ), (
    f"Command '{command_name}' is not a CircularGoalTrackingCommand "
    f"or KeyboardCircularGoalTrackingCommand."
  )

  # Get robot entity
  asset: Entity = env.scene[asset_cfg.name]

  # Get robot's linear velocity in body frame
  lin_vel_b = asset.data.root_link_lin_vel_b[:, :2]  # [num_envs, 2]

  # Get heading error (delta_yaw)
  delta_yaw = command_term.delta_yaw  # [num_envs]

  # Compute velocity towards goal direction (projected onto goal direction)
  # Goal direction in robot frame is delta_yaw
  # Forward velocity component in goal direction
  actual_velocity = lin_vel_b[:, 0] * torch.cos(delta_yaw) + lin_vel_b[
    :, 1
  ] * torch.sin(delta_yaw)

  # Get target velocity
  target_velocity = command_term.target_velocity  # [num_envs]

  # Compute velocity errors
  velocity_error = torch.abs(actual_velocity - target_velocity)
  velocity_error_signed = actual_velocity - target_velocity

  # Log metrics to WandB via env.extras["log"]
  # Only log if the "log" dict exists (it's created during reset, not at init)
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

  # Return dummy tensor (this observation is just for logging, not for policy)
  return torch.zeros(env.num_envs, 1, device=env.device, dtype=torch.float32)
