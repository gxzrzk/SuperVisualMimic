"""Unitree G1 velocity environment configurations.

Unitree G1 双足机器人速度控制与障碍物规避环境配置集合。
本模块汇集了 LP-NavOA 项目核心的强化学习环境全景定义，涵盖：
1. 传感器仿真模型：高拟真 VL53L8CX 8x8 ToF 激光多路测距点阵（包括视场角投射、距离噪波、掠射角失效、近场遮挡 DR）。
2. 地形生成算法：递归回溯真迷宫 (TrueMaze)、随机离散立柱群 (UniformPillarField)、独立障碍物阵列 (ObstacleField)、
   单墙避障 (SingleWall)、开阔平地 (OpenField) 及带室内房间与走廊家具布局 (IndoorRoom)。
3. 课程训练体系：运动底座课程（圆形航向追踪 -> A* 引导平地避障 -> 复合地形粗糙避障）与端到端导航任务（直墙趋近与室内巡航）。
4. 部署域随机化 (Domain Randomization) 与指令级制动安全包络 (Safety Velocity Envelope)。
"""

import math
import os
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from mjlab.asset_zoo.robots import (
  get_active_g1_action_scale,
  get_active_g1_n3_robot_cfg,
)
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  PinholeCameraPatternCfg,
  RayCastSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains.heightfield_terrains import (
  HfPyramidSlopedTerrainCfg,
  HfRandomUniformTerrainCfg,
  HfWaveTerrainCfg,
)
from mjlab.terrains.primitive_terrains import (
  BoxFlatTerrainCfg,
  BoxInvertedPyramidStairsTerrainCfg,
  BoxPyramidStairsTerrainCfg,
)
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)

# Robot standing height offset / 机器人基座到头部的站立高度偏移量 [m]
_ROBOT_HEIGHT_OFFSET = 0.35

# VL53L8CX Sensor specification parameters / VL53L8CX 8x8 ToF 传感器物理仿真参数
_VL53L8CX_SENSOR_WIDTH = 8              # 8x8 栅格水平测距点数
_VL53L8CX_SENSOR_HEIGHT = 8             # 8x8 栅格垂直测距点数
_VL53L8CX_MAX_DISTANCE_M = 4.0          # 最大有效测距量程 4.0 米
_VL53L8CX_DIAGONAL_FOV_DEG = 65.0       # 对角线视场角 65.0 度
_VL53L8CX_UPDATE_PERIOD_S = 1.0 / 12.0  # 测距刷新频率 12 Hz (周期约 83.3 ms)
_VL53L8CX_NOISE_STD_MIN_M = 0.01        # 测距基础高斯白噪声标准差 1 cm
_VL53L8CX_NOISE_REL_STD = 0.05          # 相对距离高斯噪声比例 5%
_VL53L8CX_CORNER_REL_STD_EXTRA = 0.04   # 镜头边缘光晕带来的额外相对噪声 4%
_VL53L8CX_INVALID_DISTANCE_START_M = 2.0# 远距离丢包起算阈值 2.0 米
_VL53L8CX_INVALID_PROB_AT_MAX = 0.10    # 极限距离处失效丢包概率 10%
_VL53L8CX_CORNER_INVALID_PROB_EXTRA = 0.05 # 边缘像素额外丢包率 5%
_VL53L8CX_CORNER_WIDTH = 2              # 边缘区域宽度定义为 2 个像素单元
_VL53L8CX_SHALLOW_INCIDENCE_INVALID_PROB = 0.75 # 掠射角入射时极限丢包率 75%
_VL53L8CX_SHALLOW_INCIDENCE_COS_START = 0.35    # 掠射角余弦起始阈值 (\cos\theta \le 0.35)
_VL53L8CX_SHALLOW_INCIDENCE_COS_FULL = 0.08     # 掠射角完全丢包余弦阈值 (\cos\theta \le 0.08)
_VL53L8CX_SQUARE_FOVY_ENV = "MJLAB_VL53L8CX_SQUARE_FOVY_DEG"
_RAYCAST_CAMERA_ORIENT_RANGE_RAD = (-0.262, 0.262) # 相机外参随机扰动范围 (\pm 15^\circ)
_RAYCAST_FORWARD_UPWARD_PITCH_RANGE_RAD = (-0.157, -0.035) # 前向相机轻微上扬仰角范围
_RAYCAST_LEFT_UPWARD_ROLL_RANGE_RAD = (0.035, 0.157)      # 左侧相机横滚角偏移
_RAYCAST_RIGHT_UPWARD_ROLL_RANGE_RAD = (-0.157, -0.035)   # 右侧相机横滚角偏移

# Stage 1/2/3 training-only near-field occlusion DR for tiny range sensors.
# 训练期近场偶发遮挡域随机化参数（模拟传感器镜头沾污或手指/线缆遮挡）
_NEAR_OCCLUSION_PROB = 0.05             # 发生近场遮挡的概率 5%
_NEAR_OCCLUSION_DISTANCE_RANGE_M = (0.02, 0.08) # 遮挡物距离范围 2~8 cm
_NEAR_OCCLUSION_RAY_PROB = 0.9          # 发生遮挡时各射线受损概率 90%
_NEAR_OCCLUSION_FULL_FRAME_PROB = 0.35  # 全画幅完全遮挡概率 35%

# Spike DR: random pixels jump to 1.0 (max distance / no-obstacle).
# Bottom 2 rows have higher probability due to ground-proximity false-max readings.
# 假极大值测距毛刺 DR：模拟传感器在低反射率地面测距丢失直接返回最大量程的虚假无障碍读数
_SPIKE_MAX_PROB = 0.01                  # 随机像素点虚假最大值概率 1%
_SPIKE_BOTTOM_ROWS_PROB = 0.05          # 靠近地面的底部两行具有更高的虚警率 5%
_SPIKE_SENSOR_WIDTH = 8

# Safety Braking Envelope Parameters / 指令安全速度包络物理刹车参数
_SAFETY_MARGIN_M = 0.25                 # 紧凑安全停滞距离 d_{margin} = 0.25 m
_REACTION_TIME_S = 0.15                 # 控制系统反应延迟 t_{react} = 0.15 s
_BRAKING_TIME_S = 0.8                   # 双足平稳减速刹停时间 t_{brake} = 0.8 s
_STOP_EPSILON = 0.15                    # 接近静止判定阈值 0.15 m/s
_SIDE_OFFSET_M = 0.35                   # 侧向障碍物检测前探距离 0.35 m
_HARD_STOP_M = 0.40                     # 绝对硬刹停距离阈值 0.40 m
_BLOCKED_TURN_SCALE = 0.0               # 发生完全死锁时的角速度衰减比例
_MIN_TURN_VELOCITY = 0.20               # 避障脱困最小转向线速度 0.20 m/s
_TURN_THRESHOLD_RAD = 0.35              # 触发转向调优的最小航向偏差角阈值 0.35 rad (~20°)
_CURRICULUM_V6_PLAY_MAX_SPEED_MPS = 1.5 # 评估演示模式下的最高安全线速度 1.5 m/s

_MANUAL_PLAY_OBSTACLE_ENTITY_PREFIX = "manual_obstacle"
_MANUAL_PLAY_OBSTACLE_ENTITY_NAMES = (
  f"{_MANUAL_PLAY_OBSTACLE_ENTITY_PREFIX}_a",
  f"{_MANUAL_PLAY_OBSTACLE_ENTITY_PREFIX}_b",
)


def _square_pinhole_fovy_from_diagonal(diagonal_fov_deg: float) -> float:
  """Convert square diagonal FoV to pinhole horizontal/vertical FoV.

  将方形传感器的对角线视场角（Diagonal FoV）精确转换为针孔相机模型的水平/垂直视场角。
  数学关系：\tan(\theta_{diag} / 2) = \sqrt{2} \cdot \tan(\theta_{vert} / 2)
  故 \theta_{vert} = 2 \cdot \arctan\left(\frac{\tan(\theta_{diag} / 2)}{\sqrt{2}}\right)。

  Args:
    diagonal_fov_deg: 对角线视场角（角度制）。

  Returns:
    float: 对应的垂直/水平视场角（角度制）。
  """
  diagonal_rad = math.radians(diagonal_fov_deg)
  return math.degrees(2.0 * math.atan(math.tan(diagonal_rad / 2.0) / math.sqrt(2.0)))


_VL53L8CX_PINHOLE_SQUARE_FOVY_DEG = _square_pinhole_fovy_from_diagonal(
  _VL53L8CX_DIAGONAL_FOV_DEG
)


def _vl53l8cx_square_fovy_deg() -> float:
  """Return the VL53L8CX pinhole FoV, optionally overridden by env var.

  获取 VL53L8CX 针孔相机的等效视场角，支持从环境变量覆盖配置。
  """
  override = os.getenv(_VL53L8CX_SQUARE_FOVY_ENV)
  if override is None or override.strip() == "":
    return _VL53L8CX_PINHOLE_SQUARE_FOVY_DEG

  try:
    fovy_deg = float(override)
  except ValueError as exc:
    raise ValueError(
      f"{_VL53L8CX_SQUARE_FOVY_ENV} must be a numeric degree value, got {override!r}."
    ) from exc

  if not 0.0 < fovy_deg < 180.0:
    raise ValueError(
      f"{_VL53L8CX_SQUARE_FOVY_ENV} must be in (0, 180) degrees, got {fovy_deg}."
    )
  return fovy_deg


def _vl53l8cx_raycast_observation_params(sensor_name: str) -> dict[str, object]:
  """Observation params for a VL53L8CX-like 8x8 normalized range grid.

  构建 8x8 归一化测距点阵观测项的标准超参数字典。

  Args:
    sensor_name: 挂载的光线投射传感器名称。

  Returns:
    dict: 注入传感器噪声、量程衰减与掠射失效参数的观测配置。
  """
  return {
    "sensor_name": sensor_name,
    "sensor_width": _VL53L8CX_SENSOR_WIDTH,
    "vl53l8cx_noise_std_min_m": _VL53L8CX_NOISE_STD_MIN_M,
    "vl53l8cx_noise_rel_std": _VL53L8CX_NOISE_REL_STD,
    "vl53l8cx_corner_rel_std_extra": _VL53L8CX_CORNER_REL_STD_EXTRA,
    "vl53l8cx_invalid_distance_start_m": _VL53L8CX_INVALID_DISTANCE_START_M,
    "vl53l8cx_invalid_prob_at_max": _VL53L8CX_INVALID_PROB_AT_MAX,
    "vl53l8cx_corner_invalid_prob_extra": _VL53L8CX_CORNER_INVALID_PROB_EXTRA,
    "vl53l8cx_corner_width": _VL53L8CX_CORNER_WIDTH,
    "vl53l8cx_shallow_incidence_invalid_prob": (
      _VL53L8CX_SHALLOW_INCIDENCE_INVALID_PROB
    ),
    "vl53l8cx_shallow_incidence_cos_start": _VL53L8CX_SHALLOW_INCIDENCE_COS_START,
    "vl53l8cx_shallow_incidence_cos_full": _VL53L8CX_SHALLOW_INCIDENCE_COS_FULL,
  }


def _estimate_g1_height() -> float:
  """Approximate robot standing height from the base pose.

  基于机器人初始位姿估计站立时的头部绝对离地高度。
  """
  cfg = get_active_g1_n3_robot_cfg()
  try:
    base_height = float(cfg.init_state.pos[2])
  except Exception:
    base_height = 0.9
  return base_height + _ROBOT_HEIGHT_OFFSET


def _enable_near_occlusion_dr(cfg: ManagerBasedRlEnvCfg) -> None:
  """Inject close-range random occlusions into raycast observations.

  在三路光线投射观测中注入近距离随机遮挡域随机化。
  """
  for raycast_group_name in ("raycast", "raycast_left", "raycast_right"):
    rc_term = cfg.observations[raycast_group_name].terms[raycast_group_name]
    rc_params = dict(rc_term.params or {})
    rc_params.update(
      {
        "near_occlusion_prob": _NEAR_OCCLUSION_PROB,
        "near_occlusion_distance_range": _NEAR_OCCLUSION_DISTANCE_RANGE_M,
        "near_occlusion_ray_prob": _NEAR_OCCLUSION_RAY_PROB,
        "near_occlusion_full_frame_prob": _NEAR_OCCLUSION_FULL_FRAME_PROB,
      }
    )
    rc_term.params = rc_params


def _enable_spike_dr(cfg: ManagerBasedRlEnvCfg) -> None:
  """Inject random max-distance spikes into raycast observations.

  向光线测距观测中注入随机最大量程跳变毛刺（Spike DR）。

  Simulates real sensor false-max readings where a pixel randomly reports
  maximum distance (no obstacle). Bottom 2 rows have a higher spike
  probability due to ground-proximity effects observed on hardware.
  模拟硬件实测中 ToF 像素随机返回最大距离（判定无障碍）的异常跳变读数。
  下部两行由于接近反射率较低的地表，具有更高的毛刺发生几率。
  """
  for raycast_group_name in ("raycast", "raycast_left", "raycast_right"):
    rc_term = cfg.observations[raycast_group_name].terms[raycast_group_name]
    rc_params = dict(rc_term.params or {})
    rc_params.update(
      {
        "spike_max_prob": _SPIKE_MAX_PROB,
        "spike_bottom_rows_prob": _SPIKE_BOTTOM_ROWS_PROB,
        "sensor_width": _SPIKE_SENSOR_WIDTH,
      }
    )
    rc_term.params = rc_params


def _enable_command_safety_envelope(cfg: ManagerBasedRlEnvCfg) -> None:
  """Enable Stage-4-style command-side braking on the active goal command.

  在当前环境激活的目标指令管理器上启用 Stage-4 风格的指令端主动安全制动包络。
  利用三向测距传感器计算前方可用空旷距离 d_{avail}，并限制下发的线速度指令：
  v_{safe} = \frac{d_{avail} - d_{margin}}{t_{react} + t_{brake}}。
  """
  from mjlab.tasks.velocity.mdp.circular_goal_command import (
    CircularGoalTrackingCommandCfg,
  )
  from mjlab.tasks.velocity.mdp.keyboard_command import (
    KeyboardCircularGoalTrackingCommandCfg,
  )
  from mjlab.tasks.velocity.mdp.reachable_goal_command import (
    FixedSequentialGoalCommandCfg,
    ReachableGoalCommandCfg,
  )

  assert cfg.commands is not None
  goal_cmd = cfg.commands["goal"]

  if isinstance(goal_cmd, ReachableGoalCommandCfg):
    goal_cmd.safety_velocity_envelope = (
      ReachableGoalCommandCfg.SafetyVelocityEnvelopeCfg(
        enabled=True,
        forward_sensor_name="raycast",
        left_sensor_name="raycast_left",
        right_sensor_name="raycast_right",
        skip_ground_cols=3,
        safety_margin_m=_SAFETY_MARGIN_M,
        reaction_time_s=_REACTION_TIME_S,
        braking_time_s=_BRAKING_TIME_S,
        stop_velocity_epsilon=_STOP_EPSILON,
        side_point_forward_offset_m=_SIDE_OFFSET_M,
        hard_stop_distance_m=_HARD_STOP_M,
        blocked_turn_scale=_BLOCKED_TURN_SCALE,
        min_turn_velocity=_MIN_TURN_VELOCITY,
        turn_threshold_rad=_TURN_THRESHOLD_RAD,
      )
    )
  elif isinstance(goal_cmd, FixedSequentialGoalCommandCfg):
    goal_cmd.safety_velocity_envelope = (
      ReachableGoalCommandCfg.SafetyVelocityEnvelopeCfg(
        enabled=True,
        forward_sensor_name="raycast",
        left_sensor_name="raycast_left",
        right_sensor_name="raycast_right",
        skip_ground_cols=3,
        safety_margin_m=_SAFETY_MARGIN_M,
        reaction_time_s=_REACTION_TIME_S,
        braking_time_s=_BRAKING_TIME_S,
        stop_velocity_epsilon=_STOP_EPSILON,
        side_point_forward_offset_m=_SIDE_OFFSET_M,
        hard_stop_distance_m=_HARD_STOP_M,
        blocked_turn_scale=_BLOCKED_TURN_SCALE,
        min_turn_velocity=_MIN_TURN_VELOCITY,
        turn_threshold_rad=_TURN_THRESHOLD_RAD,
      )
    )
  elif isinstance(goal_cmd, CircularGoalTrackingCommandCfg):
    goal_cmd.safety_velocity_envelope = (
      CircularGoalTrackingCommandCfg.SafetyVelocityEnvelopeCfg(
        enabled=True,
        forward_sensor_name="raycast",
        left_sensor_name="raycast_left",
        right_sensor_name="raycast_right",
        skip_ground_cols=3,
        safety_margin_m=_SAFETY_MARGIN_M,
        reaction_time_s=_REACTION_TIME_S,
        braking_time_s=_BRAKING_TIME_S,
        stop_velocity_epsilon=_STOP_EPSILON,
        side_point_forward_offset_m=_SIDE_OFFSET_M,
        hard_stop_distance_m=_HARD_STOP_M,
        blocked_turn_scale=_BLOCKED_TURN_SCALE,
        min_turn_velocity=_MIN_TURN_VELOCITY,
        turn_threshold_rad=_TURN_THRESHOLD_RAD,
      )
    )
  elif isinstance(goal_cmd, KeyboardCircularGoalTrackingCommandCfg):
    goal_cmd.safety_enabled = True
    goal_cmd.safety_forward_sensor = "raycast"
    goal_cmd.safety_left_sensor = "raycast_left"
    goal_cmd.safety_right_sensor = "raycast_right"
    goal_cmd.safety_skip_ground_cols = 3
    goal_cmd.safety_margin_m = _SAFETY_MARGIN_M
    goal_cmd.safety_reaction_time_s = _REACTION_TIME_S
    goal_cmd.safety_braking_time_s = _BRAKING_TIME_S
    goal_cmd.safety_stop_epsilon = _STOP_EPSILON
    goal_cmd.safety_side_offset_m = _SIDE_OFFSET_M
    goal_cmd.safety_hard_stop_m = _HARD_STOP_M
    goal_cmd.safety_blocked_turn_scale = _BLOCKED_TURN_SCALE
    goal_cmd.safety_min_turn_velocity = _MIN_TURN_VELOCITY
    goal_cmd.safety_turn_threshold_rad = _TURN_THRESHOLD_RAD


def _apply_g1_reward_body(cfg: ManagerBasedRlEnvCfg) -> None:
  """Replace non-tracking rewards with the g1 deployed reward body.

  将除追踪奖励之外的所有非追踪项替换为 Unitree G1 实机部署的标准奖励函数结构。

  Keeps the 4 goal-tracking rewards (``track_ang_vel_cmd``,
  ``track_goal_velocity``, ``track_linear_velocity_z``,
  ``track_ang_vel_xy``) intact and replaces everything else with the
  reward body from ``src/mjlab/tasks/velocity/config/g1``.
  保留核心的目标追踪项（航向角速度指令追踪、目标线速度追踪），并无缝对齐实机部署的标准正则项。

  Does **not** modify terminations — callers manage those independently.
  注意：本函数不修改终止判断条件（由调用者根据任务独立管理）。
  """
  assert cfg.rewards is not None

  # ---- Remove v2/v3-only rewards not part of g1 reward body ----
  # 移除旧版/非标准项，避免奖励函数冲突与过度约束
  for key in (
    "velocity_tracking_log",
    "air_time",
    "foot_swing_height",
    "body_collision",
    "feet_collision",
    "directional_safety_speed",
    "dof_pos_limits",
  ):
    cfg.rewards.pop(key, None)

  # ---- Replace upright (exp-gaussian) with flat_orientation_l2 (g1 style) ----
  # 将指数高斯躯干姿态惩罚替换为实机验证的 L2 扁平姿态惩罚 (weight = -5.0)
  cfg.rewards.pop("upright", None)
  cfg.rewards["flat_orientation_l2"] = RewardTermCfg(
    func=envs_mdp.flat_orientation_l2,
    weight=-5.0,
  )

  # ---- Add g1-specific constraint rewards ----
  # 添加 G1 特化的物理硬约束奖励项（跌倒终止惩罚、关节加速度与限位超限惩罚）
  cfg.rewards["is_terminated"] = RewardTermCfg(
    func=envs_mdp.is_terminated,
    weight=-200.0,
  )
  cfg.rewards["joint_acc_l2"] = RewardTermCfg(
    func=envs_mdp.joint_acc_l2,
    weight=-2.5e-7,
  )
  cfg.rewards["joint_pos_limits"] = RewardTermCfg(
    func=envs_mdp.joint_pos_limits,
    weight=-10.0,
  )

  # ---- Adjust shared reward weights to g1 values ----
  # 对齐基础运动学与动力学平衡正则权重
  cfg.rewards["angular_momentum"].weight = -0.025
  cfg.rewards["action_rate_l2"].weight = -0.05
  cfg.rewards["foot_clearance"].weight = -1.0
  cfg.rewards["foot_slip"].weight = -0.25
  cfg.rewards["soft_landing"].weight = -1e-3

  # ---- In-place turn bonus ----
  # 原地转向辅助奖励：当航向误差过大 (\Delta\psi \ge 0.8 rad) 时激励机器人原地踏步回正
  cfg.rewards["in_place_turn_bonus"] = RewardTermCfg(
    func=mdp.in_place_turn_bonus,
    weight=1.0,
    params={
      "command_name": "goal",
      "heading_threshold": 0.8,
      "max_ang_vel": 1.0,
    },
  )

  # ---- Update pose std values to g1 deployed values ----
  # 将关节名正则匹配的标准差分布更新为实机已验证的行走与奔跑高斯先验
  cfg.rewards["pose"].params["std_walking"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.15,
    r".*hip_yaw.*": 0.15,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.15,
    r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.15,
    r".*waist_roll.*": 0.1,
    r".*waist_pitch.*": 0.1,
    r".*shoulder_pitch.*": 0.15,
    r".*shoulder_roll.*": 0.1,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.1,
    r".*wrist.*": 0.1,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.25,
    r".*hip_yaw.*": 0.25,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.25,
    r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.25,
    r".*waist_roll.*": 0.1,
    r".*waist_pitch.*": 0.1,
    r".*shoulder_pitch.*": 0.25,
    r".*shoulder_roll.*": 0.1,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.1,
    r".*wrist.*": 0.1,
  }


def _apply_g1rw_pure_reward_adjustments(cfg: ManagerBasedRlEnvCfg) -> None:
  """Align tracking reward weights to Unitree-G1-Flat (Pure) convention.

  将追踪奖励权重完全对齐至 Unitree-G1-Flat (Pure) 官方基线规范。

  Assumes ``_apply_g1_reward_body`` has already been applied. Adjusts
  tracking weights and removes stability terms already covered by the g1
  reward body, matching ``unitree_g1_circular_goal_flat_g1rw_pure_h1_env_cfg``.
  前置条件：已应用 `_apply_g1_reward_body`。
  将线速度与角速度追踪权重统一置为 1.0，并移除已被躯干姿态惩罚覆盖的冗余稳定性约束。
  """
  assert cfg.rewards is not None

  # Align tracking weights to Unitree-G1-Flat (1.0 / 1.0)
  # 统一线速度与角速度追踪权重为 1.0
  cfg.rewards["track_goal_velocity"].weight = 1.0
  cfg.rewards["track_ang_vel_cmd"].weight = 1.0

  # Remove stability terms already covered by G1 reward body
  # 移除冗余项（已由 flat_orientation_l2 和 body_ang_vel 覆盖）
  cfg.rewards.pop("track_linear_velocity_z", None)
  cfg.rewards.pop("track_ang_vel_xy", None)
  cfg.rewards.pop("velocity_tracking_log", None)

  # Remove ang_vel_cmd_weight curriculum (G1-Flat has no reward curriculum)
  # 移除角速度课程调度（基线不使用权重课程）
  assert cfg.curriculum is not None
  cfg.curriculum.pop("ang_vel_cmd_weight", None)

  # Align command_threshold / walking_threshold to Unitree-G1-Flat
  # 设定标准动作阈值
  cfg.rewards["pose"].params["walking_threshold"] = 0.1
  cfg.rewards["foot_clearance"].params["command_threshold"] = 0.1
  cfg.rewards["foot_slip"].params["command_threshold"] = 0.1
  cfg.rewards["soft_landing"].params["command_threshold"] = 0.1


def _enable_keyboard_circular_goal_play(cfg: ManagerBasedRlEnvCfg) -> None:
  """Replace goal tracking play commands with keyboard circular goal control.

  在 Play 交互可视化模式下，将自动目标采样替换为键盘交互式圆形目标控制器。
  允许用户使用键盘动态操纵机器人的目标线速度与航向角。
  """
  from mjlab.tasks.velocity.mdp.keyboard_command import (
    KeyboardCircularGoalTrackingCommandCfg,
  )

  assert cfg.commands is not None
  goal_cfg = cfg.commands["goal"]

  default_velocity = float(getattr(goal_cfg, "target_velocity", 0.5))
  velocity_range = getattr(goal_cfg, "target_velocity_range", None)
  max_velocity = (
    float(velocity_range[1])
    if velocity_range is not None and len(velocity_range) >= 2
    else 2.0
  )

  cfg.commands["goal"] = KeyboardCircularGoalTrackingCommandCfg(
    entity_name="robot",
    resampling_time_range=(1e9, 1e9), # 交互模式下永不自动重采样
    goal_radius=3.0,
    max_velocity=max_velocity,
    default_velocity=default_velocity,
    angle_step_deg=15.0,
    smoothing_alpha=0.15,
    debug_vis=True,
  )
  cfg.commands["goal"].viz.z_offset = 0.3

  for obs_group_name in ("actor", "critic"):
    obs_terms = cfg.observations[obs_group_name].terms
    if "goal_command" in obs_terms:
      obs_terms["goal_command"] = ObservationTermCfg(
        func=mdp.circular_goal_command,
        params={"command_name": "goal"},
      )

  if cfg.curriculum is not None and "goal_velocity" in cfg.curriculum:
    del cfg.curriculum["goal_velocity"]


def _cap_play_goal_max_speed(cfg: ManagerBasedRlEnvCfg, max_speed: float) -> None:
  """Set play-mode goal command maximum speed without affecting training.

  限制评估/演示模式下的最高下发航向线速度，保障在未收敛或高难度场景下的观察安全性。
  """
  from mjlab.tasks.velocity.mdp.circular_goal_command import (
    CircularGoalTrackingCommandCfg,
  )
  from mjlab.tasks.velocity.mdp.keyboard_command import (
    KeyboardCircularGoalTrackingCommandCfg,
  )
  from mjlab.tasks.velocity.mdp.reachable_goal_command import (
    FixedSequentialGoalCommandCfg,
    ReachableGoalCommandCfg,
  )

  assert cfg.commands is not None
  goal_cmd = cfg.commands["goal"]

  if isinstance(goal_cmd, KeyboardCircularGoalTrackingCommandCfg):
    goal_cmd.max_velocity = max_speed
    goal_cmd.default_velocity = min(float(goal_cmd.default_velocity), max_speed)
    return

  if isinstance(
    goal_cmd,
    (
      CircularGoalTrackingCommandCfg,
      ReachableGoalCommandCfg,
      FixedSequentialGoalCommandCfg,
    ),
  ):
    velocity_range = goal_cmd.target_velocity_range
    if velocity_range is None:
      return
    min_velocity, _ = velocity_range
    capped_min_velocity = min(float(min_velocity), max_speed)
    goal_cmd.target_velocity_range = (capped_min_velocity, max_speed)
    goal_cmd.target_velocity = min(float(goal_cmd.target_velocity), max_speed)


def _get_manual_play_obstacle_entity_cfg(
  *,
  geom_type: str,
  size: str,
  height_center: float,
  main_rgba: tuple[float, float, float, float],
  marker_rgba: tuple[float, float, float, float],
  marker_pos: str,
  marker_size: str,
) -> EntityCfg:
  """Create a play-only obstacle that can be dragged in the native viewer.

  构建专用于可视化回放模式下可在 MuJoCo 原生视窗中用鼠标交互拖拽的障碍物实体。

  The main geom stays in group 0 so the existing raycast sensors detect it.
  A second visual-only marker geom makes the draggable obstacle easy to spot.
  Collisions are disabled so the obstacle acts as a pure sensing target.
  Gravity compensation keeps it suspended without ground contact.
  设计特性：
  - 主几何体置于 group 0，使机器人的激光/光线投射传感器能够实时扫描检测到其实体；
  - 辅助标记球置于 group 3，显眼提示拖拽抓手；
  - 禁用物理碰撞（contype=0, conaffinity=0），作为纯粹的感知测试靶标，防止卡住机器人；
  - 开启完全重力补偿（gravcomp=1），悬浮于设定高度无需地面支撑。
  """
  xml = f"""
    <mujoco>
      <default>
        <joint damping="6.0"/>
      </default>
      <worldbody>
        <body name="obstacle" gravcomp="1">
          <freejoint name="obstacle_joint"/>
          <geom
            name="obstacle_geom"
            type="{geom_type}"
            size="{size}"
            mass="8.0"
            rgba="{main_rgba[0]} {main_rgba[1]} {main_rgba[2]} {main_rgba[3]}"
            group="0"
            contype="0"
            conaffinity="0"
          />
          <geom
            name="marker_geom"
            type="sphere"
            pos="{marker_pos}"
            size="{marker_size}"
            rgba="{marker_rgba[0]} {marker_rgba[1]} {marker_rgba[2]} {marker_rgba[3]}"
            group="3"
            contype="0"
            conaffinity="0"
          />
        </body>
      </worldbody>
    </mujoco>
  """
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(pos=(6.0, 4.0, height_center)),
    spec_fn=lambda: mujoco.MjSpec.from_string(xml),
  )


def _reset_manual_play_obstacles(
  env,
  env_ids: torch.Tensor | None,
  robot_cfg: SceneEntityCfg | None = None,
) -> None:
  """Spawn draggable sensing obstacles near the robot on reset.

  环境重置时，将可交互拖拽的障碍物初始化放置在机器人行进前方两侧。
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  if robot_cfg is None:
    robot_cfg = SceneEntityCfg("robot")

  robot = env.scene[robot_cfg.name]
  robot_default_root_state = robot.data.default_root_state[env_ids]
  robot_spawn_pos = robot_default_root_state[:, 0:3] + env.scene.env_origins[env_ids]

  obstacle_layouts = {
    _MANUAL_PLAY_OBSTACLE_ENTITY_NAMES[0]: {
      "xy_offset": (1.6, 0.85),
      "height": 0.95,
    },
    _MANUAL_PLAY_OBSTACLE_ENTITY_NAMES[1]: {
      "xy_offset": (2.0, -0.95),
      "height": 0.75,
    },
  }

  for obstacle_name, layout in obstacle_layouts.items():
    obstacle = env.scene[obstacle_name]
    root_state = torch.zeros((len(env_ids), 13), device=env.device)
    planar_offset = torch.tensor(
      layout["xy_offset"], device=env.device, dtype=robot_spawn_pos.dtype
    )
    root_state[:, 0:2] = robot_spawn_pos[:, 0:2] + planar_offset
    root_state[:, 2] = layout["height"]
    root_state[:, 3] = 1.0
    obstacle.write_root_state_to_sim(root_state, env_ids=env_ids)


def _enable_manual_play_obstacle(cfg: ManagerBasedRlEnvCfg) -> None:
  """Inject draggable play-only obstacles for manual approach testing.

  在环境配置中注册两个可交互拖拽的障碍物实体（一个长方体障碍和一个圆柱体障碍）。
  """
  cfg.scene.entities[_MANUAL_PLAY_OBSTACLE_ENTITY_NAMES[0]] = (
    _get_manual_play_obstacle_entity_cfg(
      geom_type="box",
      size="0.25 0.75 0.9",
      height_center=0.95,
      main_rgba=(0.95, 0.45, 0.10, 0.78),
      marker_rgba=(1.0, 0.95, 0.15, 0.95),
      marker_pos="0 0 1.2",
      marker_size="0.12",
    )
  )
  cfg.scene.entities[_MANUAL_PLAY_OBSTACLE_ENTITY_NAMES[1]] = (
    _get_manual_play_obstacle_entity_cfg(
      geom_type="cylinder",
      size="0.30 0.75",
      height_center=0.75,
      main_rgba=(0.10, 0.80, 0.92, 0.78),
      marker_rgba=(0.95, 0.20, 0.85, 0.95),
      marker_pos="0 0 1.0",
      marker_size="0.11",
    )
  )
  cfg.events["reset_manual_obstacles"] = EventTermCfg(
    func=_reset_manual_play_obstacles,
    mode="reset",
    params={
      "robot_cfg": SceneEntityCfg("robot"),
    },
  )


@dataclass(kw_only=True)
class TrueMazeTerrainCfg(SubTerrainCfg):
  """True maze terrain using recursive backtracking algorithm.

  基于深度优先递归回溯（DFS Recursive Backtracking）算法生成的真迷宫地形。

  This creates a proper maze structure with connected corridors, unlike scattered
  random walls. The maze ensures:
  - All passages are connected (solvable maze)
  - Wide corridors for robot navigation (configurable width)
  - Multiple paths/loops via wall removal for more open exploration
  - Central spawn area with guaranteed open space
  该算法保证：
  1. 连通性定理：所有廊道严格连通，不存在孤立不可达死区；
  2. 宽阔通道：专为双足机器人通行定制的走廊宽度（默认 4.0 m），防止过窄碰撞；
  3. 环路与多路径生成：根据额外开槽比例（extra_openings_ratio）移除部分隔墙，形成网状环路；
  4. 出生点安全开阔区：在中心出生点周围强制移除 2 圈栅格的所有墙体。

  Layout / 空间几何布局:
    - Boundary walls: Surround the terrain on all four sides / 四周边沿围墙
    - Maze grid: N x M cells, each cell can have walls on its edges / N x M 迷宫栅格
    - Corridor width: Minimum passage width for robot movement / 最小通行净宽
    - Extra openings: Random walls removed to create loops and wider spaces / 随机破壁生成多环路
    - Asymmetric margins: Two sides have narrow margins, two sides have wide margins / 非对称边界留白

  Curriculum based on difficulty / 课程难度动态调整:
    - Lower difficulty: More walls removed (easier navigation) / 低难度：大量破壁，趋于开阔
    - Higher difficulty: Fewer walls removed (more maze-like) / 高难度：保留标准迷宫结构，考验局部脱困
  """

  robot_height: float
  """Estimated robot standing height / 机器人站立估计高度 [m]。"""

  wall_height: float = 2.0
  """Height of all walls (should be taller than robot) / 墙体统一高度（高于机器人，默认 2.0 m）。"""

  wall_thickness: float = 0.2
  """Thickness of walls / 墙体厚度 [m]。"""

  boundary_margin: float = 0.5
  """Margin from terrain edge to boundary wall center / 边沿围墙到地形边界的外缘留白 [m]。"""

  corridor_width: float = 4.0
  """Width of corridors between walls. Should be wide enough for robot / 走廊通道净宽 [m]。"""

  maze_cells_x: int = 6
  """Number of maze cells in X direction / X 轴方向迷宫网格单元数。"""

  maze_cells_y: int = 6
  """Number of maze cells in Y direction / Y 轴方向迷宫网格单元数。"""

  extra_openings_ratio: float = 0.3
  """Ratio of extra walls to remove for creating loops (0 to 1).
  Higher values create more open maze with multiple paths.
  额外破壁比例（0 ~ 1），比例越高连通环路越多。"""

  spawn_clear_cells: int = 2
  """Number of cells around spawn to keep clear (no walls) / 出生点周围强制清空的网格半径。"""

  curriculum_step_threshold: int = 2000
  """Training iteration threshold for full maze difficulty / 达到完全迷宫难度的训练迭代轮数阈值。"""

  friction: tuple[float, float, float] = (1.0, 0.1, 0.01)
  """Ground and wall friction coefficients / 地面与墙体摩擦力系数 (滑动, 扭转, 滚动)。"""

  # Asymmetric margin settings / 非对称外边距参数
  narrow_margin: float = 2.0
  """Narrow margin on two sides (left and bottom) / 左侧与底侧窄外边距 [m]。"""

  wide_margin: float = 8.0
  """Wide margin on two sides (right and top) / 右侧与顶侧宽外边距 [m]。"""

  def _generate_maze(
    self, cells_x: int, cells_y: int, rng: np.random.Generator
  ) -> tuple[set[tuple[int, int, str]], tuple[int, int]]:
    """Generate maze using recursive backtracking (DFS).

    利用深度优先搜索（DFS）生成基础完全迷宫拓扑。

    Returns:
      tuple: (保留的墙体集合 set[(cell_x, cell_y, 方向)], 出生中心网格坐标 tuple(x, y))。
    """
    # Each cell has potential walls on 'N' (north/top) and 'E' (east/right)
    # Bottom and left walls are represented by adjacent cells
    # Initialize all walls as present
    # 每个网格单元包含北墙 ('N') 与东墙 ('E')；初始化时默认所有隔墙均存在
    walls: set[tuple[int, int, str]] = set()
    for x in range(cells_x):
      for y in range(cells_y):
        if y < cells_y - 1:  # North wall (not for top row)
          walls.add((x, y, "N"))
        if x < cells_x - 1:  # East wall (not for rightmost column)
          walls.add((x, y, "E"))

    # Track visited cells / 访问状态二维位图
    visited = [[False] * cells_y for _ in range(cells_x)]

    # Start from center cell / 从迷宫中心单元作为根节点出发
    start_x, start_y = cells_x // 2, cells_y // 2
    spawn_cell = (start_x, start_y)

    # DFS stack / 显式 DFS 探索栈
    stack = [(start_x, start_y)]
    visited[start_x][start_y] = True

    # 4-way motion directions: (dx, dy, dir_label, wall_offset_x, wall_offset_y, wall_type)
    # 四向移动增量及对应打通的隔墙索引
    directions = [
      (0, 1, "N", 0, 0, "N"),   # North: 打通当前单元的北墙
      (0, -1, "S", 0, -1, "N"), # South: 打通南侧邻居的北墙
      (1, 0, "E", 0, 0, "E"),   # East: 打通当前单元的东墙
      (-1, 0, "W", -1, 0, "E"), # West: 打通西侧邻居的东墙
    ]

    while stack:
      cx, cy = stack[-1]

      # Find unvisited neighbors / 搜寻四周尚未探索的相邻单元
      unvisited = []
      for dx, dy, _, wall_cx_offset, wall_cy_offset, wall_dir in directions:
        nx, ny = cx + dx, cy + dy
        if 0 <= nx < cells_x and 0 <= ny < cells_y and not visited[nx][ny]:
          unvisited.append((nx, ny, cx + wall_cx_offset, cy + wall_cy_offset, wall_dir))

      if unvisited:
        # Choose random unvisited neighbor / 随机选取一个未访问邻居推进
        nx, ny, wall_x, wall_y, wall_dir = unvisited[rng.integers(len(unvisited))]

        # Remove wall between current and neighbor / 移除当前单元与邻居单元间的隔墙
        wall_key = (wall_x, wall_y, wall_dir)
        if wall_key in walls:
          walls.remove(wall_key)

        # Move to neighbor / 标记访问并压入栈顶
        visited[nx][ny] = True
        stack.append((nx, ny))
      else:
        # Backtrack / 无路可走时执行回溯
        stack.pop()

    return walls, spawn_cell

  def _remove_extra_walls(
    self,
    walls: set[tuple[int, int, str]],
    cells_x: int,
    cells_y: int,
    ratio: float,
    spawn_cell: tuple[int, int],
    rng: np.random.Generator,
  ) -> set[tuple[int, int, str]]:
    """Remove additional walls to create loops and more open space.

    随机移除额外隔墙以创造环路与开阔走廊，并强制清空出生点安全区内的全部墙体。

    Also FORCEFULLY clears walls within spawn_clear_cells radius of spawn point.
    """
    spawn_x, spawn_y = spawn_cell

    # First, FORCEFULLY remove ALL walls within spawn_clear_cells radius
    # 步骤 1：强制消除出生点周围 spawn_clear_cells 范围内的所有隔墙，保证初始无阻挡
    walls_to_remove = set()
    for wall in walls:
      x, y, direction = wall
      if direction == "N":
        # Wall is at north edge of cell (x, y)
        if (
          abs(x - spawn_x) <= self.spawn_clear_cells
          and abs(y - spawn_y) < self.spawn_clear_cells
          and abs(y + 1 - spawn_y) <= self.spawn_clear_cells
        ):
          walls_to_remove.add(wall)
      else:  # direction == "E"
        # Wall is at east edge of cell (x, y)
        if (
          abs(x - spawn_x) < self.spawn_clear_cells
          and abs(x + 1 - spawn_x) <= self.spawn_clear_cells
          and abs(y - spawn_y) <= self.spawn_clear_cells
        ):
          walls_to_remove.add(wall)

    for wall in walls_to_remove:
      walls.discard(wall)

    if ratio <= 0:
      return walls

    # 步骤 2：按比例随机打通剩余墙体，形成网状互通走廊
    walls_list = list(walls)
    rng.shuffle(walls_list)

    num_to_remove = int(len(walls_list) * ratio)
    removed = 0
    for wall in walls_list:
      if removed >= num_to_remove:
        break
      walls.discard(wall)
      removed += 1

    return walls

  def _cell_to_world(
    self,
    cell_x: int,
    cell_y: int,
    cells_x: int,
    cells_y: int,
    maze_origin_x: float,
    maze_origin_y: float,
    cell_size: float,
  ) -> tuple[float, float]:
    """Convert cell coordinates to world coordinates (cell center).

    将栅格整数坐标 (cell_x, cell_y) 转换为世界坐标系中心物理坐标 (world_x, world_y)。
    """
    world_x = maze_origin_x + (cell_x + 0.5) * cell_size
    world_y = maze_origin_y + (cell_y + 0.5) * cell_size
    return world_x, world_y

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Procedurally instantiate the MuJoCo geometries for the maze.

    在 MuJoCo MjSpec 中程序化构建迷宫底面、四周围界墙体以及内部 DFS 迷宫实体。
    """
    body = spec.body("terrain")

    # Calculate terrain center / 计算地形几何中心
    center_x = self.size[0] / 2.0
    center_y = self.size[1] / 2.0

    # Ground plane / 地面平整底板
    plane = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(self.size[0] / 2.0, self.size[1] / 2.0, 0.02),
      pos=(center_x, center_y, -0.02),
      rgba=(0.45, 0.45, 0.5, 1.0),
    )
    plane.friction = np.array(self.friction)
    geometries = [TerrainGeometry(geom=plane, color=(0.45, 0.45, 0.5, 1.0))]

    half_height = self.wall_height / 2.0
    wall_color = (0.6, 0.55, 0.5, 1.0)  # Stone gray / 外围围墙颜色
    internal_wall_color = (0.5, 0.45, 0.4, 1.0) # 内部迷宫隔墙颜色

    # === Boundary walls / 四周封闭边框墙 ===
    margin = self.boundary_margin

    # Bottom wall / 底侧围墙
    geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(self.size[0] / 2.0, self.wall_thickness / 2.0, half_height),
      pos=(center_x, margin, half_height),
      rgba=wall_color,
    )
    geom.contype = 1
    geom.conaffinity = 1
    geom.friction = np.array(self.friction)
    geometries.append(TerrainGeometry(geom=geom, color=wall_color))

    # Top wall / 顶侧围墙
    geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(self.size[0] / 2.0, self.wall_thickness / 2.0, half_height),
      pos=(center_x, self.size[1] - margin, half_height),
      rgba=wall_color,
    )
    geom.contype = 1
    geom.conaffinity = 1
    geom.friction = np.array(self.friction)
    geometries.append(TerrainGeometry(geom=geom, color=wall_color))

    # Left wall / 左侧围墙
    geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(self.wall_thickness / 2.0, self.size[1] / 2.0, half_height),
      pos=(margin, center_y, half_height),
      rgba=wall_color,
    )
    geom.contype = 1
    geom.conaffinity = 1
    geom.friction = np.array(self.friction)
    geometries.append(TerrainGeometry(geom=geom, color=wall_color))

    # Right wall / 右侧围墙
    geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(self.wall_thickness / 2.0, self.size[1] / 2.0, half_height),
      pos=(self.size[0] - margin, center_y, half_height),
      rgba=wall_color,
    )
    geom.contype = 1
    geom.conaffinity = 1
    geom.friction = np.array(self.friction)
    geometries.append(TerrainGeometry(geom=geom, color=wall_color))

    # === Generate maze / 动态生成内部迷宫拓扑 ===
    maze_margin_left = self.narrow_margin + self.wall_thickness
    maze_margin_right = self.wide_margin + self.wall_thickness
    maze_margin_bottom = self.narrow_margin + self.wall_thickness
    maze_margin_top = self.wide_margin + self.wall_thickness

    maze_width = self.size[0] - maze_margin_left - maze_margin_right
    maze_height = self.size[1] - maze_margin_bottom - maze_margin_top

    # Cell size = corridor width + wall thickness / 单个网格包含走廊通行净宽与墙体厚度
    cell_size = self.corridor_width + self.wall_thickness

    cells_x = min(self.maze_cells_x, int(maze_width / cell_size))
    cells_y = min(self.maze_cells_y, int(maze_height / cell_size))

    if cells_x < 2 or cells_y < 2:
      origin = np.array((center_x, center_y, 0.0))
      return TerrainOutput(origin=origin, geometries=geometries)

    actual_maze_width = cells_x * cell_size
    actual_maze_height = cells_y * cell_size
    maze_origin_x = maze_margin_left + (maze_width - actual_maze_width) / 2.0
    maze_origin_y = maze_margin_bottom + (maze_height - actual_maze_height) / 2.0

    # Generate base maze structure via DFS / 执行 DFS 生成树
    walls, spawn_cell = self._generate_maze(cells_x, cells_y, rng)

    # Map difficulty to extra openings / 根据课程难度计算开槽破壁比例
    estimated_iteration = int(difficulty * 10000)
    if estimated_iteration < self.curriculum_step_threshold:
      opening_ratio = self.extra_openings_ratio + 0.3
    else:
      progress = (difficulty - 0.2) / 0.8
      opening_ratio = self.extra_openings_ratio * (1.0 - progress * 0.7)

    opening_ratio = max(0.1, min(0.6, opening_ratio))

    # Remove extra walls for loops / 破壁形成环路
    walls = self._remove_extra_walls(
      walls, cells_x, cells_y, opening_ratio, spawn_cell, rng
    )

    # === Create wall geometries in MuJoCo / 实例化墙体几何盒 ===
    for wall_x, wall_y, direction in walls:
      if direction == "N":
        # North wall: horizontal wall at top of cell / 北向横向隔墙
        wx = maze_origin_x + (wall_x + 0.5) * cell_size
        wy = maze_origin_y + (wall_y + 1) * cell_size
        wall_length = cell_size / 2.0

        geom = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(wall_length, self.wall_thickness / 2.0, half_height),
          pos=(wx, wy, half_height),
          rgba=internal_wall_color,
        )
      else:  # direction == "E"
        # East wall: vertical wall at right of cell / 东向纵向隔墙
        wx = maze_origin_x + (wall_x + 1) * cell_size
        wy = maze_origin_y + (wall_y + 0.5) * cell_size
        wall_length = cell_size / 2.0

        geom = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(self.wall_thickness / 2.0, wall_length, half_height),
          pos=(wx, wy, half_height),
          rgba=internal_wall_color,
        )

      geom.contype = 1
      geom.conaffinity = 1
      geom.friction = np.array(self.friction)
      geometries.append(TerrainGeometry(geom=geom, color=internal_wall_color))

    # Spawn origin at spawn cell center (with small random offset)
    # 将机器人生成原点对齐至中心出生网格并施加 \pm 0.5m 抖动
    spawn_world_x, spawn_world_y = self._cell_to_world(
      spawn_cell[0],
      spawn_cell[1],
      cells_x,
      cells_y,
      maze_origin_x,
      maze_origin_y,
      cell_size,
    )
    spawn_offset_x = float(rng.uniform(-0.5, 0.5))
    spawn_offset_y = float(rng.uniform(-0.5, 0.5))
    origin = np.array(
      (spawn_world_x + spawn_offset_x, spawn_world_y + spawn_offset_y, 0.0)
    )

    return TerrainOutput(origin=origin, geometries=geometries)


@dataclass(kw_only=True)
class UniformPillarFieldTerrainCfg(SubTerrainCfg):
  """Pillar field with pillars placed uniformly at random across the terrain.

  在整个地形区域内随机均匀散布立柱的立柱群地形配置。

  Unlike ``PillarFieldTerrainCfg`` which derives pillars from a maze structure,
  this terrain scatters short pillars (boxes) uniformly across the entire arena
  with random orientations. There is **no spawn clear zone** — pillars may
  appear right next to the spawn point.
  不同于基于迷宫网格派生的柱状结构，此地形在整个竞技场内利用拒绝采样（Rejection Sampling）
  均匀散布具有随机偏航朝向的长方体立柱。特别注意：**不设出生点清空区**，
  立柱可能紧邻出生位置，迫使机器人学会极近距离的敏捷侧身绕行。

  Parameters control pillar count, dimensions and spacing. A minimum distance
  between pillar centres is enforced via rejection sampling to avoid overlap.
  参数精确控制立柱数量、截面几何尺寸与中心最小间距（min_pillar_spacing），防止几何体穿模重叠。
  """

  robot_height: float
  """Estimated robot standing height / 机器人站立估计高度 [m]。"""

  wall_height: float = 2.0
  """Height of pillars / 立柱基准高度 [m]。"""

  wall_height_range: tuple[float, float] | None = None
  """Optional per-pillar random height range (min, max) in meters.
  若设定，各立柱独立在此高度区间内均匀采样，以增强对高矮起伏立柱的鲁棒性。"""

  wall_thickness: float = 0.2
  """Thickness (narrow dimension) of each pillar / 立柱截面窄边厚度 [m]。"""

  pillar_length: float = 2.0
  """Length (long dimension) of each pillar / 立柱截面长边长度 [m]。"""

  num_pillars: int = 50
  """Number of pillars to place / 欲放置的立柱总数。"""

  min_pillar_spacing: float = 2.5
  """Minimum centre-to-centre distance between pillars [m] / 立柱中心点间最小防重叠间距。"""

  boundary_margin: float = 1.0
  """Margin from terrain edge where pillars are not placed [m] / 靠近外边缘的禁布边距。"""

  friction: tuple[float, float, float] = (1.0, 0.1, 0.01)
  """Ground and pillar friction coefficients / 摩擦力系数。"""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Procedurally sample and instantiate randomized pillars in MuJoCo.

    在 MuJoCo 仿真中程序化采样并实例化带随机偏航朝向的立柱。
    """
    body = spec.body("terrain")

    center_x = self.size[0] / 2.0
    center_y = self.size[1] / 2.0

    # Ground plane / 基础地平面
    plane = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(self.size[0] / 2.0, self.size[1] / 2.0, 0.02),
      pos=(center_x, center_y, -0.02),
      rgba=(0.45, 0.45, 0.5, 1.0),
    )
    plane.friction = np.array(self.friction)
    geometries = [TerrainGeometry(geom=plane, color=(0.45, 0.45, 0.5, 1.0))]

    pillar_color = (0.55, 0.50, 0.45, 1.0)

    # Placeable region (inside boundary margin) / 可放置立柱的有效二维范围
    x_lo = self.boundary_margin
    x_hi = self.size[0] - self.boundary_margin
    y_lo = self.boundary_margin
    y_hi = self.size[1] - self.boundary_margin

    # Place pillars with rejection sampling for minimum spacing
    # 利用拒绝采样算法放置指定数量的立柱
    placed: list[tuple[float, float]] = []
    max_attempts = self.num_pillars * 20  # generous budget / 最大尝试预算
    attempts = 0

    while len(placed) < self.num_pillars and attempts < max_attempts:
      px = float(rng.uniform(x_lo, x_hi))
      py = float(rng.uniform(y_lo, y_hi))
      attempts += 1

      # Check minimum spacing against all placed pillars
      # 校验与已布设立柱中心的欧式距离平方是否满足 d^2 \ge d_{min}^2
      too_close = False
      for ox, oy in placed:
        if (px - ox) ** 2 + (py - oy) ** 2 < self.min_pillar_spacing**2:
          too_close = True
          break
      if too_close:
        continue

      placed.append((px, py))

      # Random orientation (angle in radians)
      # 偏航角在 [0, \pi) 均匀随机采样
      angle = float(rng.uniform(0, math.pi))
      cos_a = math.cos(angle)
      sin_a = math.sin(angle)
      # MuJoCo quaternion: (w, x, y, z) for rotation around Z / 绕 Z 轴旋转四元数
      quat = (cos_a, 0.0, 0.0, sin_a)

      if self.wall_height_range is not None:
        h_min, h_max = self.wall_height_range
        height = float(rng.uniform(min(h_min, h_max), max(h_min, h_max)))
        height = max(0.08, height)
      else:
        height = self.wall_height
      half_height = height / 2.0

      geom = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(self.pillar_length / 2.0, self.wall_thickness / 2.0, half_height),
        pos=(px, py, half_height),
        quat=quat,
        rgba=pillar_color,
      )
      geom.contype = 1
      geom.conaffinity = 1
      geom.friction = np.array(self.friction)
      geometries.append(TerrainGeometry(geom=geom, color=pillar_color))

    # Spawn at terrain centre (no clear zone) / 机器人出生于地形中心（允许紧靠立柱）
    spawn_offset_x = float(rng.uniform(-0.5, 0.5))
    spawn_offset_y = float(rng.uniform(-0.5, 0.5))
    origin = np.array((center_x + spawn_offset_x, center_y + spawn_offset_y, 0.0))

    return TerrainOutput(origin=origin, geometries=geometries)


@dataclass(kw_only=True)
class SingleWallTerrainCfg(SubTerrainCfg):
  """Terrain with a single wall for simple obstacle avoidance training.

  单道横向阻挡墙地形：专用于基础避障机理与局部规划网络标定。

  This is the simplest obstacle avoidance scenario:
  - One horizontal wall in the center of the terrain
  - Robot spawns in front of the wall at a fixed distance
  - Goal is placed behind the wall
  - Robot must navigate around the wall to reach the goal
  基准结构特点：
  1. 地形中心设有一道沿 X 轴延伸的水平长方体阻挡墙；
  2. 机器人出生于墙体正前方固定距离（robot_distance_from_wall，通常为 4~6m）；
  3. 目标点设置在墙体后方，迫使机器人做出向左或向右的大曲率绕行；
  4. 支持底部悬空离地间隙（wall_bottom_gap_range）与墙宽随机化（wall_width_range）。

  Layout (top view, Y is forward) / 俯视俯拍布局:
    +---------------------------+
    |                           |
    |        Goal 2 (Y+10)      |  ← 最终远期目标点
    |        Goal 1 (Y+6)       |  ← 墙后主要目标点
    |                           |
    |   ==================      |  ← 核心阻挡墙 (Y=center)
    |                           |
    |       Robot (Y-4)         |  ← 机器人初始出生点
    |                           |
    +---------------------------+
  """

  robot_height: float
  """Estimated robot standing height / 机器人站立估计高度 [m]。"""

  wall_height: float = 2.0
  """Height of the wall (should be taller than robot) / 墙体总高度 [m]。"""

  wall_thickness: float = 0.2
  """Thickness of the wall / 墙体厚度 [m]。"""

  wall_width: float = 8.0
  """Width of the wall (horizontal extent) / 墙体基准水平宽度 [m]。"""

  wall_width_range: tuple[float, float] | None = None
  """If set, randomize wall width uniformly within (min, max). Overrides wall_width.
  若设定，墙体宽度在 [min, max] 随机采样，覆盖狭窄与宽阔障碍。"""

  wall_bottom_gap_range: tuple[float, float] | None = None
  """If set, cut a random bottom gap while keeping the wall top height unchanged.
  若设定，在墙体底部开出一定高度的悬空缝隙（模拟抬高的桌面或下垂帘幕）。"""

  robot_distance_from_wall: float = 4.0
  """Distance from robot spawn point to wall center / 机器人出生点至阻挡墙中心沿 Y 轴的距离 [m]。"""

  friction: tuple[float, float, float] = (1.0, 0.1, 0.01)
  """Ground and wall friction coefficients / 摩擦力系数。"""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Procedurally instantiate single wall obstacle in MuJoCo.

    在 MuJoCo 中构建单道水平障碍墙。
    """
    body = spec.body("terrain")

    # Calculate terrain center / 计算地形几何中心
    center_x = self.size[0] / 2.0
    center_y = self.size[1] / 2.0

    # Ground plane / 地面平板
    plane = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(self.size[0] / 2.0, self.size[1] / 2.0, 0.02),
      pos=(center_x, center_y, -0.02),
      rgba=(0.45, 0.45, 0.5, 1.0),
    )
    plane.friction = np.array(self.friction)
    geometries = [TerrainGeometry(geom=plane, color=(0.45, 0.45, 0.5, 1.0))]

    wall_color = (0.5, 0.45, 0.4, 1.0)  # Brown/stone color

    # Determine wall width (randomize if range is set) / 确定墙体随机宽度
    if self.wall_width_range is not None:
      actual_wall_width = rng.uniform(
        self.wall_width_range[0], self.wall_width_range[1]
      )
    else:
      actual_wall_width = self.wall_width

    # Handle bottom gap / 处理底部悬空缝隙
    if self.wall_bottom_gap_range is not None:
      wall_bottom_gap = float(
        rng.uniform(self.wall_bottom_gap_range[0], self.wall_bottom_gap_range[1])
      )
    else:
      wall_bottom_gap = 0.0
    wall_solid_height = max(float(self.wall_height) - wall_bottom_gap, 1e-3)
    wall_half_height = wall_solid_height / 2.0

    # === Single horizontal wall at terrain center ===
    # 墙体几何中心置于 (center_x, center_y)，实体底部抬高 wall_bottom_gap
    geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(actual_wall_width / 2.0, self.wall_thickness / 2.0, wall_half_height),
      pos=(center_x, center_y, wall_bottom_gap + wall_half_height),
      rgba=wall_color,
    )
    geom.contype = 1
    geom.conaffinity = 1
    geom.friction = np.array(self.friction)
    geometries.append(TerrainGeometry(geom=geom, color=wall_color))

    # Spawn origin: robot spawns in front of the wall (Y - robot_distance_from_wall)
    # 机器人朝向 +Y 正前方
    spawn_x = center_x
    spawn_y = center_y - self.robot_distance_from_wall
    origin = np.array((spawn_x, spawn_y, 0.0))

    return TerrainOutput(origin=origin, geometries=geometries)


@dataclass(kw_only=True)
class OpenFieldTerrainCfg(SubTerrainCfg):
  """Flat terrain with no obstacles for pure goal-directed navigation training.

  无任何障碍物的纯开阔平地地形：专用于训练本地规划网络在开阔无遮挡环境下的航向稳定性。

  This is the simplest possible scenario: a flat ground plane with no walls.
  The robot must learn to navigate toward a goal using only direction information.
  Spawn point is at the same relative position as SingleWallTerrainCfg (center_x,
  center_y - robot_distance_from_wall) for consistency with the mixed-scenario
  training pipeline.

  设计目的：
  在混合场景训练中，引入 20%~30% 的开阔平地，消除本地规划网络由于长时间避障训练而产生
  的“即使无障碍也惯性右偏/走 S 形”的避障偏置（Avoidance Bias），确保无障碍时以最高速度沿直线直扑目标。
  """

  robot_height: float
  """Estimated robot standing height / 机器人站立估计高度 [m]。"""

  robot_distance_from_wall: float = 4.0
  """Distance from robot spawn to terrain center / 出生点至地形中心距离（与 SingleWall 保持坐标对齐）。"""

  friction: tuple[float, float, float] = (1.0, 0.1, 0.01)
  """Ground friction coefficients / 地面摩擦系数。"""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Instantiate open flat ground plane with identical spawn positioning."""
    body = spec.body("terrain")

    # Calculate terrain center / 计算地形几何中心
    center_x = self.size[0] / 2.0
    center_y = self.size[1] / 2.0

    # Ground plane only — no walls or obstacles / 仅有平整地面，不放置任何障碍物
    plane = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(self.size[0] / 2.0, self.size[1] / 2.0, 0.02),
      pos=(center_x, center_y, -0.02),
      rgba=(0.45, 0.45, 0.5, 1.0),
    )
    plane.friction = np.array(self.friction)
    geometries = [TerrainGeometry(geom=plane, color=(0.45, 0.45, 0.5, 1.0))]

    # Spawn origin: same as SingleWall layout for consistency / 与单墙场景完全对齐的出生坐标
    spawn_x = center_x
    spawn_y = center_y - self.robot_distance_from_wall
    origin = np.array((spawn_x, spawn_y, 0.0))

    return TerrainOutput(origin=origin, geometries=geometries)


@dataclass(kw_only=True)
class IndoorRoomTerrainCfg(SubTerrainCfg):
  """Indoor room terrain: four outer walls + centre obstacle wall + wall furniture.

  室内房间复合地形：四面封闭外墙 + 中心阻挡横墙 + 沿墙室内家具散布。

  Layout (top view, +Y is forward / robot heading direction) / 空间布局俯视图:

    ╔═══════════════════════════════════╗
    ║                                   ║  ← 北侧外围实体墙 (North outer wall)
    ║       Key Goal 2 (Y+15)           ║  ← 远期第二关键目标
    ║       Key Goal 1 (Y+12.5)         ║  ← 越过障碍后第一目标
    ║                                   ║
    ║  ☐ ☐                  ☐ ☐         ║  ← 沿外墙散布的家具（桌、椅、柜、立柱）
    ║                                   ║
    ║   ════════════════════════         ║  ← 核心阻挡横墙 (位于 Y=terrain_cy)
    ║                                   ║
    ║  ☐ ☐                  ☐ ☐         ║  ← 沿外墙散布的家具
    ║                                   ║
    ║       Robot (Y-distance_from_wall) ║  ← 机器人初始生成位姿
    ║                                   ║
    ╚═══════════════════════════════════╝
      ↑                             ↑
    西侧外墙 (West)               东侧外墙 (East)

  The outer walls create a realistic indoor environment so raycast sensors
  encounter wall returns in all directions, improving sim-to-real transfer.
  Furniture (tables, chairs, cabinets, columns) placed near the outer walls
  gives local planner exposure to diverse obstacle shapes without blocking the path.
  设计机理与 Sim-to-Real 价值：
  1. 真实室内反射：四周外墙为三路激光测距传感器在全方向提供逼真的室内边界回波，显著缩小虚实迁移鸿沟；
  2. 多样化几何几何体：包含办公桌 (Desk)、椅子 (Chair)、文件柜 (Cabinet)、建筑立柱 (Column)；
  3. 绝对安全通行走廊：所有家具强制排除在机器人中央通行航道 (|x - room_center_x| < clear_zone_half) 之外，
     使局部规划器学习到“只对侵入航道的障碍产生反应，对侧方背景家具保持定速直行”的鲁棒表征。
  """

  robot_height: float
  """Estimated robot standing height [m] / 机器人站立估计高度。"""

  # ── Outer room dimensions / 外围房间物理边界尺寸 ──
  room_length_range: tuple[float, float] = (12.0, 16.0)
  """Y-extent of the room interior [m], sampled uniformly each episode / 房间纵向有效长度范围。"""

  room_width_range: tuple[float, float] = (12.0, 16.0)
  """X-extent of the room interior [m], sampled uniformly each episode / 房间横向有效宽度范围。"""

  outer_wall_height: float = 2.5
  """Height of the four outer walls [m] / 四面外围封闭墙体高度。"""

  outer_wall_thickness: float = 0.15
  """Thickness of the outer walls [m] / 外围墙壁厚度。"""

  # ── Centre obstacle wall / 中央核心避障阻挡墙 ──
  center_wall_width: float = 8.0
  """Width of the horizontal centre obstacle wall [m] (along X axis) / 中心横墙基准宽度。"""

  center_wall_width_range: tuple[float, float] | None = None
  """If set, randomise centre wall width uniformly in [min, max]. Overrides center_wall_width.
  若设定，中心墙宽度在 [min, max] 随机采样。"""

  center_wall_height: float | None = None
  """Height of the centre obstacle wall [m]. Defaults to outer_wall_height / 中心墙高度。"""

  center_wall_thickness: float = 0.2
  """Thickness of the centre obstacle wall [m] / 中心墙厚度。"""

  center_wall_bottom_gap_range: tuple[float, float] | None = None
  """If set, cut a bottom gap while keeping the centre wall top height unchanged / 中心墙悬空缝隙范围。"""

  # ── Furniture / 室内家具陈设参数 ──
  num_furniture_range: tuple[int, int] = (4, 8)
  """Min/max number of furniture pieces to place per episode / 随机家具件数范围。"""

  furniture_min_wall_dist: float = 0.1
  """Minimum distance from furniture surface to outer wall interior face [m] / 家具距离墙面的最近间隙。"""

  furniture_max_wall_dist: float = 2.0
  """Maximum distance from furniture centre to outer wall interior face [m] / 家具距离墙面的最大贴边距离。"""

  furniture_clear_zone_x_half: float = 3.0
  """Half-width of the central corridor (|Δx| < this value) where no furniture
  is placed, ensuring the robot's bypass path is unobstructed [m].
  中央通行净空走廊半宽（默认 3.0m，即宽度为 6m 的纵向通道禁止放置家具）。"""

  robot_distance_from_wall: float = 5.0
  """Distance from robot spawn origin to the centre obstacle wall along +Y [m] / 机器人至中心墙纵向间距。"""

  friction: tuple[float, float, float] = (1.0, 0.1, 0.01)
  """Ground and wall friction coefficients (sliding, torsional, rolling) / 接触摩擦力参数。"""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Procedurally instantiate indoor walls and random furniture in MuJoCo."""
    body = spec.body("terrain")
    tx = float(self.size[0])
    ty = float(self.size[1])
    cx = tx / 2.0
    cy = ty / 2.0
    geometries: list[TerrainGeometry] = []

    wall_color = (0.55, 0.50, 0.45, 1.0)  # warm beige – indoor wall colour
    floor_color = (0.45, 0.45, 0.5, 1.0)
    furniture_color = (0.4, 0.35, 0.3, 1.0)  # dark brown furniture

    # ── Ground plane / 室内地平面 ──
    plane = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(tx / 2.0, ty / 2.0, 0.02),
      pos=(cx, cy, -0.02),
      rgba=floor_color,
    )
    plane.friction = np.array(self.friction)
    geometries.append(TerrainGeometry(geom=plane, color=floor_color))

    # ── Room dimensions / 随机采样当前房间的长宽 ──
    room_w = float(rng.uniform(self.room_width_range[0], self.room_width_range[1]))
    room_l = float(rng.uniform(self.room_length_range[0], self.room_length_range[1]))
    rx_min = cx - room_w / 2.0
    rx_max = cx + room_w / 2.0
    ry_min = cy - room_l / 2.0
    ry_max = cy + room_l / 2.0
    owt = float(self.outer_wall_thickness)
    owh = float(self.outer_wall_height)

    def _add_wall(
      pos: tuple[float, float, float],
      size: tuple[float, float, float],
    ) -> None:
      g = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=size,
        pos=pos,
        rgba=wall_color,
      )
      g.contype = 1
      g.conaffinity = 1
      g.friction = np.array(self.friction)
      geometries.append(TerrainGeometry(geom=g, color=wall_color))

    # 绘制四面实体外墙 (North, South, East, West)
    _add_wall(
      pos=(cx, ry_max + owt / 2.0, owh / 2.0),
      size=(room_w / 2.0 + owt, owt / 2.0, owh / 2.0),
    )
    _add_wall(
      pos=(cx, ry_min - owt / 2.0, owh / 2.0),
      size=(room_w / 2.0 + owt, owt / 2.0, owh / 2.0),
    )
    _add_wall(
      pos=(rx_max + owt / 2.0, cy, owh / 2.0),
      size=(owt / 2.0, room_l / 2.0, owh / 2.0),
    )
    _add_wall(
      pos=(rx_min - owt / 2.0, cy, owh / 2.0),
      size=(owt / 2.0, room_l / 2.0, owh / 2.0),
    )

    # ── Centre obstacle wall / 实例化中央核心避障墙 ──
    if self.center_wall_width_range is not None:
      actual_cw = float(
        rng.uniform(self.center_wall_width_range[0], self.center_wall_width_range[1])
      )
    else:
      actual_cw = float(self.center_wall_width)
    cwh = float(self.center_wall_height if self.center_wall_height is not None else owh)
    cwt = float(self.center_wall_thickness)
    if self.center_wall_bottom_gap_range is not None:
      cwall_bottom_gap = float(
        rng.uniform(
          self.center_wall_bottom_gap_range[0],
          self.center_wall_bottom_gap_range[1],
        )
      )
    else:
      cwall_bottom_gap = 0.0
    cwall_solid_height = max(cwh - cwall_bottom_gap, 1e-3)
    cwall_half_height = cwall_solid_height / 2.0
    g_cwall = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(actual_cw / 2.0, cwt / 2.0, cwall_half_height),
      pos=(cx, cy, cwall_bottom_gap + cwall_half_height),
      rgba=wall_color,
    )
    g_cwall.contype = 1
    g_cwall.conaffinity = 1
    g_cwall.friction = np.array(self.friction)
    geometries.append(TerrainGeometry(geom=g_cwall, color=wall_color))

    # ── Furniture placement / 贴墙散布家具 ──
    num_furn = int(
      rng.integers(self.num_furniture_range[0], self.num_furniture_range[1] + 1)
    )
    spawn_y = cy - float(self.robot_distance_from_wall)
    clear_x_half = float(self.furniture_clear_zone_x_half)

    max_attempts = 20
    placed = 0
    for _ in range(num_furn * max_attempts):
      if placed >= num_furn:
        break
      # Random wall side: 0=North, 1=South, 2=East, 3=West
      side = int(rng.integers(0, 4))
      d_from_wall = float(
        rng.uniform(self.furniture_min_wall_dist, self.furniture_max_wall_dist)
      )

      if side == 0:  # 北墙内侧
        fy = ry_max - owt - d_from_wall
        fx = float(rng.uniform(rx_min + owt + 0.5, rx_max - owt - 0.5))
      elif side == 1:  # 南墙内侧
        fy = ry_min + owt + d_from_wall
        fx = float(rng.uniform(rx_min + owt + 0.5, rx_max - owt - 0.5))
      elif side == 2:  # 东墙内侧
        fx = rx_max - owt - d_from_wall
        fy = float(rng.uniform(ry_min + owt + 0.5, ry_max - owt - 0.5))
      else:  # 西墙内侧
        fx = rx_min + owt + d_from_wall
        fy = float(rng.uniform(ry_min + owt + 0.5, ry_max - owt - 0.5))

      # 关键过滤：若侵入中央通行航道 (|fx - cx| < clear_x_half)，果断拒绝以防堵塞路径
      if abs(fx - cx) < clear_x_half:
        continue

      # 随机生成具体的家具种类 (0: 办公桌, 1: 椅子, 2: 柜子, 3: 圆柱立柱)
      furn_kind = int(rng.integers(0, 4))

      if furn_kind == 0:  # Desk / 办公桌: Box ~ 1.0 × 0.6 × 0.7
        hw = float(rng.uniform(0.25, 0.60))
        hd = float(rng.uniform(0.15, 0.35))
        ht = 0.35
        if rng.random() > 0.5:
          hw, hd = hd, hw
        g = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(hw, hd, ht),
          pos=(fx, fy, ht),
          rgba=furniture_color,
        )
      elif furn_kind == 1:  # Chair / 靠背椅: Box ~ 0.45 × 0.45 × 0.45
        hs = float(rng.uniform(0.18, 0.25))
        ht = 0.225
        g = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(hs, hs, ht),
          pos=(fx, fy, ht),
          rgba=furniture_color,
        )
      elif furn_kind == 2:  # Cabinet / 文件储物柜: Box ~ 0.6 × 0.4 × 1.2
        hw = float(rng.uniform(0.20, 0.40))
        hd = float(rng.uniform(0.15, 0.30))
        ht = float(rng.uniform(0.35, 0.75))
        if rng.random() > 0.5:
          hw, hd = hd, hw
        g = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=(hw, hd, ht),
          pos=(fx, fy, ht),
          rgba=furniture_color,
        )
      else:  # Column / 建筑承重立柱: Cylinder r=0.2, h=0.8–1.2
        r = float(rng.uniform(0.12, 0.25))
        ht = float(rng.uniform(0.40, 0.60))
        g = body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          size=(r, ht),
          pos=(fx, fy, ht),
          rgba=furniture_color,
        )

      g.contype = 1
      g.conaffinity = 1
      g.friction = np.array(self.friction)
      geometries.append(TerrainGeometry(geom=geom_kind_to_g(g), color=furniture_color) if 'geom_kind_to_g' in locals() else TerrainGeometry(geom=g, color=furniture_color))
      placed += 1

    # ── Spawn origin / 机器人出生坐标 ──
    origin = np.array((cx, spawn_y, 0.0))
    return TerrainOutput(origin=origin, geometries=geometries)


def _make_mixed_scenario_generator_cfg(
  robot_height: float, play: bool
) -> TerrainGeneratorCfg:
  """Create terrain generator for mixed-scenario training (40/30/30 split).

  创建面向混合场景训练的多样化地形生成器配置（30% 固定单墙 / 30% 开阔平地 / 25% 随机宽单墙 / 15% 悬空墙）。

  Three scenario types mixed by proportion:
  - 30% SingleWall (fixed 8m width): standard right-bypass avoidance / 8m 标准单墙避障
  - 30% OpenField (no walls): pure goal-directed navigation / 纯开阔平地直行导航
  - 25% SingleWall (random 2-8m width): generalized wall avoidance / 随机 2~8m 泛化墙体避障
  - 15% SingleWall (suspended): elevated wall with bottom gap / 悬空墙（下部透空）

  Uses a 5x2 grid (10 terrain cells) so that with 2048 envs, each cell
  gets ~205 envs with diverse terrain types.
  使用 5x2 网格（共 10 块地形单元），每个单元 30x30m。
  当并行环境数为 2048 时，每个地形单元承载约 205 个并行智能体，提供丰富的场景交叉混合分布。
  """
  return TerrainGeneratorCfg(
    size=(30.0, 30.0),
    border_width=2.0,
    num_rows=5,
    num_cols=2,
    curriculum=False,
    sub_terrains={
      # 30%: Fixed 8m wide wall (standard right-bypass obstacle avoidance)
      "single_wall_fixed": SingleWallTerrainCfg(
        proportion=0.30,
        robot_height=robot_height,
        wall_height=max(2.0, robot_height + 0.5),
        wall_thickness=0.2,
        wall_width=8.0,
        robot_distance_from_wall=6.0,
      ),
      # 30%: Open field — no obstacles, pure goal navigation
      "open_field": OpenFieldTerrainCfg(
        proportion=0.3,
        robot_height=robot_height,
        robot_distance_from_wall=6.0,
      ),
      # 25%: Random wall width 2-8m for generalization
      "single_wall_random": SingleWallTerrainCfg(
        proportion=0.25,
        robot_height=robot_height,
        wall_height=max(2.0, robot_height + 0.5),
        wall_thickness=0.2,
        wall_width=5.0,  # Fallback (overridden by wall_width_range)
        wall_width_range=(2.0, 8.0),
        robot_distance_from_wall=6.0,
      ),
      # 15%: Suspended wall, matching real cases with empty space near the floor
      "single_wall_suspended": SingleWallTerrainCfg(
        proportion=0.15,
        robot_height=robot_height,
        wall_height=max(2.0, robot_height + 0.5),
        wall_thickness=0.2,
        wall_width=8.0,
        wall_bottom_gap_range=(0.20, 0.45),
        robot_distance_from_wall=6.0,
      ),
    },
    difficulty_range=(0.0, 1.0),
    add_lights=True,
  )


def _make_short_corridor_maze_generator_cfg(
  robot_height: float, play: bool, curriculum_step_threshold: int = 2000
) -> TerrainGeneratorCfg:
  """Create terrain generator for short-corridor maze with many openings.

  创建具备短通道与多出口特性的短廊道迷宫生成器配置（专用于右侧绕行规避）。

  This maze is designed for RIGHT-SIDE BYPASS navigation:
  - Maintains proper maze structure (connected corridors)
  - MORE maze cells to fill the available space
  - MORE OPENINGS (higher extra_openings_ratio = more escape routes)
  - Wide corridors (4m+) for comfortable robot navigation
  - LARGE central spawn area with cleared surrounding cells
  设计指标：
  - 10x10 网格铺满 50x50m 竞技场；
  - 额外破壁开槽比例提升至 0.55（相比标准 0.35 拥有更多出口）；
  - 出生点周围保持 2 格（5x5 单元，直径约 21m）无障碍安全区；
  - 保证机器人在任意死胡同前均能快速找到较短的绕行脱困路径。
  """
  grid_rows = 3
  grid_cols = 8 if not play else 4

  return TerrainGeneratorCfg(
    size=(50.0, 50.0),
    border_width=12.0 if play else 8.0,
    num_rows=grid_rows,
    num_cols=grid_cols,
    curriculum=True,
    sub_terrains={
      "short_corridor_maze": TrueMazeTerrainCfg(
        proportion=1.0,
        robot_height=robot_height,
        wall_height=max(2.0, robot_height + 0.5),
        wall_thickness=0.2,
        boundary_margin=0.5,
        corridor_width=4.0,
        maze_cells_x=10,
        maze_cells_y=10,
        extra_openings_ratio=0.55,
        spawn_clear_cells=2,
        curriculum_step_threshold=curriculum_step_threshold,
        narrow_margin=1.0,
        wide_margin=2.0,
      )
    },
    difficulty_range=(0.0, 1.0),
    add_lights=True,
  )


def _make_true_maze_generator_cfg(
  robot_height: float, play: bool, curriculum_step_threshold: int = 2000
) -> TerrainGeneratorCfg:
  """Create terrain generator for true maze environment.

  创建标准真迷宫地形生成器配置（基于递归回溯树状结构）。
  通道宽度 4.0m，外边距采用非对称设计，提供完整的迷宫探索与全局导航规划挑战。
  """
  grid_rows = 3
  grid_cols = 8 if not play else 4

  return TerrainGeneratorCfg(
    size=(60.0, 60.0),
    border_width=15.0 if play else 10.0,
    num_rows=grid_rows,
    num_cols=grid_cols,
    curriculum=True,
    sub_terrains={
      "true_maze": TrueMazeTerrainCfg(
        proportion=1.0,
        robot_height=robot_height,
        wall_height=max(2.0, robot_height + 0.5),
        wall_thickness=0.2,
        boundary_margin=0.5,
        corridor_width=4.0,
        maze_cells_x=10,
        maze_cells_y=10,
        extra_openings_ratio=0.35,
        spawn_clear_cells=1,
        curriculum_step_threshold=curriculum_step_threshold,
        narrow_margin=2.0,
        wide_margin=6.0,
      )
    },
    difficulty_range=(0.0, 1.0),
    add_lights=True,
  )


@dataclass(kw_only=True)
class ObstacleFieldTerrainCfg(SubTerrainCfg):
  """Flat patch populated with mixed-shape obstacles.

  散布多种几何形状障碍物（圆柱、球体、长方体、胶囊体、椭球体）的离散障碍场地配置。

  Curriculum stages based on difficulty / 基于课程难度的障碍物高度分阶段退火:
    - Stage 1 (difficulty < 0.33): All obstacles at robot height / 阶段 1：所有障碍物均与机器人等高 (1.0x)
    - Stage 2 (0.33 <= difficulty < 0.66): 1/2 at robot height, 1/2 at 0.5x / 阶段 2：半数等高，半数矮化 (0.5x)
    - Stage 3 (difficulty >= 0.66): 1/3 at robot height, 1/3 at 0.5x, 1/3 at 0.25x / 阶段 3：混合 1.0x, 0.5x 与 0.25x 超低矮障碍

  Layout / 空间几何与安全边界:
    - ~1/3 of area is clear space (left side) / 左侧 1/3 为机器人出生开阔净空区
    - Obstacles are placed sparsely in the remaining 2/3 / 右侧 2/3 区域通过碰撞球排斥采样稀疏布设障碍
    - min_gap: Ensures minimal passage gap for humanoid robot / 保证相邻障碍间留有双足机器人安全通过的最小缝隙
  """

  robot_height: float
  """Estimated robot standing height / 机器人站立估计高度 [m]。"""

  min_obstacles: int = 6
  """Minimum number of obstacles / 障碍物最少数目。"""

  max_obstacles: int = 10
  """Maximum number of obstacles / 障碍物最多数目。"""

  radius_range: tuple[float, float] = (0.15, 0.35)
  """Obstacle bounding radius range [m] / 障碍物水平外包络半径区间。"""

  height_jitter: float = 0.03
  """Random jitter added to obstacle height [m] / 障碍物高度轻度随机抖动。"""

  friction: tuple[float, float, float] = (1.0, 0.1, 0.01)
  """Friction coefficients / 表面接触摩擦力。"""

  # Minimum gap between obstacles for robot passage (robot width ~0.4m + margin)
  # 相邻障碍物之间的最小物理净空（机器人骨架宽约 0.4m，预留充足边距）
  min_gap: float = 0.6

  # Safe spawn radius around origin where no obstacles are placed
  # 机器人出生点周围的绝对无障碍禁布半径 [m]
  spawn_safe_radius: float = 1.2

  # Lower bound of obstacle height as a fraction of robot height
  # 障碍物相对于机器人身高的最小高度比例下限（防止低于膝盖被完全遮蔽）
  min_height_scale: float = 0.25

  def _height_scales(
    self, num_obstacles: int, difficulty: float, rng: np.random.Generator
  ) -> list[float]:
    """Compute height scales based on curriculum stage (difficulty).

    依据当前环境课程难度值计算各障碍物的高度缩放因子列表。
    """
    if difficulty < 1.0 / 3.0:
      # Stage 1: all obstacles at full robot height / 阶段 1：全高
      scales = [1.0] * num_obstacles
    elif difficulty < 2.0 / 3.0:
      # Stage 2: half at full height, half at 0.5x / 阶段 2：半数半高
      num_half_height = num_obstacles // 2
      num_full_height = num_obstacles - num_half_height
      scales = [1.0] * num_full_height + [0.5] * num_half_height
    else:
      # Stage 3: 1/3 at full, 1/3 at 0.5x, 1/3 at 0.25x / 阶段 3：三分化
      num_each = max(1, num_obstacles // 3)
      num_full = num_each
      num_half = num_each
      num_quarter = num_obstacles - num_full - num_half
      scales = [1.0] * num_full + [0.5] * num_half + [0.25] * num_quarter
    rng.shuffle(scales)
    return scales

  def _sample_position(
    self,
    radius: float,
    rng: np.random.Generator,
    placed: list[tuple[float, float, float]],
    origin: tuple[float, float],
    obstacle_zone_x_start: float,
  ) -> tuple[float, float] | None:
    """Sample obstacle position ensuring sparse placement and safe spawn.

    执行带安全几何约束的拒绝采样：
    1. 仅在右侧 2/3 障碍区内生成；
    2. 距离出生原点保持大于 spawn_safe_radius；
    3. 与所有已放置障碍物保持大于 radius + pr + min_gap 距离。
    """
    for _ in range(30):
      # Place obstacles only in the obstacle zone (right 2/3 of terrain)
      x = float(
        rng.uniform(obstacle_zone_x_start + radius + 0.2, self.size[0] - radius - 0.2)
      )
      y = float(rng.uniform(radius + 0.2, self.size[1] - radius - 0.2))

      # Check distance from spawn origin / 校验出生点防碰撞距离
      dist_to_origin = np.sqrt((x - origin[0]) ** 2 + (y - origin[1]) ** 2)
      if dist_to_origin < self.spawn_safe_radius + radius:
        continue

      # Check distance from all placed obstacles (ensure passage gap)
      # 校验与其他已布设障碍物之间的最小通路间距
      too_close = False
      for px, py, pr in placed:
        dist = np.sqrt((x - px) ** 2 + (y - py) ** 2)
        if dist < radius + pr + self.min_gap:
          too_close = True
          break
      if not too_close:
        return x, y
    return None

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Procedurally instantiate random 3D obstacle shapes in MuJoCo."""
    body = spec.body("terrain")
    # Spawn origin at center of clear zone (left 1/3)
    # 出生原点位于左侧 1/3 净空区中心
    clear_zone_width = self.size[0] / 3.0
    origin = np.array((clear_zone_width / 2.0, self.size[1] / 2.0, 0.0))

    # Ground plane / 地面平板
    plane = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(self.size[0] / 2.0, self.size[1] / 2.0, 0.02),
      pos=(self.size[0] / 2.0, self.size[1] / 2.0, -0.02),
      rgba=(0.45, 0.45, 0.5, 1.0),
    )
    plane.friction = np.array(self.friction)
    geometries = [TerrainGeometry(geom=plane, color=(0.45, 0.45, 0.5, 1.0))]

    obstacle_zone_x_start = clear_zone_width

    num_obstacles = int(rng.integers(self.min_obstacles, self.max_obstacles + 1))
    height_scales = self._height_scales(num_obstacles, difficulty, rng)

    # 混合几何图元形状集合
    shapes = (
      mujoco.mjtGeom.mjGEOM_CYLINDER,
      mujoco.mjtGeom.mjGEOM_SPHERE,
      mujoco.mjtGeom.mjGEOM_BOX,
      mujoco.mjtGeom.mjGEOM_CAPSULE,
      mujoco.mjtGeom.mjGEOM_ELLIPSOID,
    )

    placed: list[tuple[float, float, float]] = []
    for scale in height_scales:
      scale = max(scale, self.min_height_scale)
      target_height = max(0.15, self.robot_height * scale)
      target_height += rng.uniform(-self.height_jitter, self.height_jitter)
      target_height = max(0.12, target_height)

      radius = float(rng.uniform(*self.radius_range))
      pos = self._sample_position(
        radius, rng, placed, (origin[0], origin[1]), obstacle_zone_x_start
      )
      if pos is None:
        continue
      x, y = pos
      placed.append((x, y, radius))

      geom_type = shapes[int(rng.integers(0, len(shapes)))]
      if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
        r = max(radius, target_height / 2.0)
        geom = body.add_geom(
          type=geom_type,
          size=(r, 0.0, 0.0),
          pos=(x, y, r),
        )
      elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
        half_h = target_height / 2.0
        geom = body.add_geom(
          type=geom_type,
          size=(radius, radius, half_h),
          pos=(x, y, half_h),
        )
      elif geom_type == mujoco.mjtGeom.mjGEOM_BOX:
        sx = radius * float(rng.uniform(0.9, 1.3))
        sy = radius * float(rng.uniform(0.9, 1.3))
        half_h = target_height / 2.0
        geom = body.add_geom(
          type=geom_type,
          size=(sx, sy, half_h),
          pos=(x, y, half_h),
        )
      elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
        half_length = max(target_height / 2.0 - radius, 0.02)
        geom = body.add_geom(
          type=geom_type,
          size=(radius, half_length, 0.0),
          pos=(x, y, radius + half_length),
        )
      else:  # Ellipsoid
        half_h = target_height / 2.0
        geom = body.add_geom(
          type=geom_type,
          size=(radius, radius * 0.8, half_h),
          pos=(x, y, half_h),
        )

      geom.contype = 1
      geom.conaffinity = 1
      geom.friction = np.array(self.friction)
      color = rng.uniform(0.25, 0.85, size=3)
      geom.rgba = np.array([color[0], color[1], color[2], 1.0], dtype=np.float32)
      geometries.append(TerrainGeometry(geom=geom, color=tuple(geom.rgba)))

    return TerrainOutput(origin=origin, geometries=geometries)


def _make_obstacle_with_mild_rough_generator_cfg(
  robot_height: float, play: bool
) -> TerrainGeneratorCfg:
  """Create mixed terrain: obstacles (70%) + mild rough heightfield (30%).

  创建复合地形生成器配置：70% 离散障碍物地块 + 30% 轻度高度场粗糙起伏地块。

  Combines the obstacle families from ComplexGeneralization with lightweight
  heightfield-based rough terrain at very low difficulty. The rough tiles use
  only heightfields (no extra geom bodies), so they do NOT increase nconmax
  pressure — in fact they *reduce* average contact load compared to pure
  obstacle terrain.
  架构优势：
  - 粗糙地面全部基于 Heightfield 表面，不增加额外的 MuJoCo 碰撞几何体数量，保持 nconmax=256 即可稳定运行；
  - 难度严格限制在 0.16 以下（台阶高度 ≤ 1.6 cm，坡度因子 ≤ 0.16），模拟近乎平坦但有地表碎石和轻微起伏的真实地面；
  - 防止策略在单纯障碍物训练时产生灾难性遗忘，同时兼备避障与稳健踩踏越障能力。
  """
  grid_rows = 4
  grid_cols = 8 if not play else 4

  # --- 70% obstacle tiles (same families as ComplexGeneralization) ---
  obstacle_scale = 0.70
  obstacle_sub_terrains: dict[str, SubTerrainCfg] = {
    "thin_pillar_field": UniformPillarFieldTerrainCfg(
      proportion=0.40 * obstacle_scale,
      robot_height=robot_height,
      wall_height=max(2.0, robot_height + 0.5),
      wall_height_range=(
        (4.0 / 7.0) * robot_height,
        max(2.0, robot_height + 0.5),
      ),
      wall_thickness=0.08,
      pillar_length=0.9,
      num_pillars=60,
      min_pillar_spacing=2.2,
      boundary_margin=1.0,
    ),
    "irregular_obstacle_field": ObstacleFieldTerrainCfg(
      proportion=0.60 * obstacle_scale,
      robot_height=robot_height,
      min_obstacles=24,
      max_obstacles=42,
      radius_range=(0.06, 0.30),
      height_jitter=0.04,
      min_gap=0.45,
      spawn_safe_radius=1.2,
      min_height_scale=(2.0 / 3.0),
    ),
  }

  # --- 30% mild rough tiles (heightfield only, no geom bodies) ---
  rough_scale = 0.30
  rough_sub_terrains: dict[str, SubTerrainCfg] = {
    "mild_flat": BoxFlatTerrainCfg(
      proportion=0.20 * rough_scale,
    ),
    "mild_pyramid_stairs": BoxPyramidStairsTerrainCfg(
      proportion=0.20 * rough_scale,
      step_height_range=(0.0, 0.1),
      step_width=0.3,
      platform_width=3.0,
      border_width=1.0,
    ),
    "mild_pyramid_stairs_inv": BoxInvertedPyramidStairsTerrainCfg(
      proportion=0.20 * rough_scale,
      step_height_range=(0.0, 0.1),
      step_width=0.3,
      platform_width=3.0,
      border_width=1.0,
    ),
    "mild_hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
      proportion=0.10 * rough_scale,
      slope_range=(0.0, 1.0),
      platform_width=2.0,
      border_width=0.25,
    ),
    "mild_random_rough": HfRandomUniformTerrainCfg(
      proportion=0.15 * rough_scale,
      noise_range=(0.02, 0.10),
      noise_step=0.02,
      border_width=0.25,
    ),
    "mild_wave_terrain": HfWaveTerrainCfg(
      proportion=0.15 * rough_scale,
      amplitude_range=(0.0, 0.2),
      num_waves=4,
      border_width=0.25,
    ),
  }

  return TerrainGeneratorCfg(
    size=(50.0, 50.0),
    border_width=12.0 if play else 8.0,
    num_rows=grid_rows,
    num_cols=grid_cols,
    curriculum=True,
    sub_terrains={**obstacle_sub_terrains, **rough_sub_terrains},
    difficulty_range=(0.0, 0.16),
    add_lights=True,
  )


def _make_obstacle_flat_generator_cfg(
  robot_height: float, play: bool
) -> TerrainGeneratorCfg:
  """Create flat terrain with obstacles only (no rough heightfield tiles).

  创建纯平地障碍物地形生成器配置（无粗糙高度场）。
  包含 40% 细长立柱群与 60% 异构障碍群，用于 Stage 2 阶段专注于学习障碍物避碰。
  """
  grid_rows = 4
  grid_cols = 8 if not play else 4

  sub_terrains: dict[str, SubTerrainCfg] = {
    "thin_pillar_field": UniformPillarFieldTerrainCfg(
      proportion=0.40,
      robot_height=robot_height,
      wall_height=max(2.0, robot_height + 0.5),
      wall_height_range=(
        (4.0 / 7.0) * robot_height,
        max(2.0, robot_height + 0.5),
      ),
      wall_thickness=0.08,
      pillar_length=0.9,
      num_pillars=60,
      min_pillar_spacing=2.2,
      boundary_margin=1.0,
    ),
    "irregular_obstacle_field": ObstacleFieldTerrainCfg(
      proportion=0.60,
      robot_height=robot_height,
      min_obstacles=24,
      max_obstacles=42,
      radius_range=(0.06, 0.30),
      height_jitter=0.04,
      min_gap=0.45,
      spawn_safe_radius=1.2,
      min_height_scale=(2.0 / 3.0),
    ),
  }

  return TerrainGeneratorCfg(
    size=(50.0, 50.0),
    border_width=12.0 if play else 8.0,
    num_rows=grid_rows,
    num_cols=grid_cols,
    curriculum=True,
    sub_terrains=sub_terrains,
    difficulty_range=(0.0, 0.16),
    add_lights=True,
  )


def unitree_g1_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 rough terrain velocity configuration.

  创建 Unitree G1 双足机器人粗糙地形速度控制基准环境配置。
  配置包含：
  - 机器人实体：Unitree G1 29自由度/23自由度活跃关节配置；
  - 接触力学传感：双足地面接触检测、自身干涉碰撞、躯干/髋部异常碰撞、足端侧向踢撞障碍物检测；
  - 多模态感知矩阵：前向、左向、右向三路 8x8 VL53L8CX 激光测距阵列，以及 Critic 专用的特权地面高度场扫描（132点网格）；
  - 完备的域随机化：关节初始角度/角速度随机扰动、质心 COM 偏移、摩擦力抖动、外参相机位姿抖动。
  """
  cfg = make_velocity_env_cfg()

  cfg.scene.entities = {"robot": get_active_g1_n3_robot_cfg()}

  site_names = ("left_foot", "right_foot")
  geom_names = tuple(
    f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
  )

  # Foot contact sensor with ground terrain / 足底接触力传感器（追踪腾空时间与法向支持力）
  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  # Self collision sensor / 自碰撞检测传感器（骨盆与肢体间干涉）
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )
  # Body collision sensor: detects collisions of body parts (thigh, shin, hip, pelvis)
  # excluding feet. Used for ABS-style collision penalty.
  # 躯干/大腿/小腿障碍碰撞传感器（排除足部）：用于碰撞硬惩罚
  body_collision_cfg = ContactSensorCfg(
    name="body_collision",
    primary=ContactMatch(
      mode="body",
      pattern=(
        r"pelvis",
        r".*_hip_.*_link",
        r".*_knee_link",  # knee/shin bodies
        r"torso_link",
        r"waist_.*_link",
      ),
      entity="robot",
    ),
    secondary=None,  # Any contact (ground, obstacles, etc.)
    fields=("force",),
    reduce="netforce",
    num_slots=1,
  )
  # Feet horizontal collision sensor: detects feet kicking obstacles/walls
  # Used for ABS-style feet_collision penalty.
  # 足端侧向踢撞障碍物检测传感器
  feet_collision_cfg = ContactSensorCfg(
    name="feet_collision",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=None,  # Any contact
    fields=("force",),
    reduce="netforce",
    num_slots=1,
  )
  # VL53L8CX reports a measured detection volume of 45° horizontal/vertical
  # and a 65° diagonal square FoV.
  square_fovy_deg = _vl53l8cx_square_fovy_deg()
  raycast_update_period_s = _VL53L8CX_UPDATE_PERIOD_S
  # 1. Forward camera raycast sensor / 正前向 8x8 测距传感器
  raycast_cfg = RayCastSensorCfg(
    name="raycast",
    frame=ObjRef(type="site", name="forward_camera", entity="robot"),
    pattern=PinholeCameraPatternCfg(
      width=_VL53L8CX_SENSOR_WIDTH,
      height=_VL53L8CX_SENSOR_HEIGHT,
      fovy=square_fovy_deg,
    ),
    ray_alignment="base",
    max_distance=_VL53L8CX_MAX_DISTANCE_M,
    update_period=raycast_update_period_s,
    exclude_parent_body=True,
    include_geom_groups=(0,),
  )
  # 2. Left-side raycast sensor mounted on neck / 颈部左侧外向 8x8 测距传感器
  raycast_left_cfg = RayCastSensorCfg(
    name="raycast_left",
    frame=ObjRef(type="site", name="left_camera", entity="robot"),
    pattern=PinholeCameraPatternCfg(
      width=_VL53L8CX_SENSOR_WIDTH,
      height=_VL53L8CX_SENSOR_HEIGHT,
      fovy=square_fovy_deg,
    ),
    ray_alignment="base",
    max_distance=_VL53L8CX_MAX_DISTANCE_M,
    update_period=raycast_update_period_s,
    exclude_parent_body=True,
    include_geom_groups=(0,),
  )
  # 3. Right-side raycast sensor mounted on neck / 颈部右侧外向 8x8 测距传感器
  raycast_right_cfg = RayCastSensorCfg(
    name="raycast_right",
    frame=ObjRef(type="site", name="right_camera", entity="robot"),
    pattern=PinholeCameraPatternCfg(
      width=_VL53L8CX_SENSOR_WIDTH,
      height=_VL53L8CX_SENSOR_HEIGHT,
      fovy=square_fovy_deg,
    ),
    ray_alignment="base",
    max_distance=_VL53L8CX_MAX_DISTANCE_M,
    update_period=raycast_update_period_s,
    exclude_parent_body=True,
    include_geom_groups=(0,),
  )
  # 4. Critic terrain scan sensor for privileged terrain height observations.
  # Critic 专属非对称下视角高度场扫描点阵（前向 4.0m，后方 0.2m，左右各 0.5m，总计 132 点）
  critic_terrain_scan_cfg = RayCastSensorCfg(
    name="critic_terrain_scan",
    frame=ObjRef(type="body", name="pelvis", entity="robot"),
    pattern=GridPatternCfg(
      size=(4.2, 1.0),
      resolution=0.2,
      direction=(0.0, 0.0, -1.0),
      offset=(1.9, 0.0),
    ),
    ray_alignment="yaw",
    max_distance=3.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),
  )
  if play:
    # Enable debug rendering of the raycast grids only during play
    for _rc_cfg in (raycast_cfg, raycast_left_cfg, raycast_right_cfg):
      _rc_cfg.debug_vis = True
      _rc_cfg.viz = RayCastSensorCfg.VizCfg(
        show_rays=True,
        show_normals=False,
        hit_color=(0.1, 0.8, 0.2, 0.9),
        miss_color=(0.8, 0.2, 0.2, 0.5),
      )
  cfg.scene.sensors = (
    feet_ground_cfg,
    self_collision_cfg,
    body_collision_cfg,
    feet_collision_cfg,
    raycast_cfg,
    raycast_left_cfg,
    raycast_right_cfg,
    critic_terrain_scan_cfg,
  )

  # Remove inherited height_scan from both actor and critic
  for group_name in ("actor", "critic"):
    group = cfg.observations.get(group_name)
    if group is not None and "height_scan" in group.terms:
      del group.terms["height_scan"]

  # Add terrain_heights to critic using normalized observation
  cfg.observations["critic"].terms["terrain_heights"] = ObservationTermCfg(
    func=mdp.height_scan_observations,
    params={
      "sensor_name": critic_terrain_scan_cfg.name,
      "base_height": 0.9,
    },
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = get_active_g1_action_scale()

  cfg.viewer.body_name = "torso_link"

  assert cfg.commands is not None
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.15

  cfg.observations["critic"].terms["foot_height"].params[
    "asset_cfg"
  ].site_names = site_names

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

  # Increase COM randomization (±0.05 all axes) / 质心偏移域随机化
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.05, 0.05),
    1: (-0.05, 0.05),
    2: (-0.05, 0.05),
  }

  # Joint reset DR / 关节初始重置扰动
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.2, 0.2)
  cfg.events["reset_robot_joints"].params["velocity_range"] = (-0.2, 0.2)

  # Raycast camera site position DR (±5cm per axis) / 相机安装位置抖动
  cfg.events["camera_pos_forward"] = EventTermCfg(
    func=dr.site_pos,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", site_names=("forward_camera",)),
      "operation": "add",
      "ranges": {0: (-0.05, 0.05), 1: (-0.05, 0.05), 2: (-0.05, 0.05)},
    },
  )
  cfg.events["camera_pos_left"] = EventTermCfg(
    func=dr.site_pos,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", site_names=("left_camera",)),
      "operation": "add",
      "ranges": {0: (-0.05, 0.05), 1: (-0.05, 0.05), 2: (-0.05, 0.05)},
    },
  )
  cfg.events["camera_pos_right"] = EventTermCfg(
    func=dr.site_pos,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", site_names=("right_camera",)),
      "operation": "add",
      "ranges": {0: (-0.05, 0.05), 1: (-0.05, 0.05), 2: (-0.05, 0.05)},
    },
  )

  # Raycast camera orientation DR / 相机安装姿态角外参抖动
  cfg.events["camera_orient_forward"] = EventTermCfg(
    func=dr.site_quat,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", site_names=("forward_camera",)),
      "roll_range": _RAYCAST_CAMERA_ORIENT_RANGE_RAD,
      "pitch_range": _RAYCAST_FORWARD_UPWARD_PITCH_RANGE_RAD,
      "yaw_range": _RAYCAST_CAMERA_ORIENT_RANGE_RAD,
    },
  )
  cfg.events["camera_orient_left"] = EventTermCfg(
    func=dr.site_quat,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", site_names=("left_camera",)),
      "roll_range": _RAYCAST_LEFT_UPWARD_ROLL_RANGE_RAD,
      "pitch_range": _RAYCAST_CAMERA_ORIENT_RANGE_RAD,
      "yaw_range": _RAYCAST_CAMERA_ORIENT_RANGE_RAD,
    },
  )
  cfg.events["camera_orient_right"] = EventTermCfg(
    func=dr.site_quat,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", site_names=("right_camera",)),
      "roll_range": _RAYCAST_RIGHT_UPWARD_ROLL_RANGE_RAD,
      "pitch_range": _RAYCAST_CAMERA_ORIENT_RANGE_RAD,
      "yaw_range": _RAYCAST_CAMERA_ORIENT_RANGE_RAD,
    },
  )

  # Pose prior std values / 关节名正则匹配高斯惩罚分布方差
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    # Lower body.
    r".*hip_pitch.*": 0.3,
    r".*hip_roll.*": 0.15,
    r".*hip_yaw.*": 0.15,
    r".*knee.*": 0.35,
    r".*ankle_pitch.*": 0.25,
    r".*ankle_roll.*": 0.1,
    # Waist.
    r".*waist_yaw.*": 0.2,
    r".*waist_roll.*": 0.08,
    r".*waist_pitch.*": 0.1,
    # Arms.
    r".*shoulder_pitch.*": 0.15,
    r".*shoulder_roll.*": 0.15,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.15,
    r".*wrist.*": 0.3,
  }
  cfg.rewards["pose"].params["std_running"] = {
    # Lower body.
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.2,
    r".*hip_yaw.*": 0.2,
    r".*knee.*": 0.6,
    r".*ankle_pitch.*": 0.35,
    r".*ankle_roll.*": 0.15,
    # Waist.
    r".*waist_yaw.*": 0.3,
    r".*waist_roll.*": 0.08,
    r".*waist_pitch.*": 0.2,
    # Arms.
    r".*shoulder_pitch.*": 0.5,
    r".*shoulder_roll.*": 0.2,
    r".*shoulder_yaw.*": 0.15,
    r".*elbow.*": 0.35,
    r".*wrist.*": 0.3,
  }

  cfg.rewards["upright"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)

  for reward_name in ["foot_clearance", "foot_swing_height", "foot_slip"]:
    cfg.rewards[reward_name].params["asset_cfg"].site_names = site_names

  cfg.rewards["body_ang_vel"].weight = -0.05
  cfg.rewards["angular_momentum"].weight = -0.02
  cfg.rewards["air_time"].weight = 0.0

  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name},
  )

  # Body collision penalty / 躯干非足部异常碰撞惩罚
  cfg.rewards["body_collision"] = RewardTermCfg(
    func=mdp.body_collision_penalty,
    weight=-1.0,
    params={"sensor_name": body_collision_cfg.name},
  )

  # Feet collision penalty / 足端水平踢撞障碍物惩罚
  cfg.rewards["feet_collision"] = RewardTermCfg(
    func=mdp.feet_collision_penalty,
    weight=-0.5,
    params={"sensor_name": feet_collision_cfg.name},
  )

  # Create raycast observation as a separate observation group with 3-frame history.
  # 独立构建光线测距观测组（带 3 帧历史），由 ActorCriticRaycast 网络专门编码
  raycast_history_length = 3
  raycast_term = ObservationTermCfg(
    func=mdp.raycast_distances,
    params=_vl53l8cx_raycast_observation_params(raycast_cfg.name),
    history_length=raycast_history_length,
    flatten_history_dim=True,
  )

  cfg.observations["raycast"] = ObservationGroupCfg(
    terms={"raycast": raycast_term},
    concatenate_terms=True,
    enable_corruption=False,
  )

  raycast_left_term = ObservationTermCfg(
    func=mdp.raycast_distances,
    params=_vl53l8cx_raycast_observation_params(raycast_left_cfg.name),
    history_length=raycast_history_length,
    flatten_history_dim=True,
  )
  cfg.observations["raycast_left"] = ObservationGroupCfg(
    terms={"raycast_left": raycast_left_term},
    concatenate_terms=True,
    enable_corruption=False,
  )

  raycast_right_term = ObservationTermCfg(
    func=mdp.raycast_distances,
    params=_vl53l8cx_raycast_observation_params(raycast_right_cfg.name),
    history_length=raycast_history_length,
    flatten_history_dim=True,
  )
  cfg.observations["raycast_right"] = ObservationGroupCfg(
    terms={"raycast_right": raycast_right_term},
    concatenate_terms=True,
    enable_corruption=False,
  )

  # Apply play mode overrides / 可视化演示模式参数覆盖
  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = True
    cfg.events.pop("push_robot", None)
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def unitree_g1_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 flat terrain velocity configuration.

  创建 Unitree G1 平坦地面标准速度控制基准配置。
  """
  cfg = unitree_g1_rough_env_cfg(play=play)

  # Switch to flat terrain / 切换为单一大平面
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Disable terrain curriculum / 关闭地形难度课程
  assert cfg.curriculum is not None
  assert "terrain_levels" in cfg.curriculum
  del cfg.curriculum["terrain_levels"]

  if play:
    commands = cfg.commands
    assert commands is not None
    twist_cmd = commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-1.5, 2.0)
    twist_cmd.ranges.ang_vel_z = (-0.7, 0.7)

  return cfg


def unitree_g1_circular_goal_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 circular goal tracking on flat terrain.

  创建 Unitree G1 平地圆形目标追踪环境配置。

  This configuration uses a STABLE goal tracking approach:
  - Goal is at fixed radius from robot (circular goal)
  - Goal ANGLE is in WORLD frame (not robot frame)
  - Goal angle resamples smoothly every 3-8 seconds (like velocity commands)
  - Reward is based on angular velocity command (not direct heading error)
  算法机理与核心创新：
  传统基于离散航路点的目标追踪由于目标位置跳变容易引发强化学习价值震荡与策略偏航。
  本配置将目标定义在围绕机器人的固定半径圆周上（R=3.0m），目标世界偏航角每隔 3~8s 平滑重采样。
  追踪奖励基于由航向角误差转换出的期望角速度指令（Angular Velocity Command），
  提供与速度追踪完全等价的平滑策略梯度，实现无震荡、高平滑度的航向对准。
  """
  from mjlab.tasks.velocity.mdp.circular_goal_command import (
    CircularGoalTrackingCommandCfg,
  )

  cfg = unitree_g1_flat_env_cfg(play=play)

  # Replace velocity command with circular goal tracking command
  assert cfg.commands is not None
  cfg.commands = {
    "goal": CircularGoalTrackingCommandCfg(
      entity_name="robot",
      resampling_time_range=(3.0, 8.0),
      goal_radius=3.0,
      goal_angle_range=math.pi / 6,  # 初始阶段：前方 ±30°
      target_velocity=0.5,
      target_velocity_range=(0.0, 1.0),
      debug_vis=True,
    )
  }

  # Update observations for circular goal tracking.
  # Rebuild actor terms in deploy-compatible order:
  #   base_ang_vel → projected_gravity → goal_command → joint_pos → joint_vel
  #   → actions → ball_state
  # 重构 Actor 观测字典顺序，严格对齐 deploy.yaml 实机部署拼接规范
  policy_terms = cfg.observations["actor"].terms
  new_actor_terms = {
    "base_ang_vel": policy_terms["base_ang_vel"],
    "projected_gravity": policy_terms["projected_gravity"],
    "goal_command": ObservationTermCfg(
      func=mdp.circular_goal_command,
      params={"command_name": "goal"},
    ),
    "joint_pos": policy_terms["joint_pos"],
    "joint_vel": policy_terms["joint_vel"],
    "actions": policy_terms["actions"],
    "ball_state": ObservationTermCfg(
      func=mdp.ball_observation_placeholder,
      params={},
    ),
  }
  policy_terms.clear()
  policy_terms.update(new_actor_terms)

  # Rebuild critic terms in the same base order, keeping privileged extras at the end
  # 对齐 Critic 观测字典顺序
  critic_terms = cfg.observations["critic"].terms
  _base_keys = {
    "base_lin_vel",
    "base_ang_vel",
    "projected_gravity",
    "command",
    "joint_pos",
    "joint_vel",
    "actions",
    "terrain_heights",
  }
  privileged = {k: v for k, v in critic_terms.items() if k not in _base_keys}
  new_critic_terms = {
    "base_lin_vel": critic_terms["base_lin_vel"],
    "base_ang_vel": critic_terms["base_ang_vel"],
    "projected_gravity": critic_terms["projected_gravity"],
    "goal_command": ObservationTermCfg(
      func=mdp.circular_goal_command,
      params={"command_name": "goal"},
    ),
    "joint_pos": critic_terms["joint_pos"],
    "joint_vel": critic_terms["joint_vel"],
    "actions": critic_terms["actions"],
    "ball_state": ObservationTermCfg(
      func=mdp.ball_observation_placeholder,
      params={},
    ),
    "terrain_heights": critic_terms["terrain_heights"],
    **privileged,
  }
  critic_terms.clear()
  critic_terms.update(new_critic_terms)

  # Replace velocity tracking rewards with circular goal tracking rewards
  assert cfg.rewards is not None

  del cfg.rewards["track_linear_velocity"]
  del cfg.rewards["track_angular_velocity"]

  # 航向角速度指令追踪奖励
  cfg.rewards["track_ang_vel_cmd"] = RewardTermCfg(
    func=mdp.circular_goal_ang_vel_tracking,
    weight=1.3,
    params={
      "command_name": "goal",
      "std": math.sqrt(0.5),
      "heading_control_stiffness": 0.5,
      "max_ang_vel": 1.0,
    },
  )

  # 目标方向前向线速度追踪奖励
  cfg.rewards["track_goal_velocity"] = RewardTermCfg(
    func=mdp.circular_goal_tracking_velocity,
    weight=2.0,
    params={"command_name": "goal", "std": math.sqrt(0.25)},
  )

  # 垂直 Z 轴速度惩罚（保持垂直平稳）
  cfg.rewards["track_linear_velocity_z"] = RewardTermCfg(
    func=mdp.track_linear_velocity_z,
    weight=2.2,
    params={"std": math.sqrt(0.25)},
  )

  # 横滚与俯仰角速度惩罚
  cfg.rewards["track_ang_vel_xy"] = RewardTermCfg(
    func=mdp.track_angular_velocity_xy,
    weight=2.0,
    params={"std": math.sqrt(0.5)},
  )

  # 追踪性能监控度量（纯日志记录，权重为 0）
  cfg.rewards["velocity_tracking_log"] = RewardTermCfg(
    func=mdp.circular_goal_velocity_tracking_log,
    weight=0.0,
    params={"command_name": "goal"},
  )

  cfg.rewards["pose"] = RewardTermCfg(
    func=mdp.variable_posture,
    weight=1.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "command_name": "goal",
      "std_standing": {".*": 0.05},
      "std_walking": {
        r".*hip_pitch.*": 0.3,
        r".*hip_roll.*": 0.15,
        r".*hip_yaw.*": 0.15,
        r".*knee.*": 0.35,
        r".*ankle_pitch.*": 0.25,
        r".*ankle_roll.*": 0.1,
        r".*waist_yaw.*": 0.2,
        r".*waist_roll.*": 0.08,
        r".*waist_pitch.*": 0.1,
        r".*shoulder_pitch.*": 0.15,
        r".*shoulder_roll.*": 0.15,
        r".*shoulder_yaw.*": 0.1,
        r".*elbow.*": 0.15,
        r".*wrist.*": 0.3,
      },
      "std_running": {
        r".*hip_pitch.*": 0.5,
        r".*hip_roll.*": 0.2,
        r".*hip_yaw.*": 0.2,
        r".*knee.*": 0.6,
        r".*ankle_pitch.*": 0.35,
        r".*ankle_roll.*": 0.15,
        r".*waist_yaw.*": 0.3,
        r".*waist_roll.*": 0.08,
        r".*waist_pitch.*": 0.2,
        r".*shoulder_pitch.*": 0.5,
        r".*shoulder_roll.*": 0.2,
        r".*shoulder_yaw.*": 0.15,
        r".*elbow.*": 0.35,
        r".*wrist.*": 0.3,
      },
      "walking_threshold": 0.05,
      "running_threshold": 1.5,
    },
  )

  for reward_name in [
    "foot_clearance",
    "foot_swing_height",
    "foot_slip",
    "soft_landing",
  ]:
    if reward_name in cfg.rewards:
      reward_cfg = cfg.rewards[reward_name]
      if "command_name" in reward_cfg.params:
        reward_cfg.params["command_name"] = "goal"

  if "air_time" in cfg.rewards:
    cfg.rewards["air_time"].params["command_name"] = "goal"

  assert cfg.curriculum is not None

  if "command_vel" in cfg.curriculum:
    del cfg.curriculum["command_vel"]

  # 速度与航向角多阶段课程体系
  cfg.curriculum["goal_velocity"] = CurriculumTermCfg(
    func=mdp.circular_goal_velocity,
    params={
      "command_name": "goal",
      "velocity_stages": [
        {
          "step": 0,
          "target_velocity_range": (0.0, 1.0),
          "goal_angle_range": math.pi / 6,
        },
        {
          "step": 1750 * 24,
          "target_velocity_range": (0.0, 2.0),
          "goal_angle_range": math.pi / 3,
        },
        {
          "step": 3500 * 24,
          "target_velocity_range": (0.0, 3.0),
          "goal_angle_range": math.pi / 2,
        },
      ],
    },
  )

  cfg.curriculum["ang_vel_cmd_weight"] = CurriculumTermCfg(
    func=mdp.reward_weight,
    params={
      "reward_name": "track_ang_vel_cmd",
      "weight_stages": [
        {"step": 0, "weight": 1.3},
        {"step": 2500 * 24, "weight": 1.5},
        {"step": 3600 * 24, "weight": 1.8},
      ],
    },
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = True
    cfg.events.pop("push_robot", None)

    goal_cmd = cfg.commands["goal"]
    if isinstance(goal_cmd, CircularGoalTrackingCommandCfg):
      goal_cmd.target_velocity_range = (0.8, 3.0)
      goal_cmd.target_velocity = 1.5
      goal_cmd.goal_angle_range = math.pi / 2

    if mdp.is_keyboard_control_enabled():
      from mjlab.tasks.velocity.mdp.keyboard_command import (
        KeyboardCircularGoalTrackingCommandCfg,
      )

      cfg.commands["goal"] = KeyboardCircularGoalTrackingCommandCfg(
        entity_name="robot",
        resampling_time_range=(1e9, 1e9),
        goal_radius=3.0,
        max_velocity=2.0,
        default_velocity=0.5,
        angle_step_deg=15.0,
        smoothing_alpha=0.15,
        debug_vis=True,
      )
      cfg.commands["goal"].viz.z_offset = 0.3

      if cfg.curriculum is not None and "goal_velocity" in cfg.curriculum:
        del cfg.curriculum["goal_velocity"]

  return cfg


def unitree_g1_circular_goal_flat_h1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 circular goal tracking on flat terrain with single-frame raycast.

  创建基于单帧（h1）光线测距的平地圆形目标追踪环境。
  移除时序卷积滑窗，大幅降低策略网络前向延迟并满足边缘嵌入式部署算力要求。
  """
  cfg = unitree_g1_circular_goal_flat_env_cfg(play=play)

  # Update all raycast observations to use single frame (no history)
  for raycast_group_name in ("raycast", "raycast_left", "raycast_right"):
    rc_term = cfg.observations[raycast_group_name].terms[raycast_group_name]
    rc_term.history_length = 1
    rc_term.flatten_history_dim = True

  return cfg


def unitree_g1_circular_goal_flat_h1_stage1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Stage-1 variant with safety braking and light near-occlusion DR.

  运动底座第一阶段（Stage-1）配置：平地圆形目标追踪，集成主动安全速度包络与近场遮挡 DR。
  """
  cfg = unitree_g1_circular_goal_flat_h1_env_cfg(play=play)
  _enable_command_safety_envelope(cfg)
  if play:
    _cap_play_goal_max_speed(cfg, _CURRICULUM_V6_PLAY_MAX_SPEED_MPS)
  if not play:
    _enable_near_occlusion_dr(cfg)
    _enable_spike_dr(cfg)

  # Override curriculum: max speed 1.5, scaled to 4000-iteration budget
  assert cfg.curriculum is not None
  cfg.curriculum["goal_velocity"] = CurriculumTermCfg(
    func=mdp.circular_goal_velocity,
    params={
      "command_name": "goal",
      "velocity_stages": [
        {
          "step": 0,
          "target_velocity_range": (0.0, 1.0),
          "goal_angle_range": math.pi / 4,
        },
        {
          "step": 1500 * 24,
          "target_velocity_range": (0.0, 1.2),
          "goal_angle_range": math.pi / 3,
        },
        {
          "step": 3000 * 24,
          "target_velocity_range": (0.0, 1.5),
          "goal_angle_range": math.pi / 1.9,
        },
      ],
    },
  )
  cfg.curriculum["ang_vel_cmd_weight"] = CurriculumTermCfg(
    func=mdp.reward_weight,
    params={
      "reward_name": "track_ang_vel_cmd",
      "weight_stages": [
        {"step": 0, "weight": 1.3},
        {"step": 1500 * 24, "weight": 1.5},
        {"step": 3000 * 24, "weight": 1.8},
      ],
    },
  )

  _apply_g1_reward_body(cfg)

  return cfg


def unitree_g1_circular_goal_flat_g1rw_pure_h1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """CircularGoal-Flat with the pure Unitree-G1-Flat reward body.

  阶段 1 纯净奖励底座环境：采用 Unitree-G1-Flat 纯粹奖励结构（纯 1.0/1.0 追踪权重）。
  任务标识：``Mjlab-CircularGoal-Flat-G1Rw-Pure-v6``。

  Weight derivation from Unitree-G1-Flat velocity tracking:
  - ``track_linear_velocity`` (w=1.0) → ``track_goal_velocity`` (w=1.0)
  - ``track_angular_velocity`` (w=1.0) → ``track_ang_vel_cmd`` (w=1.0)
  - z-velocity and xy-angular-velocity penalties embedded in the originals
    are already covered by ``flat_orientation_l2`` (w=-5.0) and
    ``body_ang_vel`` (w=-0.05), so ``track_linear_velocity_z`` and
    ``track_ang_vel_xy`` are removed.
  """
  cfg = unitree_g1_circular_goal_flat_h1_stage1_env_cfg(play=play)

  assert cfg.rewards is not None

  # Align tracking weights to Unitree-G1-Flat (1.0 / 1.0)
  cfg.rewards["track_goal_velocity"].weight = 1.0
  cfg.rewards["track_ang_vel_cmd"].weight = 1.0

  # Remove stability terms already covered by G1 reward body
  cfg.rewards.pop("track_linear_velocity_z", None)
  cfg.rewards.pop("track_ang_vel_xy", None)
  cfg.rewards.pop("velocity_tracking_log", None)

  # Remove ang_vel_cmd_weight curriculum
  assert cfg.curriculum is not None
  cfg.curriculum.pop("ang_vel_cmd_weight", None)

  # Align thresholds
  cfg.rewards["pose"].params["walking_threshold"] = 0.1
  cfg.rewards["foot_clearance"].params["command_threshold"] = 0.1
  cfg.rewards["foot_slip"].params["command_threshold"] = 0.1
  cfg.rewards["soft_landing"].params["command_threshold"] = 0.1

  return cfg


def unitree_g1_wall_maze_h1_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 circular goal tracking with true maze terrain.

  创建基于真实迷宫地形的 Unitree G1 圆形目标追踪环境（单帧光线测距）。

  This configuration combines circular goal tracking with a proper maze:
  - LARGER boundary walls (60x60m terrain) / 60x60m 大尺度竞技场
  - True maze structure using recursive backtracking algorithm / DFS 递归回溯真迷宫
  - Connected corridors with wide passages (4m+) / 4m 宽敞通道
  - Multiple paths/loops for flexible robot navigation / 额外开槽形成环路
  - 7x7 maze grid providing sufficient complexity / 7x7 复杂网格拓扑
  - Central spawn area with cleared cells around it / 出生点安全清空区

  Curriculum stages based on training iterations / 基于训练迭代的迷宫难度阶段:
    - 0-2000 iterations: More open maze (many walls removed) / 0~2000 轮：开槽比例大，易于初期收敛
    - 2000+ iterations: Proper maze structure (fewer walls removed) / 2000+ 轮：增加墙体密度，形成典型迷宫
  """
  cfg = unitree_g1_circular_goal_flat_h1_env_cfg(play=play)

  # Increase contact buffer for wall-rich environment / 迷宫场景接触几何体增多，扩大碰撞缓存容量
  cfg.sim.nconmax = 128

  # Add true maze terrain / 挂载真迷宫地形生成器
  terrain_cfg = cfg.scene.terrain
  assert terrain_cfg is not None
  terrain_cfg.terrain_type = "generator"
  terrain_cfg.terrain_generator = _make_true_maze_generator_cfg(
    robot_height=_estimate_g1_height(),
    play=play,
    curriculum_step_threshold=2000,
  )

  if terrain_cfg.terrain_generator is not None:
    terrain_cfg.max_init_terrain_level = 0

  # Step-based terrain curriculum / 基于步数的地形课程递进
  assert cfg.curriculum is not None
  cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
    func=mdp.terrain_levels_by_step,
    params={
      "command_name": "goal",
      "level_stages": [
        {"step": 7000, "level": 0},
        {"step": 9000 * 24, "level": 1},
        {"step": 10000 * 24, "level": 2},
      ],
    },
  )

  if play:
    if terrain_cfg.terrain_generator is not None:
      terrain_cfg.terrain_generator.curriculum = False
      terrain_cfg.terrain_generator.num_cols = 4
      terrain_cfg.terrain_generator.border_width = 12.0
      terrain_cfg.terrain_generator.num_rows = 3

      wall_level_str = os.environ.get("WALL_LEVEL", "")
      if wall_level_str:
        try:
          wall_level = int(wall_level_str)
          wall_level = max(0, min(2, wall_level))
          terrain_cfg.terrain_generator.difficulty_range = (
            wall_level / 3.0,
            (wall_level + 1) / 3.0 - 0.01,
          )
        except ValueError:
          pass
      else:
        terrain_cfg.terrain_generator.difficulty_range = (0.3, 0.7)

    if mdp.is_keyboard_control_enabled():
      from mjlab.tasks.velocity.mdp.keyboard_command import (
        KeyboardCircularGoalTrackingCommandCfg,
      )

      cfg.commands["goal"] = KeyboardCircularGoalTrackingCommandCfg(
        entity_name="robot",
        resampling_time_range=(1e9, 1e9),
        goal_radius=3.0,
        max_velocity=2.0,
        default_velocity=0.5,
        angle_step_deg=15.0,
        smoothing_alpha=0.15,
        debug_vis=True,
      )
      cfg.commands["goal"].viz.z_offset = 0.3

      if cfg.curriculum is not None and "goal_velocity" in cfg.curriculum:
        del cfg.curriculum["goal_velocity"]

  return cfg


def unitree_g1_wall_maze_reachable_h1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 reachable goal tracking with short-corridor maze terrain.

  创建基于短走廊迷宫地形的可达目标追踪（Reachable Goal）环境配置。

  This configuration is designed for RA (Reach-Avoid) training with
  a maze that has SHORT CORRIDORS and MANY OPENINGS:
  - Goal is a FIXED position in world frame (not moving with robot)
  - Target distance = resample_interval * target_velocity
  - Robot walks towards the fixed goal, distance decreases
  - When robot reaches goal (distance < threshold), marked as success
  - Uses SHORT-CORRIDOR maze: proper maze structure but easier to navigate
  到达-避障（Reach-Avoid, RA）强化学习设定核心区别：
  - 目标点固定在世界坐标系中（而非跟随机器人移动）；
  - 机器人向目标迈进时，相对目标距离严格单调递减；
  - 机器人进入判定容差半径 (d < reach_threshold) 即触发成功并刷新下一目标；
  - 开启全局 A* 路径规划器作为教师信号，提供无碰撞中间航路点序列。
  """
  from mjlab.tasks.velocity.mdp.curriculums import (
    reachable_goal_velocity as reachable_goal_velocity_curriculum,
  )
  from mjlab.tasks.velocity.mdp.observations import (
    reachable_goal_command as reachable_goal_command_obs,
  )
  from mjlab.tasks.velocity.mdp.reachable_goal_command import (
    ReachableGoalCommandCfg,
  )

  cfg = unitree_g1_wall_maze_h1_env_cfg(play=play)

  terrain_cfg = cfg.scene.terrain
  assert terrain_cfg is not None
  terrain_cfg.terrain_type = "generator"
  terrain_cfg.terrain_generator = _make_short_corridor_maze_generator_cfg(
    robot_height=_estimate_g1_height(),
    play=play,
    curriculum_step_threshold=2000,
  )

  if terrain_cfg.terrain_generator is not None:
    terrain_cfg.max_init_terrain_level = 0

  # Replace CircularGoalTrackingCommand with ReachableGoalCommand + A* path planner
  # 挂载可达目标指令管理器，并启用 A* 离线栅格航路点教师规划
  assert cfg.commands is not None
  cfg.commands = {
    "goal": ReachableGoalCommandCfg(
      entity_name="robot",
      resampling_time_range=(4.0, 12.0),
      goal_angle_range=math.pi / 3,
      target_velocity=0.8,
      target_velocity_range=(0.5, 1.2),
      min_target_distance=3.0,
      initial_ring_radius=4.0,
      shrink_threshold=4.0,
      reach_threshold=0.6,
      debug_vis=True,
      path_planning=ReachableGoalCommandCfg.PathPlanningCfg(
        enabled=True,
        grid_resolution=0.5,
        robot_radius=0.4,
        waypoint_spacing=2.5,
        waypoint_reach_threshold=1.2,
        max_resample_time=30.0,
        alternative_search_range=math.pi / 2,
        alternative_candidates=16,
      ),
    )
  }

  policy_terms = cfg.observations["actor"].terms
  if "goal_command" in policy_terms:
    policy_terms["goal_command"] = ObservationTermCfg(
      func=reachable_goal_command_obs,
      params={"command_name": "goal"},
    )

  critic_terms = cfg.observations["critic"].terms
  if "goal_command" in critic_terms:
    critic_terms["goal_command"] = ObservationTermCfg(
      func=reachable_goal_command_obs,
      params={"command_name": "goal"},
    )

  assert cfg.rewards is not None

  if cfg.curriculum is not None:
    if "goal_velocity" in cfg.curriculum:
      del cfg.curriculum["goal_velocity"]

    cfg.curriculum["goal_velocity"] = CurriculumTermCfg(
      func=reachable_goal_velocity_curriculum,
      params={
        "command_name": "goal",
        "velocity_stages": [
          {
            "step": 0,
            "target_velocity_range": (0.5, 1.0),
            "goal_angle_range": math.pi / 6,
          },
          {
            "step": 500 * 24,
            "target_velocity_range": (0.5, 1.3),
            "goal_angle_range": math.pi / 4,
          },
          {
            "step": 1000 * 24,
            "target_velocity_range": (0.5, 1.5),
            "goal_angle_range": math.pi / 3,
          },
        ],
      },
    )

  if play:
    goal_cmd = cfg.commands["goal"]
    assert isinstance(goal_cmd, ReachableGoalCommandCfg)
    goal_cmd.target_velocity_range = (0.8, 3.0)
    goal_cmd.target_velocity = 1.0
    goal_cmd.goal_angle_range = math.pi / 3
    goal_cmd.resampling_time_range = (5.0, 10.0)

  return cfg


def unitree_g1_obstacle_mild_rough_reachable_nopp_h1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Mixed obstacles + mild rough terrain NoPP task (replaces Stage 3 + Stage 4).

  复合障碍物与轻度粗糙地面免规划器（NoPP: No Path Planning）端到端推理环境。

  Combines 70% obstacle tiles (thin pillars + irregular obstacles) with 30%
  mild heightfield-based rough terrain (difficulty ≤ 0.16). This prevents
  catastrophic forgetting by training on both terrain types simultaneously.
  设计特性：
  - 禁用 A* 中间航路点生成（No Path Planning），策略仅凭借本体感觉和激光测距自主决策绕障动作；
  - 70% 密集障碍物地块 + 30% 轻度起伏粗糙地面，提升鲁棒性。
  """
  from mjlab.tasks.velocity.mdp.curriculums import (
    reachable_goal_velocity as reachable_goal_velocity_curriculum,
  )
  from mjlab.tasks.velocity.mdp.reachable_goal_command import (
    ReachableGoalCommandCfg,
  )

  cfg = unitree_g1_wall_maze_reachable_h1_env_cfg(play=play)

  terrain_cfg = cfg.scene.terrain
  assert terrain_cfg is not None
  terrain_cfg.terrain_type = "generator"
  terrain_cfg.terrain_generator = _make_obstacle_with_mild_rough_generator_cfg(
    robot_height=_estimate_g1_height(),
    play=play,
  )

  if terrain_cfg.terrain_generator is not None:
    terrain_cfg.max_init_terrain_level = 0

  assert cfg.curriculum is not None
  cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
    func=mdp.terrain_levels_by_step,
    params={
      "command_name": "goal",
      "level_stages": [
        {"step": 10000 * 24, "level": 0},
        {"step": 11500 * 24, "level": 1},
        {"step": 12500 * 24, "level": 2},
      ],
    },
  )

  cfg.curriculum["goal_velocity"] = CurriculumTermCfg(
    func=reachable_goal_velocity_curriculum,
    params={
      "command_name": "goal",
      "velocity_stages": [
        {
          "step": 10000 * 24,
          "target_velocity_range": (0.0, 1.0),
          "goal_angle_range": math.pi / 4,
        },
        {
          "step": 11500 * 24,
          "target_velocity_range": (0.0, 1.5),
          "goal_angle_range": math.pi / 3,
        },
        {
          "step": 12500 * 24,
          "target_velocity_range": (0.0, 2.2),
          "goal_angle_range": math.pi / 1.85,
        },
      ],
    },
  )

  goal_cmd = cfg.commands["goal"]
  assert isinstance(goal_cmd, ReachableGoalCommandCfg)
  assert goal_cmd.path_planning is not None

  # NoPP: disable A* waypoints, rely on local sensing only
  # 彻底禁用 A* 航路点生成，纯粹依赖本地测距感知
  goal_cmd.path_planning.enabled = False
  goal_cmd.path_planning.waypoint_spacing = 30.0
  goal_cmd.path_planning.dynamic_resample_time = True
  goal_cmd.path_planning.resample_time_margin = 3.0

  goal_cmd.reach_resample_delay = 0.0
  goal_cmd.goal_angle_range = math.pi / 2
  goal_cmd.min_target_distance = 6.0
  goal_cmd.resampling_time_range = (8.0, 18.0)
  goal_cmd.initial_ring_radius = 6.0
  goal_cmd.shrink_threshold = 6.0

  if play and terrain_cfg.terrain_generator is not None:
    terrain_cfg.terrain_generator.curriculum = False
    terrain_cfg.terrain_generator.num_cols = 4
    terrain_cfg.terrain_generator.num_rows = 4
    terrain_cfg.terrain_generator.border_width = 12.0
    terrain_cfg.terrain_generator.difficulty_range = (0.0, 0.16)
    terrain_cfg.max_init_terrain_level = None

  if play and "randomize_terrain" in cfg.events:
    randomize_terrain_cfg = cfg.events.pop("randomize_terrain")
    cfg.events = {"randomize_terrain": randomize_terrain_cfg, **cfg.events}

  if play:
    goal_cmd.target_velocity_range = (0.0, 1.5)
    goal_cmd.target_velocity = 1.0

  return cfg


def unitree_g1_obstacle_mild_rough_reachable_nopp_h1_stage3_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Stage-3 variant with safety braking and light near-occlusion DR.

  复合地形 Stage-3 强化学习任务配置：集成指令级安全制动包络与传感器近场遮挡 DR。
  """
  from mjlab.tasks.velocity.mdp.curriculums import (
    reachable_goal_velocity as reachable_goal_velocity_curriculum,
  )

  cfg = unitree_g1_obstacle_mild_rough_reachable_nopp_h1_env_cfg(play=play)
  if play and mdp.is_keyboard_control_enabled():
    _enable_keyboard_circular_goal_play(cfg)
  if play and mdp.is_manual_obstacle_control_enabled():
    _enable_manual_play_obstacle(cfg)
  _enable_command_safety_envelope(cfg)
  if play:
    _cap_play_goal_max_speed(cfg, _CURRICULUM_V6_PLAY_MAX_SPEED_MPS)
  if not play:
    _enable_near_occlusion_dr(cfg)
    _enable_spike_dr(cfg)

  assert cfg.curriculum is not None
  cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
    func=mdp.terrain_levels_by_step,
    params={
      "command_name": "goal",
      "level_stages": [
        {"step": 8000 * 24, "level": 0},
        {"step": 9800 * 24, "level": 1},
        {"step": 12500 * 24, "level": 2},
      ],
    },
  )
  if not play:
    cfg.curriculum["goal_velocity"] = CurriculumTermCfg(
      func=reachable_goal_velocity_curriculum,
      params={
        "command_name": "goal",
        "velocity_stages": [
          {
            "step": 8000 * 24,
            "target_velocity_range": (0.0, 1.0),
            "goal_angle_range": math.pi / 4,
          },
          {
            "step": 9800 * 24,
            "target_velocity_range": (0.0, 1.2),
            "goal_angle_range": math.pi / 3,
          },
          {
            "step": 12500 * 24,
            "target_velocity_range": (0.0, 1.5),
            "goal_angle_range": math.pi / 1.9,
          },
        ],
      },
    )

  _apply_g1_reward_body(cfg)

  return cfg


def unitree_g1_obstacle_mild_rough_g1rw_astar_h1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Stage-3 A* with g1 reward body and wider terrain gaps.

  第三阶段 A* 教师引导复合地形避障环境：
  - 开启全局 A* 专家航路点规划；
  - 增大障碍物之间的安全净空 (min_gap = 0.8m)；
  - 抬升立柱高度，确保在光线投射传感器视场内清晰可辨。
  """
  from mjlab.tasks.velocity.mdp.reachable_goal_command import (
    ReachableGoalCommandCfg,
  )

  cfg = unitree_g1_obstacle_mild_rough_reachable_nopp_h1_stage3_env_cfg(play=play)

  goal_cmd = cfg.commands["goal"]
  if isinstance(goal_cmd, ReachableGoalCommandCfg):
    assert goal_cmd.path_planning is not None
    goal_cmd.path_planning.enabled = True
    goal_cmd.path_planning.waypoint_spacing = 2.5
    goal_cmd.path_planning.waypoint_reach_threshold = 1.2
    goal_cmd.path_planning.dynamic_resample_time = True
    goal_cmd.path_planning.resample_time_margin = 2.0

  if cfg.terminations is not None:
    cfg.terminations.pop("goal_sequence_complete", None)

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    sub_terrains = cfg.scene.terrain.terrain_generator.sub_terrains

    if "irregular_obstacle_field" in sub_terrains:
      obs_cfg = sub_terrains["irregular_obstacle_field"]
      assert isinstance(obs_cfg, ObstacleFieldTerrainCfg)
      obs_cfg.min_gap = 0.8
      obs_cfg.min_height_scale = 1.0

    if "thin_pillar_field" in sub_terrains:
      pillar_cfg = sub_terrains["thin_pillar_field"]
      assert isinstance(pillar_cfg, UniformPillarFieldTerrainCfg)
      pillar_cfg.min_pillar_spacing = 3.0
      _rh = pillar_cfg.robot_height
      _upper = max(2.0, _rh + 0.5)
      pillar_cfg.wall_height_range = (_rh, _upper)

  return cfg


def unitree_g1_obstacle_flat_g1rw_astar_h1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Flat-terrain obstacle avoidance with A* and G1 reward body.

  运动底座第二阶段（Stage 2）基准配置：平坦地面离散障碍物，由 A* 教师航路点引导。
  用于向底层运动网络引入障碍物绕行动作。
  """
  from mjlab.tasks.velocity.mdp.curriculums import (
    reachable_goal_velocity as reachable_goal_velocity_curriculum,
  )

  cfg = unitree_g1_obstacle_mild_rough_g1rw_astar_h1_env_cfg(play=play)

  terrain_cfg = cfg.scene.terrain
  assert terrain_cfg is not None
  terrain_cfg.terrain_generator = _make_obstacle_flat_generator_cfg(
    robot_height=_estimate_g1_height(),
    play=play,
  )

  if terrain_cfg.terrain_generator is not None:
    sub_terrains = terrain_cfg.terrain_generator.sub_terrains

    if "irregular_obstacle_field" in sub_terrains:
      obs_cfg = sub_terrains["irregular_obstacle_field"]
      assert isinstance(obs_cfg, ObstacleFieldTerrainCfg)
      obs_cfg.min_gap = 0.8
      obs_cfg.min_height_scale = 1.0

    if "thin_pillar_field" in sub_terrains:
      pillar_cfg = sub_terrains["thin_pillar_field"]
      assert isinstance(pillar_cfg, UniformPillarFieldTerrainCfg)
      pillar_cfg.min_pillar_spacing = 3.0
      _rh = pillar_cfg.robot_height
      _upper = max(2.0, _rh + 0.5)
      pillar_cfg.wall_height_range = (_rh, _upper)

  assert cfg.curriculum is not None
  cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
    func=mdp.terrain_levels_by_step,
    params={
      "command_name": "goal",
      "level_stages": [
        {"step": 4000 * 24, "level": 0},
        {"step": 6000 * 24, "level": 1},
        {"step": 8000 * 24, "level": 2},
      ],
    },
  )
  cfg.curriculum["goal_velocity"] = CurriculumTermCfg(
    func=reachable_goal_velocity_curriculum,
    params={
      "command_name": "goal",
      "velocity_stages": [
        {
          "step": 4000 * 24,
          "target_velocity_range": (0.0, 1.0),
          "goal_angle_range": math.pi / 4,
        },
        {
          "step": 6000 * 24,
          "target_velocity_range": (0.0, 1.3),
          "goal_angle_range": math.pi / 3,
        },
        {
          "step": 8000 * 24,
          "target_velocity_range": (0.0, 1.5),
          "goal_angle_range": math.pi / 1.9,
        },
      ],
    },
  )

  if play and terrain_cfg.terrain_generator is not None:
    terrain_cfg.terrain_generator.curriculum = False
    terrain_cfg.terrain_generator.num_cols = 4
    terrain_cfg.terrain_generator.num_rows = 4
    terrain_cfg.terrain_generator.border_width = 12.0
    terrain_cfg.max_init_terrain_level = None

  return cfg


def unitree_g1_obstacle_mild_rough_g1rw_pure_astar_h1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Obstacle + mild-rough terrain with A*, using G1Rw-Pure reward body.

  阶段 3 已注册任务：复合障碍物+轻度粗糙地面，A* 航路点监督，采用纯粹 G1Rw-Pure 奖励规范。
  任务标识：``Mjlab-ObstacleMildRough-AStar-G1Rw-Pure-v6``。
  """
  cfg = unitree_g1_obstacle_mild_rough_g1rw_astar_h1_env_cfg(play=play)
  _apply_g1rw_pure_reward_adjustments(cfg)
  return cfg


def unitree_g1_obstacle_flat_g1rw_pure_astar_h1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Flat-terrain obstacles with A*, using G1Rw-Pure reward body.

  阶段 2 已注册任务：平地障碍物，A* 全局航路点监督，采用纯粹 G1Rw-Pure 奖励规范。
  任务标识：``Mjlab-ObstacleFlat-AStar-G1Rw-Pure-v6``。
  """
  cfg = unitree_g1_obstacle_flat_g1rw_astar_h1_env_cfg(play=play)
  _apply_g1rw_pure_reward_adjustments(cfg)
  return cfg


def unitree_g1_mixed_scenario_reachable_h1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 config with MIXED SCENARIOS for diverse local planner training.

  宇树 G1 混合场景局部规划器训练环境配置 (v3 Mixed Scenario)：
  结合三类典型地形分布，消除单一避障场景带来的过拟合与偏航归纳偏置：
  - 40%：固定 8m 单堵墙 (SingleWall) —— 标准右侧绕障规避；
  - 30%：完全开阔空地 (OpenField) —— 纯目标导向快速直行，纠正"绕墙后持续偏航无法回正"的缺陷；
  - 30%：随机 2~8m 宽度单堵墙 (Random SingleWall) —— 提升对不同尺寸障碍物几何尺寸的泛化能力。

  关键特性与几何约束：
  1. 开阔地形与动态目标混合：在空旷区域雷达最小距离很大，动态融合因子 $\alpha \approx 1$，直接追踪远端主目标；
  2. 机器人初始朝向严格对齐世界坐标系 +Y 轴 ($\text{yaw} = \pi/2$)，消除随机朝向歧义；
  3. 出生点在横向 (X) 实施 $\pm 2.0\,\text{m}$、纵向 (Y) $\pm 0.5\,\text{m}$ 扰动，提升鲁棒性；
  4. 采用速度自适应航路点序列 (9 个 WP)，动态计算转弯半径 $R = \frac{v}{\omega}$ 对应的平滑过渡曲线。

  Usage:
    python -m mjlab.tasks.steering.train_local_planner --mode train \\
      --task Mjlab-StraightApproach-LowSpeed-G1-v6 \\
      --checkpoint <pretrained_policy> \\
      --num_envs 2048 --output_dir logs/steering \\
      --experiment_name mixed_scenario_v1
  """
  from mjlab.tasks.velocity.mdp.reachable_goal_command import (
    FixedSequentialGoalCommandCfg,
  )

  # 从平地圆形目标配置继承基础参数 / Start from circular goal flat h1 configuration
  cfg = unitree_g1_circular_goal_flat_h1_env_cfg(play=play)

  # 覆盖地形为 40/30/30 混合场景生成器 / Override terrain with mixed-scenario generator (40/30/30 split)
  terrain_cfg = cfg.scene.terrain
  assert terrain_cfg is not None
  terrain_cfg.terrain_type = "generator"
  terrain_cfg.terrain_generator = _make_mixed_scenario_generator_cfg(
    robot_height=_estimate_g1_height(),
    play=play,
  )

  # 混合场景无需地形难度课程 / No terrain curriculum for mixed scenario
  if terrain_cfg.terrain_generator is not None:
    terrain_cfg.max_init_terrain_level = None

  # 机器人初始朝向：严格面向 +Y 轴 (yaw = π/2)，消除方差以保证各场景前向基准一致
  # 出生点位置在地形单元内横向 ±2.0m、纵向 ±0.5m 均匀扰动
  _yaw = math.pi / 2.0
  if cfg.events is not None and "reset_base" in cfg.events:
    reset_base_cfg = cfg.events["reset_base"]
    if reset_base_cfg.params is not None and "pose_range" in reset_base_cfg.params:
      reset_base_cfg.params["pose_range"]["yaw"] = (_yaw, _yaw)  # Exactly π/2
      reset_base_cfg.params["pose_range"]["x"] = (-2.0, 2.0)  # ±2.0m lateral
      reset_base_cfg.params["pose_range"]["y"] = (-0.5, 0.5)  # ±0.5m fore/aft

  # 速度自适应绕障航路点配置 (FixedSequentialGoalCommand)
  # 采样不同前向速度时动态调用 _generate_speed_adapted_offsets() 生成转弯半径兼容轨迹
  # 包含 9 个航路点，WP7 与 WP8 作为关键目标 (Key Goals)，并在重置时注入空间噪声
  assert cfg.commands is not None
  cfg.commands = {
    "goal": FixedSequentialGoalCommandCfg(
      entity_name="robot",
      resampling_time_range=(30.0, 30.0),  # fallback; overridden by dynamic_timeout
      goal_offsets=[
        # v=0.8 m/s 默认右侧绕障基准回退轨迹 (障碍物墙面前方 6m 处)
        (0.0, 2.0),  # WP0: 直线逼近 / straight approach
        (2.0, 3.5),  # WP1: 开始向右弧形偏转 / start rightward arc
        (4.5, 5.5),  # WP2: 接近墙体右侧边缘 / near wall's right edge
        (5.4, 6.0),  # WP3: 越过墙体同一纵向水平 / at wall level
        (5.4, 7.0),  # WP4: 刚刚绕过墙体后方 / just past wall
        (3.5, 9.0),  # WP5: 开始向中央回正 / beginning return arc
        (1.0, 11.0),  # WP6: 接近中央中轴线 / returning toward centre
        (0.0, 12.5),  # WP7 (Key Goal 1): 墙体后方中轴线，越过墙面 6.5m 处
        (0.0, 15.0),  # WP8 (Key Goal 2): 最终远端目标点 / final goal
      ],
      # 航路点位置高斯噪声扰动 (WP7, WP8 增加角度多样性)
      goal_offset_noise=[
        (0.0, 0.0),  # WP0
        (0.5, 0.3),  # WP1
        (0.3, 0.3),  # WP2
        (0.3, 0.2),  # WP3
        (0.3, 0.2),  # WP4
        (0.5, 0.4),  # WP5
        (0.5, 0.4),  # WP6
        (1.0, 0.5),  # WP7 (Key Goal 1)
        (1.0, 0.5),  # WP8 (Key Goal 2)
      ],
      key_goal_indices=[7, 8],
      target_velocity=0.8,
      target_velocity_range=(0.2, 3.0),
      near_zero_probability=0.1,
      near_zero_velocity_range=(0.0, 0.1),
      near_zero_duration_range=(0.5, 1.0),
      dynamic_timeout_by_velocity=True,
      timeout_margin_s=10.0,
      timeout_speed_floor=0.2,
      timeout_min_s=20.0,
      timeout_max_s=120.0,
      reach_threshold=1.0,
      # 中间航路点到达容差扩大为 1.2m，避免高速大转弯半径下原地打转
      intermediate_reach_threshold=1.2,
      mirror_x_probability=0.5,  # 50% 镜像为左侧绕行，保持双向对称训练
      # 障碍物安全净空距离扩展为 2.0m，确保航路点不切入墙体内部
      min_obstacle_clearance=2.0,
      # 启用速度自适应航路点生成
      velocity_adaptive_offsets=True,
      max_angular_velocity=1.0,
      robot_distance_from_wall=6.0,
      default_wall_half_width=4.0,
      max_heading_change=math.pi / 1.9,
      debug_vis=True,
    )
  }

  # 注册固定序列目标观测项 / Update observations for fixed sequential goal tracking
  from mjlab.tasks.velocity.mdp.observations import (
    fixed_sequential_goal_command as fixed_goal_command_obs,
  )

  policy_terms = cfg.observations["actor"].terms
  if "goal_command" in policy_terms:
    policy_terms["goal_command"] = ObservationTermCfg(
      func=fixed_goal_command_obs,
      params={"command_name": "goal"},
    )

  critic_terms = cfg.observations["critic"].terms
  if "goal_command" in critic_terms:
    critic_terms["goal_command"] = ObservationTermCfg(
      func=fixed_goal_command_obs,
      params={"command_name": "goal"},
    )

  # 注册固定序列目标达成终止条件 / Add termination condition
  from mjlab.managers.termination_manager import TerminationTermCfg
  from mjlab.tasks.velocity.mdp.terminations import fixed_sequence_complete

  if cfg.terminations is None:
    cfg.terminations = {}
  cfg.terminations["goal_sequence_complete"] = TerminationTermCfg(
    func=fixed_sequence_complete,
    params={"command_name": "goal"},
  )

  # 最大回话时长上限 / Must not be lower than dynamic timeout upper bound
  cfg.episode_length_s = 90.0

  # 扩展碰撞接触点缓存，容纳 10 个地形单元多面几何碰撞体 / Increase contact buffer for multi-cell terrain
  cfg.sim.nconmax = 128

  # 事件执行顺序修正：确保地形单元重置在机器人重置之前执行，防止原点不同步
  if "randomize_terrain" in cfg.events:
    _rt_cfg = cfg.events.pop("randomize_terrain")
    cfg.events = {"randomize_terrain": _rt_cfg, **cfg.events}

  # 移除课程项 / Remove terrain curriculum
  if cfg.curriculum is not None:
    if "terrain_levels" in cfg.curriculum:
      del cfg.curriculum["terrain_levels"]
    if "goal_velocity" in cfg.curriculum:
      del cfg.curriculum["goal_velocity"]

  return cfg


def _make_indoor_mixed_scenario_generator_cfg(
  robot_height: float, play: bool
) -> TerrainGeneratorCfg:
  """Create terrain generator for indoor mixed-scenario training (v5).

  构建室内混合场景地形生成器配置 (v5)：
  包含 5 种室内场景单元，提升局部规划网络在复杂室内环境下的鲁棒性：
  - 25%：固定 6m 中心墙室内房间 (IndoorRoomTerrainCfg) + 外周墙体与桌椅家具；
  - 20%：随机 2~6m 宽度中心墙室内房间 + 家具；
  - 20%：传统单堵墙 (SingleWallTerrainCfg，无外周墙体，保证与 v3 训练兼容)；
  - 20%：开阔空地 (OpenFieldTerrainCfg，纯航向巡航)；
  - 15%：悬空中心墙室内房间 (底部悬空 20~45cm，测试低矮空间感知与遮挡特性)。

  地形网格：5 行 × 2 列 = 10 个 30×30m 单元；
  安全室内速度区间：0.2 ~ 1.5 m/s (对应转弯半径 $R \in [0.2, 1.5]\,\text{m}$)。
  """
  return TerrainGeneratorCfg(
    size=(30.0, 30.0),
    border_width=2.0,
    num_rows=5,
    num_cols=2,
    curriculum=False,
    sub_terrains={
      # 25%: 室内房间，包含固定 6m 宽中心障碍墙 / Indoor room with fixed 6m centre obstacle wall
      "indoor_fixed_wall": IndoorRoomTerrainCfg(
        proportion=0.25,
        robot_height=robot_height,
        center_wall_width=6.0,
        center_wall_height=max(2.0, robot_height + 0.5),
        center_wall_thickness=0.2,
        robot_distance_from_wall=5.0,
        room_width_range=(14, 16),
        room_length_range=(14, 16),
        num_furniture_range=(4, 8),
        furniture_clear_zone_x_half=3.0,
      ),
      # 20%: 室内房间，中心墙宽度 2~6m 随机分布以增强泛化能力
      "indoor_random_wall": IndoorRoomTerrainCfg(
        proportion=0.20,
        robot_height=robot_height,
        center_wall_width=4.0,  # fallback; overridden by range
        center_wall_width_range=(2.0, 6.0),
        center_wall_height=max(2.0, robot_height + 0.5),
        center_wall_thickness=0.2,
        robot_distance_from_wall=5.0,
        room_width_range=(14, 16),
        room_length_range=(14, 16),
        num_furniture_range=(4, 8),
        furniture_clear_zone_x_half=3.0,
      ),
      # 20%: 经典单面墙（无外周房间墙体，保持与 v3 训练连续性）
      "single_wall": SingleWallTerrainCfg(
        proportion=0.20,
        robot_height=robot_height,
        wall_height=max(2.0, robot_height + 0.5),
        wall_thickness=0.2,
        wall_width=8.0,
        robot_distance_from_wall=5.0,
      ),
      # 20%: 完全开阔地面，无任何障碍物，专注于高速稳定向目标导航
      "open_field": OpenFieldTerrainCfg(
        proportion=0.20,
        robot_height=robot_height,
        robot_distance_from_wall=5.0,
      ),
      # 15%: 底部悬空墙体室内房间（下边缘悬空 20~45cm，考核雷达低矮漏测与多层光线辨识）
      "indoor_suspended_wall": IndoorRoomTerrainCfg(
        proportion=0.15,
        robot_height=robot_height,
        center_wall_width=6.0,
        center_wall_height=max(2.0, robot_height + 0.5),
        center_wall_thickness=0.2,
        center_wall_bottom_gap_range=(0.20, 0.45),
        robot_distance_from_wall=5.0,
        room_width_range=(14, 16),
        room_length_range=(14, 16),
        num_furniture_range=(4, 8),
        furniture_clear_zone_x_half=3.0,
      ),
    },
    difficulty_range=(0.0, 1.0),
    add_lights=True,
  )


def unitree_g1_indoor_mixed_scenario_reachable_h1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 indoor mixed-scenario config for local planner training (v5).

  宇树 G1 室内混合场景局部规划器强化学习环境 (v5)：
  在 v3 混合场景基础上引入真实室内约束：
  - 房间外周边界墙 (14~16m 宽) 与周边随机家具；
  - 雷达传感器在全方位接收逼真的室内回波反射点云，大幅缩小 Sim2Real 差距；
  - 航向最大速度压缩为 0.2 ~ 1.5 m/s，适应室内狭窄通道安全操作；
  - 包含速度自适应转弯弧线生成机制。

  Usage:
    python -m mjlab.tasks.steering.train_local_planner --mode train \\
      --task Mjlab-IndoorStraightApproach-G1-v6 \\
      --checkpoint <pretrained_policy> \\
      --num_envs 1024 --output_dir logs/steering \\
      --experiment_name indoor_v5
  """
  from mjlab.tasks.velocity.mdp.reachable_goal_command import (
    FixedSequentialGoalCommandCfg,
  )

  # 基于 v3 混合场景继承观测、奖励与终止准则
  cfg = unitree_g1_mixed_scenario_reachable_h1_env_cfg(play=play)

  # 替换地形生成器为室内混合地形生成器
  terrain_cfg = cfg.scene.terrain
  assert terrain_cfg is not None
  terrain_cfg.terrain_generator = _make_indoor_mixed_scenario_generator_cfg(
    robot_height=_estimate_g1_height(),
    play=play,
  )

  # 配置目标航路点命令：适应 5.0m 墙前距离与 14~16m 房间净宽
  assert cfg.commands is not None
  cfg.commands["goal"] = FixedSequentialGoalCommandCfg(
    entity_name="robot",
    resampling_time_range=(30.0, 30.0),  # fallback; overridden by dynamic_timeout
    goal_offsets=[
      # 默认右侧室内避障航路点基准回退 (v=0.8 m/s, 距离墙面 5m, 墙半宽 3m)
      (0.0, 1.6),  # WP0: 直线逼近 / straight approach
      (1.5, 3.1),  # WP1: 右转偏航 / veering right
      (3.5, 4.4),  # WP2: 贴近墙体边缘 / near wall edge
      (3.8, 5.0),  # WP3: 墙体水平面 / at wall level
      (3.8, 5.8),  # WP4: 越过墙体 / just past wall
      (2.5, 7.5),  # WP5: 向中轴线回转 / returning toward centre
      (0.5, 9.0),  # WP6: 接近居中位置 / nearly centred
      (0.0, 10.0),  # WP7 (Key Goal 1): 墙后主目标 1
      (0.0, 12.5),  # WP8 (Key Goal 2): 最终主目标 2
    ],
    goal_offset_noise=[
      (0.0, 0.0),  # WP0
      (0.3, 0.2),  # WP1
      (0.3, 0.2),  # WP2
      (0.2, 0.2),  # WP3
      (0.2, 0.2),  # WP4
      (0.4, 0.3),  # WP5
      (0.4, 0.3),  # WP6
      (0.8, 0.5),  # WP7 (Key Goal 1)
      (0.8, 0.5),  # WP8 (Key Goal 2)
    ],
    key_goal_indices=[7, 8],
    target_velocity=0.8,
    target_velocity_range=(0.2, 1.5),  # 室内安全最高限速 1.5 m/s
    near_zero_probability=0.1,
    near_zero_velocity_range=(0.0, 0.1),
    near_zero_duration_range=(0.5, 1.0),
    dynamic_timeout_by_velocity=True,
    timeout_margin_s=10.0,
    timeout_speed_floor=0.2,
    timeout_min_s=20.0,
    timeout_max_s=120.0,
    reach_threshold=1.0,
    intermediate_reach_threshold=1.0,
    mirror_x_probability=0.5,
    min_obstacle_clearance=1.5,  # 紧凑室内安全净空
    velocity_adaptive_offsets=True,
    max_angular_velocity=1.0,
    robot_distance_from_wall=5.0,
    default_wall_half_width=3.0,
    max_heading_change=math.pi / 1.9,
    debug_vis=True,
  )

  # 回话长度：测试模式无限长，训练模式动态上限 120s
  cfg.episode_length_s = 1e10 if play else 120.0

  # 室内多家具接触点数量大幅增加，扩展接触缓存为 256
  cfg.sim.nconmax = 256

  # 缩减初始出生位置横向扰动范围 (±1.0m)，防止过大偏移撞向房间侧壁
  if cfg.events is not None and "reset_base" in cfg.events:
    reset_base_cfg = cfg.events["reset_base"]
    if reset_base_cfg.params is not None and "pose_range" in reset_base_cfg.params:
      reset_base_cfg.params["pose_range"]["x"] = (-1.0, 1.0)  # ±1.0m indoor

  return cfg


def unitree_g1_indoor_straight_approach_reachable_h1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Indoor straight-approach local planner training config (v5, 0.5–1.2 m/s).

  室内因果式直线逼近局部规划器训练配置 (v5, 速度区间 0.5~1.2 m/s)：
  将平滑贝塞尔曲线替换为严格因果直线逼近避障航路点序列：
  - 直线向前冲向中心障碍墙，逼近至临界转向距离 $d_{turn} = 2.4\,\text{m}$；
  - 触发 $\ge 90^\circ$ 紧急大角度机动转向，横向漂移建立 $d_{safe}=1.2\,\text{m}$ 侧向安全净空；
  - 沿墙体边缘巡航通过拐角，绕过后平滑切入后方主目标点；
  - 运动学与动力学临界约束：
    $$d_{turn} = \frac{v_{max}}{\omega_{max}} + d_{safe} = \frac{1.2\,\text{m/s}}{1.0\,\text{rad/s}} + 1.2\,\text{m} = 2.4\,\text{m}$$

  Usage:
    python -m mjlab.tasks.steering.train_local_planner --mode train \\
      --task Mjlab-IndoorStraightApproach-G1-v6 \\
      --checkpoint <pretrained_policy> \\
      --num_envs 1024 --output_dir logs/steering \\
      --experiment_name indoor_straight_approach_v5
  """
  from mjlab.tasks.velocity.mdp.reachable_goal_command import (
    FixedSequentialGoalCommandCfg,
  )

  # 继承室内地形、nconmax=256 与基础奖励/事件配置
  cfg = unitree_g1_indoor_mixed_scenario_reachable_h1_env_cfg(play=play)

  # 替换为因果直线逼近航路点序列
  # 基准参数 (v=0.8, dist_from_wall=5, wall_hw=3, d_turn=2.4, d_safe=1.2):
  #   turn_y = 5 - 2.4 = 2.6 | R = 0.8 -> turn_end = (0.8, 3.4)
  #   drift_x = 1.2 -> along_wall_y = 5 - 1.2 = 3.8
  #   corner_clearance = 1.7, corner_x = 4.7
  assert cfg.commands is not None
  cfg.commands["goal"] = FixedSequentialGoalCommandCfg(
    entity_name="robot",
    resampling_time_range=(30.0, 30.0),  # fallback; overridden by dynamic_timeout
    goal_offsets=[
      # 直线逼近回退路径 (v=0.8 m/s)
      (0.0, 1.3),  # WP0: 逼近中点 (turn_y / 2 = 1.3)
      (0.0, 2.6),  # WP1: 转向触发点 (wall_y - d_turn = 2.6) —— 严禁噪声
      (0.8, 3.4),  # WP2: 完成转角机动 (R lateral)
      (2.2, 3.8),  # WP3: 沿墙体横向滑行 (距离墙面 1.2m 安全净空)
      (3.0, 3.8),  # WP4: 逼近墙体侧边角点 (1.2m clearance)
      (4.7, 5.0),  # WP5: 拐角绕越 (wall_edge + corner_clearance=1.7, wall_y)
      (4.7, 6.2),  # WP6: 越过墙体后方 (corner_x, wall_y + d_safe)
      (0.0, 8.0),  # WP7 (Key Goal 1): 墙后关键主目标 1
      (0.0, 10.5),  # WP8 (Key Goal 2): 最终主目标 2
    ],
    goal_offset_noise=[
      (0.0, 0.0),  # WP0
      (0.0, 0.0),  # WP1 — 转向触发临界点保持绝对确定，防止早转或晚转
      (0.2, 0.2),  # WP2
      (0.3, 0.2),  # WP3
      (0.3, 0.2),  # WP4
      (0.3, 0.3),  # WP5
      (0.3, 0.3),  # WP6
      (0.8, 0.5),  # WP7 (Key Goal 1)
      (0.8, 0.5),  # WP8 (Key Goal 2)
    ],
    key_goal_indices=[7, 8],
    target_velocity=0.8,
    target_velocity_range=(0.5, 1.2),  # 提升最低速度底限为 0.5 m/s，最高 1.2 m/s
    near_zero_probability=0.0,
    near_zero_velocity_range=(0.0, 0.1),
    near_zero_duration_range=(0.5, 1.0),
    dynamic_timeout_by_velocity=True,
    timeout_margin_s=10.0,
    timeout_speed_floor=0.5,
    timeout_min_s=20.0,
    timeout_max_s=120.0,
    reach_threshold=1.0,
    intermediate_reach_threshold=0.85,  # 必须小于 d_safe (1.2m)，防止误跳越航路点
    mirror_x_probability=0.5,
    min_obstacle_clearance=1.2,  # d_safe = 1.2m
    velocity_adaptive_offsets=True,
    max_angular_velocity=1.0,
    robot_distance_from_wall=5.0,
    default_wall_half_width=3.0,
    max_heading_change=math.pi / 1.9,
    straight_approach=True,  # 启用直线逼近因果规避序列
    turn_threshold=2.4,  # d_turn = v_max/ω + d_safe = 1.2 + 1.2 = 2.4m
    debug_vis=True,
  )

  # 回话时长
  cfg.episode_length_s = 1e10 if play else 120.0

  # 直线逼近局部规划器训练禁用关节初值扰动，确保初始步态平稳起步
  if cfg.events is not None:
    cfg.events.pop("reset_robot_joints", None)

  if play:
    cfg.episode_length_s = 1e10

  return cfg


def unitree_g1_indoor_straight_approach_reachable_h1_stage4_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Stage-4 variant with near-field raycast occlusion domain randomization
  and time-to-stop safety velocity envelope.

  阶段 4 (Stage-4) 室内直线逼近配置：
  - 注入近场雷达遮挡与尖峰感知域随机化 (Domain Randomization)；
  - 引入基于刹车制动时间的安全速度控制包络 (Safety Velocity Envelope)；
  - 注入 G1 纯化步态奖励体系。
  """
  from mjlab.tasks.velocity.mdp.reachable_goal_command import (
    FixedSequentialGoalCommandCfg,
    ReachableGoalCommandCfg,
  )

  cfg = unitree_g1_indoor_straight_approach_reachable_h1_env_cfg(play=play)
  if not play:
    _enable_near_occlusion_dr(cfg)
    _enable_spike_dr(cfg)

  assert cfg.commands is not None
  goal_cmd = cfg.commands["goal"]
  assert isinstance(goal_cmd, FixedSequentialGoalCommandCfg)
  goal_cmd.safety_velocity_envelope = ReachableGoalCommandCfg.SafetyVelocityEnvelopeCfg(
    enabled=True,
    forward_sensor_name="raycast",
    left_sensor_name="raycast_left",
    right_sensor_name="raycast_right",
    skip_ground_cols=3,
    safety_margin_m=0.25,
    reaction_time_s=0.15,
    braking_time_s=0.8,
    stop_velocity_epsilon=0.15,
    side_point_forward_offset_m=0.35,
    hard_stop_distance_m=0.40,
    blocked_turn_scale=0.0,
  )

  if play:
    _cap_play_goal_max_speed(cfg, 1.2)

  _apply_g1_reward_body(cfg)

  return cfg


def unitree_g1_indoor_straight_approach_reachable_nopp_h1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Indoor straight-approach local planner testing config (v5, NO path planning).

  室内直线逼近局部规划网络评估配置 (无全局/局部中间路径规划引导，No Path Planning)：
  采用与训练一致的复杂室内地形与家具分布，仅给定两处远端主目标点 (8.0m 与 10.5m)。
  机器人完全依靠神经网络基于 VL53L8CX 测距点云做出避障转向与路径恢复决策。

  Usage:
    python -m mjlab.tasks.steering.train_local_planner --mode test \\
      --task Mjlab-IndoorStraightApproach-NoPP-G1-v6 \\
      --checkpoint <pretrained_policy> \\
      --local_planner_checkpoint logs/steering/local_planner_indoor_straight_approach_v5.pt \\
      --num_envs 1 --viewer native
  """
  from mjlab.tasks.velocity.mdp.reachable_goal_command import (
    FixedSequentialGoalCommandCfg,
    ReachableGoalCommandCfg,
  )

  cfg = unitree_g1_indoor_straight_approach_reachable_h1_env_cfg(play=play)

  assert cfg.commands is not None
  cfg.commands["goal"] = FixedSequentialGoalCommandCfg(
    entity_name="robot",
    resampling_time_range=(60.0, 60.0),
    goal_offsets=[
      (0.0, 8.0),  # Key Goal 1: 对应训练阶段 WP7 (墙后 3m 处)
      (0.0, 10.5),  # Key Goal 2: 对应训练阶段 WP8 最终目标
    ],
    key_goal_indices=[0, 1],
    target_velocity=0.8,
    target_velocity_range=(0.5, 1.2),
    dynamic_timeout_by_velocity=True,
    timeout_margin_s=50.0,
    timeout_speed_floor=0.5,
    timeout_min_s=45.0,
    timeout_max_s=300.0,
    reach_threshold=1.0,
    debug_vis=True,
    safety_velocity_envelope=ReachableGoalCommandCfg.SafetyVelocityEnvelopeCfg(
      enabled=True,
      forward_sensor_name="raycast",
      left_sensor_name="raycast_left",
      right_sensor_name="raycast_right",
      skip_ground_cols=3,
      safety_margin_m=0.25,
      reaction_time_s=0.15,
      braking_time_s=0.8,
      stop_velocity_epsilon=0.15,
      side_point_forward_offset_m=0.35,
      hard_stop_distance_m=0.40,
      blocked_turn_scale=0.0,
    ),
  )

  cfg.episode_length_s = 1e10 if play else 300.0

  _apply_g1_reward_body(cfg)

  return cfg


# ==============================================================================
# 低速直线逼近 (Low-Speed Straight-Approach, v3)
# 在 v_max=1.2 m/s 下训练局部规划网络因果直线逼近避障逻辑。
# 最高速度下的转弯半径 R = v_max/ω_max = 1.2m，设定安全净空 d_safe = 1.2m，
# 得到临界转向触发距离 d_turn = 1.2 + 1.2 = 2.4m。
# 在 d_turn=2.4m 处：alpha = sigmoid((2.4 - 3.5)*10) ≈ 0.0 (完全进入局部避障模式)。
# 采用与 MixedScenario-v3 相同的经典地形 (8m / 2-8m 墙面 + 30% 开阔空地)。
# 近距离切入产生极其强烈的测距雷达反向反馈信号，大幅强化避障感知能力。
# ==============================================================================
def unitree_g1_straight_approach_low_speed_reachable_h1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Low-speed (0.5–1.2 m/s) straight-approach local planner training config.

  低速 (0.5~1.2 m/s) 直线逼近局部规划器训练配置 (v3 地形)：
  采用混合场景地形 (8m 固定墙体、2~8m 随机墙体、30% 开阔地面，30×30m 单元)。
  在最高速度 $v_{max}=1.2\,\text{m/s}$ 时，机器人转弯半径为 $R=1.2\,\text{m}$，
  要求转向逼近距离为 $d_{turn} = 2.4\,\text{m}$，侧向安全净空为 $d_{safe}=1.2\,\text{m}$。

  机器人在距离障碍物墙体仅 2.4m 时才发生急剧转弯机动并建立侧向避障通道。
  速度下限设为 0.5 m/s，杜绝极低速下的退化解。
  """
  from mjlab.tasks.velocity.mdp.reachable_goal_command import (
    FixedSequentialGoalCommandCfg,
  )

  # 继承 MixedScenario-v3 的所有地形与系统设置
  cfg = unitree_g1_mixed_scenario_reachable_h1_env_cfg(play=play)

  # 仅覆盖目标命令为直线逼近因果规避航路点
  # 回退 9 个航路点 (针对 v=0.8, d_turn=2.4, d_safe=1.2, wall_y=6, wall_hw=4 计算):
  #   turn_y = 3.6, R = 0.8, turn_end = (0.8, 4.4) -> (1.2, 4.8), along_wall_y = 4.8
  #   corner_clearance = 1.7, corner = (5.7, 6.0), past = (5.7, 7.2)
  #   key1_y = 9.0, key2_y = 11.5
  assert cfg.commands is not None
  cfg.commands["goal"] = FixedSequentialGoalCommandCfg(
    entity_name="robot",
    resampling_time_range=(30.0, 30.0),
    goal_offsets=[
      (0.0, 1.8),  # WP0: 逼近中点 (turn_y / 2 = 1.8)
      (0.0, 3.6),  # WP1: 转向触发点 (wall_y - d_turn = 3.6)
      (0.8, 4.4),  # WP2: 转向末端 (R, turn_y + R)
      (2.6, 4.8),  # WP3: 沿墙体中部 (距长边墙面 1.2m 净空)
      (4.0, 4.8),  # WP4: 墙体边缘 (距长边墙面 1.2m 净空)
      (5.7, 6.0),  # WP5: 拐角绕越 (侧向边缘外扩 d_safe * 1.4)
      (5.7, 7.2),  # WP6: 越过墙体后方 (corner_x, wall_y + d_safe)
      (0.0, 9.0),  # WP7 (Key Goal 1): 墙后主目标 1 (wall_y + max(3, R*2) = 9.0)
      (0.0, 11.5),  # WP8 (Key Goal 2): 最终主目标 2 (key1 + max(2.5, R*1.5) = 11.5)
    ],
    goal_offset_noise=[
      (0.0, 0.0),  # WP0
      (0.0, 0.0),  # WP1 (转向触发点保持无噪声，确保触发位置恒定)
      (0.2, 0.2),  # WP2
      (0.3, 0.2),  # WP3
      (0.3, 0.2),  # WP4
      (0.3, 0.3),  # WP5 (corner)
      (0.3, 0.3),  # WP6 (past wall)
      (1.0, 0.5),  # WP7 (Key Goal 1)
      (1.0, 0.5),  # WP8 (Key Goal 2)
    ],
    key_goal_indices=[7, 8],
    target_velocity=0.8,
    target_velocity_range=(0.5, 1.2),  # 提升最低速度阈值；最高 1.2 m/s
    near_zero_probability=0.0,
    near_zero_velocity_range=(0.0, 0.1),
    near_zero_duration_range=(0.5, 1.0),
    dynamic_timeout_by_velocity=True,
    timeout_margin_s=10.0,
    timeout_speed_floor=0.5,
    timeout_min_s=20.0,
    timeout_max_s=120.0,
    reach_threshold=1.0,
    intermediate_reach_threshold=0.73,  # 小于 d_safe (1.2m)
    mirror_x_probability=0.5,
    min_obstacle_clearance=1.2,  # d_safe = 1.2m
    velocity_adaptive_offsets=True,
    max_angular_velocity=1.0,
    robot_distance_from_wall=6.0,
    default_wall_half_width=4.0,  # 8m 墙体
    max_heading_change=math.pi / 1.9,
    straight_approach=True,  # 直线逼近生成机制
    turn_threshold=2.4,  # d_turn = 2.4m
    debug_vis=True,
  )

  # 禁用初始关节姿态随机化
  if cfg.events is not None:
    cfg.events.pop("reset_robot_joints", None)

  if play:
    cfg.episode_length_s = 1e10

  return cfg


def unitree_g1_straight_approach_low_speed_reachable_h1_stage4_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Stage-4 variant with near-field raycast occlusion domain randomization
  and time-to-stop safety velocity envelope.

  阶段 4 (Stage-4) 低速直线逼近环境配置：
  集成近场遮挡与测距噪声域随机化，并配置基于前向/侧向雷达的安全速度包络防护层。
  """
  from mjlab.tasks.velocity.mdp.reachable_goal_command import (
    FixedSequentialGoalCommandCfg,
    ReachableGoalCommandCfg,
  )

  cfg = unitree_g1_straight_approach_low_speed_reachable_h1_env_cfg(play=play)
  if not play:
    _enable_near_occlusion_dr(cfg)
    _enable_spike_dr(cfg)

  assert cfg.commands is not None
  goal_cmd = cfg.commands["goal"]
  assert isinstance(goal_cmd, FixedSequentialGoalCommandCfg)
  goal_cmd.safety_velocity_envelope = ReachableGoalCommandCfg.SafetyVelocityEnvelopeCfg(
    enabled=True,
    forward_sensor_name="raycast",
    left_sensor_name="raycast_left",
    right_sensor_name="raycast_right",
    skip_ground_cols=3,
    safety_margin_m=0.25,
    reaction_time_s=0.15,
    braking_time_s=0.8,
    stop_velocity_epsilon=0.15,
    side_point_forward_offset_m=0.35,
    hard_stop_distance_m=0.40,
    blocked_turn_scale=0.0,
  )

  if play:
    _cap_play_goal_max_speed(cfg, 1.2)

  _apply_g1_reward_body(cfg)

  return cfg


def unitree_g1_straight_approach_low_speed_reachable_nopp_h1_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Low-speed straight-approach local planner testing config (NO path planning).

  低速直线逼近局部规划网络无路径规划纯测试环境 (No Path Planning)：
  采用混合障碍物地形，仅下发两个主关键目标点。
  用于测试已部署的局部规划网络是否能在未知障碍物前自动产生直线逼近、临界减速、
  横向避让并成功绕越恢复追踪目标的全部闭环机动。
  """
  from mjlab.tasks.velocity.mdp.reachable_goal_command import (
    FixedSequentialGoalCommandCfg,
    ReachableGoalCommandCfg,
  )

  cfg = unitree_g1_straight_approach_low_speed_reachable_h1_env_cfg(play=play)

  assert cfg.commands is not None
  cfg.commands["goal"] = FixedSequentialGoalCommandCfg(
    entity_name="robot",
    resampling_time_range=(60.0, 60.0),
    goal_offsets=[
      (0.0, 9.0),  # Key Goal 1: 对应训练阶段 WP7
      (0.0, 11.5),  # Key Goal 2: 对应训练阶段 WP8 最终目标
    ],
    key_goal_indices=[0, 1],
    target_velocity=0.8,
    target_velocity_range=(0.5, 1.2),
    dynamic_timeout_by_velocity=True,
    timeout_margin_s=50.0,
    timeout_speed_floor=0.5,
    timeout_min_s=45.0,
    timeout_max_s=300.0,
    reach_threshold=1.0,
    debug_vis=True,
    safety_velocity_envelope=ReachableGoalCommandCfg.SafetyVelocityEnvelopeCfg(
      enabled=True,
      forward_sensor_name="raycast",
      left_sensor_name="raycast_left",
      right_sensor_name="raycast_right",
      skip_ground_cols=3,
      safety_margin_m=0.25,
      reaction_time_s=0.15,
      braking_time_s=0.8,
      stop_velocity_epsilon=0.15,
      side_point_forward_offset_m=0.35,
      hard_stop_distance_m=0.40,
      blocked_turn_scale=0.0,
    ),
  )

  cfg.episode_length_s = 1e10 if play else 300.0

  _apply_g1_reward_body(cfg)

  return cfg
