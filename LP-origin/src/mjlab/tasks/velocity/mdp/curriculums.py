"""Curriculum functions for locomotion, goal tracking, and obstacle avoidance tasks.

课程学习 (Curriculum Learning) 调度器集合:
包含基于机器人运动表现 (Performance-driven) 与基于训练步数 (Step-driven / Time-based) 的多维度课程调度:
1. 地形难度课程 (Terrain Level Curriculums):
   - `terrain_levels_vel`: 基于线速度命令跟踪距离的表现自适应地形升降级
   - `terrain_levels_goal` / `terrain_levels_reachable_goal`: 基于目标追踪速度与行进距离的地形难度升降级
   - `terrain_levels_by_step`: 基于全局步数阶梯式强制推进地形级别 (用于避障多阶段渐进训练)
2. 速度与指令区间课程 (Velocity Command Curriculums):
   - `commands_vel`: 渐进放开线速度与角速度采样区间
   - `goal_velocity` / `circular_goal_velocity` / `reachable_goal_velocity`: 随步数增加期望目标速度与航向角采样范围
3. 动态奖励权重与随机事件参数课程 (Reward & Event Curriculums):
   - `reward_weight`: 按步数调整特定奖励项权重系数
   - `modify_event_params`: 动态调整域随机化或外部扰动事件参数 (如发射球速度与发射间隔)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, TypedDict, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .velocity_command import UniformVelocityCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_SCENE_CFG = SceneEntityCfg("robot")


class VelocityStage(TypedDict):
  """Velocity command curriculum stage specification.

  速度指令课程阶段字典:
  - `step`: 触发该阶段的最小全局训练步数
  - `lin_vel_x`: 前向线速度采样区间 $[v_{x,\min}, v_{x,\max}]$
  - `lin_vel_y`: 侧向线速度采样区间 $[v_{y,\min}, v_{y,\max}]$
  - `ang_vel_z`: 偏航角速度采样区间 $[\omega_{z,\min}, \omega_{z,\max}]$
  """

  step: int
  lin_vel_x: tuple[float, float] | None
  lin_vel_y: tuple[float, float] | None
  ang_vel_z: tuple[float, float] | None


class RewardWeightStage(TypedDict):
  """Reward weight scheduling stage specification.

  奖励权重调度阶段字典:
  - `step`: 生效的最小训练步数
  - `weight`: 赋予该奖励项的目标权重值
  """

  step: int
  weight: float


def terrain_levels_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
) -> torch.Tensor:
  """Adaptive terrain level curriculum based on velocity tracking distance.

  基于速度跟踪行走距离自适应升降级地形难度:
  1. 计算回合内机器人在水平面移动的欧氏距离:
     $$d = \|\mathbf{p}_{\text{root}}^{xy} - \mathbf{p}_{\text{origin}}^{xy}\|$$
  2. 升级判定 (Move Up): 若行走距离超过子地形宽度的一半 ($d > 0.5 \cdot L_{\text{terrain}}$)，升级到更陡峭/崎岖地形
  3. 降级判定 (Move Down): 若行走距离不足理论期望距离的 50% ($d < 0.5 \cdot \|v_{\text{cmd}}\| \cdot T_{\text{episode}}$)，降级到平缓地形
  """
  asset: Entity = env.scene[asset_cfg.name]

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command = env.command_manager.get_command(command_name)
  assert command is not None

  # Compute the distance the robot walked.
  # 计算机器人相对于环境原点的水平位移欧氏模长
  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
  )

  # Robots that walked far enough progress to harder terrains.
  # 行走距离超过地形瓦片尺寸一半则晋级更难地形
  move_up = distance > terrain_generator.size[0] / 2

  # Robots that walked less than half of their required distance go to simpler
  # terrains.
  # 未达期望位移一半的降级到更简单地形
  move_down = (
    distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
  )
  move_down *= ~move_up

  # Update terrain levels.
  # 更新地形关卡并重置对应环境原点
  terrain.update_env_origins(env_ids, move_up, move_down)

  return torch.mean(terrain.terrain_levels.float())


def terrain_levels_goal(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
) -> torch.Tensor:
  """Terrain level curriculum based on goal tracking progress.

  基于目标点追踪 (GoalTrackingCommand) 进度的地形课程调度:
  - 从 `GoalTrackingCommand` 提取索引 2 处的 `target_velocity`
  - 预期位移: $d_{\text{expected}} = 0.5 \cdot v_{\text{target}} \cdot T_{\text{episode}}$
  - 若实际位移低于预期则降低地形难度，超过瓦片半宽则提升难度
  """
  asset: Entity = env.scene[asset_cfg.name]

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  # Get the goal tracking command term to access target_velocity
  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None

  # Compute the distance the robot walked from origin
  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
  )

  # Robots that walked far enough progress to harder terrains
  move_up = distance > terrain_generator.size[0] / 2

  # Use target_velocity to compute expected distance (similar to terrain_levels_vel)
  # command[:, 2] is target_velocity in GoalTrackingCommand
  target_velocity = torch.abs(command_term.command[env_ids, 2])
  expected_distance = target_velocity * env.max_episode_length_s * 0.5
  move_down = distance < expected_distance
  move_down *= ~move_up

  # Update terrain levels
  terrain.update_env_origins(env_ids, move_up, move_down)

  return torch.mean(terrain.terrain_levels.float())


def terrain_levels_reachable_goal(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
) -> torch.Tensor:
  """Performance-driven terrain curriculum for ReachableGoalCommand.

  针对可达目标追踪指令 (ReachableGoalCommand) 的表现自适应地形课程:
  `ReachableGoalCommand` 输出格式为 [delta_yaw, target_velocity]，
  因此从索引 1 处读取前向目标线速度计算期望距离。
  """
  asset: Entity = env.scene[asset_cfg.name]

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None

  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
  )

  move_up = distance > terrain_generator.size[0] / 2

  target_velocity = torch.abs(command_term.command[env_ids, 1])
  expected_distance = target_velocity * env.max_episode_length_s * 0.5
  move_down = distance < expected_distance
  move_down *= ~move_up

  terrain.update_env_origins(env_ids, move_up, move_down)

  return torch.mean(terrain.terrain_levels.float())


class GoalVelocityStage(TypedDict):
  """Goal tracking target velocity range stage.

  目标追踪线速度采样区间阶段字典:
  - `step`: 生效最小步数
  - `target_velocity_range`: 目标速度区间 $[v_{\min}, v_{\max}]$
  """

  step: int
  target_velocity_range: tuple[float, float]


def goal_velocity(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[GoalVelocityStage],
) -> dict[str, torch.Tensor]:
  """Goal tracking velocity curriculum.

  随训练步数渐进提高目标跟踪线速度采样上限与下限:
  - 动态修改 `GoalTrackingCommandCfg.target_velocity_range`
  - 环境在后续重采样或 Reset 时根据新范围采样指令速度

  Args:
    env: The environment instance.
    env_ids: Environment indices (unused, kept for API compatibility).
    command_name: Name of the goal tracking command.
    velocity_stages: List of {step, target_velocity_range} dicts.

  Returns:
    Dictionary with current velocity range values.
  """
  del env_ids  # Unused.

  from mjlab.tasks.velocity.mdp.goal_command import GoalTrackingCommandCfg

  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(GoalTrackingCommandCfg, command_term.cfg)

  for stage in velocity_stages:
    if env.common_step_counter > stage["step"]:
      cfg.target_velocity_range = stage["target_velocity_range"]

  # Only update config range - new target velocities will be sampled
  # when commands are resampled (on reset or resample timeout).
  # This matches the behavior of commands_vel for velocity tracking.
  vel_min, vel_max = cfg.target_velocity_range

  return {
    "target_vel_min": torch.tensor(vel_min),
    "target_vel_max": torch.tensor(vel_max),
  }


def fixed_sequential_goal_velocity(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[GoalVelocityStage],
) -> dict[str, torch.Tensor]:
  """Fixed sequential goal velocity curriculum.

  固定序列多路标目标跟踪任务的速度课程学习调度:
  - 动态调整 `FixedSequentialGoalCommandCfg.target_velocity_range`

  Updates ``FixedSequentialGoalCommandCfg.target_velocity_range`` based on
  training step count. This mirrors ``goal_velocity`` for the fixed waypoint
  command used by goal-tracking ablations.
  """
  del env_ids  # Unused.

  from mjlab.tasks.velocity.mdp.reachable_goal_command import (
    FixedSequentialGoalCommandCfg,
  )

  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(FixedSequentialGoalCommandCfg, command_term.cfg)

  for stage in velocity_stages:
    if env.common_step_counter > stage["step"]:
      cfg.target_velocity_range = stage["target_velocity_range"]

  target_velocity_range = cfg.target_velocity_range
  if target_velocity_range is None:
    vel_min = vel_max = cfg.target_velocity
  else:
    vel_min, vel_max = target_velocity_range

  return {
    "target_vel_min": torch.tensor(vel_min),
    "target_vel_max": torch.tensor(vel_max),
  }


class TerrainLevelStage(TypedDict):
  """Step-based terrain level stage specification.

  基于步数的地形难度级别配置:
  - `step`: 生效最小步数
  - `level`: 强制目标地形等级编号
  """

  step: int
  level: int


def terrain_levels_by_step(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  level_stages: list[TerrainLevelStage],
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
) -> torch.Tensor:
  """Force terrain level based on training step count.

  基于全局训练步数强制设定地形等级:
  适用于结构化避障训练，按照预定的阶段时间表强制将重置环境切换到指定障碍物密度或难度等级的地形。

  This curriculum function sets terrain levels directly based on iteration count,
  useful for obstacle avoidance training where difficulty stages are time-based.

  Args:
    env: The environment instance.
    env_ids: Environment indices being reset.
    command_name: Name of the velocity command (for compatibility).
    level_stages: List of {step, level} dicts defining when to advance levels.
    asset_cfg: Scene entity configuration for the robot.

  Returns:
    Mean terrain level across all environments.
  """
  del command_name, asset_cfg  # Unused but kept for API compatibility.

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  # Determine target level based on current step
  # 根据当前训练步数查找目标地形级别
  target_level = 0
  for stage in level_stages:
    if env.common_step_counter >= stage["step"]:
      target_level = stage["level"]

  # Clamp to valid range / 限制在合法地形行数范围内
  max_level = terrain_generator.num_rows - 1
  target_level = min(target_level, max_level)

  # Force all resetting environments to the target level
  # 循环单步推进直至所有待重置环境对齐目标等级
  current_levels = terrain.terrain_levels[env_ids]
  move_up = current_levels < target_level
  move_down = current_levels > target_level

  # Repeat until at target level (update_env_origins moves by 1 step)
  for _ in range(terrain_generator.num_rows):
    terrain.update_env_origins(env_ids, move_up, move_down)
    current_levels = terrain.terrain_levels[env_ids]
    move_up = current_levels < target_level
    move_down = current_levels > target_level

  return torch.mean(terrain.terrain_levels.float())


def commands_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[VelocityStage],
) -> dict[str, torch.Tensor]:
  """Update uniform velocity command sampling ranges across training stages.

  根据阶段步数动态扩展机体速度采样区间:
  随训练深入逐渐扩大 $[v_x, v_y, \omega_z]$ 的允许极值，实现从慢速直行到高速机动的平滑过渡。
  """
  del env_ids  # Unused.
  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(UniformVelocityCommandCfg, command_term.cfg)
  for stage in velocity_stages:
    if env.common_step_counter > stage["step"]:
      if "lin_vel_x" in stage and stage["lin_vel_x"] is not None:
        cfg.ranges.lin_vel_x = stage["lin_vel_x"]
      if "lin_vel_y" in stage and stage["lin_vel_y"] is not None:
        cfg.ranges.lin_vel_y = stage["lin_vel_y"]
      if "ang_vel_z" in stage and stage["ang_vel_z"] is not None:
        cfg.ranges.ang_vel_z = stage["ang_vel_z"]
  return {
    "lin_vel_x_min": torch.tensor(cfg.ranges.lin_vel_x[0]),
    "lin_vel_x_max": torch.tensor(cfg.ranges.lin_vel_x[1]),
    "lin_vel_y_min": torch.tensor(cfg.ranges.lin_vel_y[0]),
    "lin_vel_y_max": torch.tensor(cfg.ranges.lin_vel_y[1]),
    "ang_vel_z_min": torch.tensor(cfg.ranges.ang_vel_z[0]),
    "ang_vel_z_max": torch.tensor(cfg.ranges.ang_vel_z[1]),
  }


def reward_weight(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  reward_name: str,
  weight_stages: list[RewardWeightStage],
) -> torch.Tensor:
  """Update a reward term's weight based on training step stages.

  根据训练步数动态调节指定奖励项的权重:
  常用于早期增强姿态正则化权重、后期增强任务导向与速度跟踪权重的渐进式平衡。
  """
  del env_ids  # Unused.
  reward_term_cfg = env.reward_manager.get_term_cfg(reward_name)
  for stage in weight_stages:
    if env.common_step_counter > stage["step"]:
      reward_term_cfg.weight = stage["weight"]
  return torch.tensor([reward_term_cfg.weight])


class CircularGoalStage(TypedDict, total=False):
  """Type definition for circular goal curriculum stage.

  圆周目标课程阶段字典:
  - `step`: 生效最小步数
  - `target_velocity_range`: 线速度采样区间
  - `goal_angle_range`: 相对航向角采样半角 (弧度)
  """

  step: int
  target_velocity_range: tuple[float, float]
  goal_angle_range: float  # Radians, optional


def circular_goal_velocity(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[CircularGoalStage],
) -> dict[str, torch.Tensor]:
  """Circular goal tracking velocity and angle curriculum.

  圆周目标追踪的速度与目标开角课程学习调度:
  - 动态拓宽目标线速度区间与前方扇形采样角范围

  Updates both target_velocity_range and goal_angle_range of the
  circular goal tracking command based on training step count.

  Args:
    env: The environment instance.
    env_ids: Environment indices (unused, kept for API compatibility).
    command_name: Name of the circular goal tracking command.
    velocity_stages: List of {step, target_velocity_range, goal_angle_range} dicts.
      goal_angle_range is optional; if not specified, it won't be updated.

  Returns:
    Dictionary with current velocity and angle range values.
  """
  del env_ids  # Unused.

  from mjlab.tasks.velocity.mdp.circular_goal_command import (
    CircularGoalTrackingCommandCfg,
  )

  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(CircularGoalTrackingCommandCfg, command_term.cfg)

  for stage in velocity_stages:
    step = stage.get("step")
    target_velocity_range = stage.get("target_velocity_range")
    if step is not None and env.common_step_counter > step:
      if target_velocity_range is not None:
        cfg.target_velocity_range = target_velocity_range
      if "goal_angle_range" in stage:
        cfg.goal_angle_range = stage["goal_angle_range"]

  vel_min, vel_max = cfg.target_velocity_range
  angle_range_deg = math.degrees(cfg.goal_angle_range)

  return {
    "target_vel_min": torch.tensor(vel_min),
    "target_vel_max": torch.tensor(vel_max),
    "goal_angle_range_deg": torch.tensor(angle_range_deg),
  }


class EventParamStage(TypedDict, total=False):
  """Type definition for event parameter curriculum stage.

  事件参数课程阶段配置:
  - `step`: 生效最小步数
  - 其他任意键对应需要更新的事件参数 (例如 ball_speed_range, launch_interval_range)
  """

  step: int
  # Any additional keys are event parameters to update


def modify_event_params(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  event_name: str,
  param_stages: list[dict],
) -> dict[str, torch.Tensor]:
  """Modify event term parameters based on training step count.

  根据全局训练步数动态调节随机事件项参数:
  适用于躲避球 (Ball Dodge) 或动态障碍物投掷等任务，逐步提高投掷球速、缩短发射间隔以增加挑战难度。

  Updates parameters of an event term (like launch_ball) based on
  curriculum stages. This allows gradual increase in difficulty
  for tasks like ball dodge.

  Args:
    env: The environment instance.
    env_ids: Environment indices (unused, kept for API compatibility).
    event_name: Name of the event term to modify.
    param_stages: List of dicts with 'step' and parameter key-value pairs.
      Example: [{"step": 0, "ball_speed_range": (2.0, 4.0)},
                {"step": 1000, "ball_speed_range": (3.0, 5.0)}]

  Returns:
    Dictionary with current parameter values for logging.
  """
  del env_ids  # Unused.

  event_cfg = env.event_manager.get_term_cfg(event_name)

  current_step = env.common_step_counter
  applied_stage = None

  for stage in param_stages:
    if current_step >= stage["step"]:
      applied_stage = stage

  if applied_stage is not None:
    for key, value in applied_stage.items():
      if key != "step" and key in event_cfg.params:
        event_cfg.params[key] = value

  # Return current parameter values for logging
  result = {}
  if "ball_speed_range" in event_cfg.params:
    result["ball_speed_min"] = torch.tensor(event_cfg.params["ball_speed_range"][0])
    result["ball_speed_max"] = torch.tensor(event_cfg.params["ball_speed_range"][1])
  if "launch_interval_range" in event_cfg.params:
    result["interval_min"] = torch.tensor(event_cfg.params["launch_interval_range"][0])
    result["interval_max"] = torch.tensor(event_cfg.params["launch_interval_range"][1])

  return result


# ==============================================================================
# Reachable Goal Curriculum
# ==============================================================================


class ReachableGoalStage(TypedDict, total=False):
  """Type definition for reachable goal curriculum stage.

  可达目标课程阶段配置:
  - `step`: 生效最小步数
  - `target_velocity_range`: 目标线速度区间
  - `goal_angle_range`: 目标采样扇形半角 (rad)
  """

  step: int
  target_velocity_range: tuple[float, float]
  goal_angle_range: float  # Radians, optional


def reachable_goal_velocity(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[ReachableGoalStage],
) -> dict[str, torch.Tensor]:
  """Reachable goal tracking velocity and angle curriculum.

  针对可达目标追踪指令 (ReachableGoalCommand) 的速度与开角课程学习调度:
  - 动态放开 `target_velocity_range` 与 `goal_angle_range`

  Updates both target_velocity_range and goal_angle_range of the
  reachable goal tracking command based on training step count.

  Args:
    env: The environment instance.
    env_ids: Environment indices (unused, kept for API compatibility).
    command_name: Name of the reachable goal tracking command.
    velocity_stages: List of {step, target_velocity_range, goal_angle_range} dicts.
      goal_angle_range is optional; if not specified, it won't be updated.

  Returns:
    Dictionary with current velocity and angle range values.
  """
  del env_ids  # Unused.

  from mjlab.tasks.velocity.mdp.reachable_goal_command import (
    ReachableGoalCommandCfg,
  )

  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(ReachableGoalCommandCfg, command_term.cfg)

  for stage in velocity_stages:
    step = stage.get("step")
    target_velocity_range = stage.get("target_velocity_range")
    if step is not None and env.common_step_counter > step:
      if target_velocity_range is not None:
        cfg.target_velocity_range = target_velocity_range
      if "goal_angle_range" in stage:
        cfg.goal_angle_range = stage["goal_angle_range"]

  vel_min, vel_max = cfg.target_velocity_range
  angle_range_deg = math.degrees(cfg.goal_angle_range)

  return {
    "target_vel_min": torch.tensor(vel_min),
    "target_vel_max": torch.tensor(vel_max),
    "goal_angle_range_deg": torch.tensor(angle_range_deg),
  }
