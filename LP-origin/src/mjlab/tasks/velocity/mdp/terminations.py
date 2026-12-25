"""MDP termination conditions for locomotion and goal navigation tasks.
运动控制与自主导航任务马尔可夫决策过程 (MDP) 回合终止判断准则函数集。

Includes contact force thresholds, goal completion triggers, and sequential goal timeouts.
涵盖非法接触力超限判定、全目标路标达成检测以及固定路标序列完结判定。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def illegal_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Terminate episode if contact force on specified sensor exceeds threshold.
  当指定触碰传感器的法向接触反力幅值超过安全阈值时触发回合终止 (如躯干、大腿撞墙或触地摔倒)。

  Args:
    env: The simulation environment instance / 强化学习仿真环境
    sensor_name: Sensor identifier in scene.sensors / 场景中接触传感器的名称
    force_threshold: Force limit threshold (Newtons) / 允许的最大接触力门限 (牛顿)

  Returns:
    Boolean tensor of shape [num_envs] / 终止标志布尔张量
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3] -> compute Euclidean norm
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    return (force_mag > force_threshold).any(dim=-1).any(dim=-1)  # [B]
  assert data.found is not None
  return torch.any(data.found, dim=-1)


def all_goals_reached(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Terminate when all goals have been reached.
  当任务中的所有既定目标路标点均被成功到达时触发成功终止。

  This termination condition checks if the robot has completed all waypoints
  in the goal tracking task.
  检查目标追踪指令管理器中的所有路径点序列是否已全部遍历完成。

  Args:
    env: The environment instance / 仿真环境实例
    command_name: Name of the goal tracking command / 目标追踪命令项名称

  Returns:
    Boolean tensor indicating which environments should terminate / 各环境终止布尔张量
  """
  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  # Access the all_goals_completed flag from GoalTrackingCommand
  return command_term.all_goals_completed  # type: ignore[attr-defined]


def fixed_sequence_complete(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Terminate when the fixed goal sequence is complete.
  当固定序列多路标导航指令 (FixedSequentialGoalCommand) 执行完毕时触发终止。

  This termination condition checks if the robot has reached all goals
  in a FixedSequentialGoalCommand, or if the timeout has expired.
  检查机器人是否已抵达固定目标序列中的所有目标点，或该任务序列计时已超时完结。

  Args:
    env: The environment instance / 仿真环境实例
    command_name: Name of the fixed sequential goal tracking command / 固定序列命令项名称

  Returns:
    Boolean tensor indicating which environments should terminate / 各环境终止布尔张量
  """
  from .reachable_goal_command import FixedSequentialGoalCommand

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, FixedSequentialGoalCommand), (
    f"Command '{command_name}' is not a FixedSequentialGoalCommand."
  )
  return command_term.sequence_complete
