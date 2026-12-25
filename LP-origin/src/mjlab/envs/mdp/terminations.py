"""Useful methods for MDP terminations.

MDP 终止条件核心方法库 (MDP Terminations)
----------------------------------------
提供强化学习马尔可夫决策过程 (MDP) 中常用的阶段终止与回合截断判定函数：
1. `time_out`: 回合超时截断 ($t \ge T_{max}$，作为 truncation 处理，不损失价值函数 bootstrap)
2. `bad_orientation`: 机器人倒地/姿态倾覆终止 ($\theta = \arccos(-\mathbf{g}_b[2]) > \theta_{limit}$)
3. `root_height_below_minimum`: 机器人物理坠落/塌陷终止 ($z_{root} < z_{min}$)
4. `nan_detection`: 仿真物理数值发散 (NaN/Inf) 熔断终止
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.nan_guard import NanGuard

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def time_out(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Terminate when the episode length exceeds its maximum.

  回合超时判定 (Episode Timeout)
  当环境当前步数累计值达到最大允许步数时触发截断 (Truncation)。

  Args:
    env: RL 强化学习环境实例 (ManagerBasedRlEnv)。

  Returns:
    布尔张量 (bool Tensor) [num_envs]，超出上限为 True。
  """
  return env.episode_length_buf >= env.max_episode_length


def bad_orientation(
  env: ManagerBasedRlEnv,
  limit_angle: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate when the asset's orientation exceeds the limit angle.

  姿态异常倾覆终止判定 (Bad Orientation Termination)
  根据基座坐标系下的投影重力矢量评估俯仰/翻滚夹角：
  $$\theta = \arccos(-\mathbf{g}_b[2] / \|\mathbf{g}_b\|)$$
  当与竖直向下的重力偏角超过 `limit_angle` 时触发终止。

  Args:
    env: RL 强化学习环境实例。
    limit_angle: 允许的最大倾斜角阈值 (弧度 rad)。
    asset_cfg: 目标实体配置 (默认机器人 "robot")。

  Returns:
    布尔张量 (bool Tensor) [num_envs]，姿态过倾为 True。
  """
  asset: Entity = env.scene[asset_cfg.name]
  projected_gravity = asset.data.projected_gravity_b
  return torch.acos(-projected_gravity[:, 2]).abs() > limit_angle


def root_height_below_minimum(
  env: ManagerBasedRlEnv,
  minimum_height: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate when the asset's root height is below the minimum height.

  基座高度坠落/塌陷终止判定 (Root Height Below Minimum)
  检测机器人根链接 (root link) 世界坐标系 z 轴高度是否跌破安全阈值：
  $$z_{root} < z_{min}$$

  Args:
    env: RL 强化学习环境实例。
    minimum_height: 最低允许高度阈值 (米 m)。
    asset_cfg: 目标实体配置 (默认 "robot")。

  Returns:
    布尔张量 (bool Tensor) [num_envs]，跌破阈值为 True。
  """
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_pos_w[:, 2] < minimum_height


def nan_detection(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Terminate environments that have NaN/Inf values in their physics state.

  物理状态数值发散/NaN 熔断终止判定 (NaN/Inf Detection)
  通过 `NanGuard` 扫描仿真器的 qpos, qvel, qacc 等物理张量，若检测到 NaN 或 Inf，
  立即标记该环境进行强制重置，防止梯度与数值污染扩散。

  Args:
    env: RL 强化学习环境实例。

  Returns:
    布尔张量 (bool Tensor) [num_envs]，存在数值发散为 True。
  """
  return NanGuard.detect_nans(env.sim.data)
