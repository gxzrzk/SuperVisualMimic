# Copyright (c) 2026, DeepMind Technologies Limited
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Useful methods for MDP rewards.

马尔可夫决策过程 (MDP) 奖励与惩罚算子库。
包含足式与移动机器人强化学习训练中常用的任务奖励与物理正则化项：
- 存活奖励 (is_alive) 与跌倒失败惩罚 (is_terminated)
- 执行器输出力矩 L2 惩罚 (joint_torques_l2)
- 关节角速度与加速度 L2 惩罚 (joint_vel_l2, joint_acc_l2)
- 动作一阶变化率与二阶加速度平滑度惩罚 (action_rate_l2, action_acc_l2)
- 软性关节限位越界惩罚 (joint_pos_limits)
- 高斯姿态保持奖励 (posture)
- 电机正向做功功耗惩罚 (electrical_power_cost)
- 机体水平姿态正则化惩罚 (flat_orientation_l2)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.string import (
  resolve_matching_names_values,
)

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def is_alive(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Reward for being alive.

  智能体存活基础奖励：若当前回合未触发失败终止，则给予恒定正向奖励 1.0。

  Returns:
    Tensor of shape (num_envs,) with values in {0.0, 1.0}.
  """
  return (~env.termination_manager.terminated).float()


def is_terminated(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Penalize terminated episodes that don't correspond to episodic timeouts.

  回合提前失败终止惩罚：若因跌倒、碰撞等非超时原因导致终止，返回 1.0 用于计算惩罚。

  Returns:
    Tensor of shape (num_envs,) with values in {0.0, 1.0}.
  """
  return env.termination_manager.terminated.float()


def joint_torques_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Penalize joint torques applied on the articulation using L2 squared kernel.

  关节输出扭矩 L2 平方惩罚项：$\sum_{i} \tau_i^2$。用于抑制大扭矩输出，降低功耗与减速器应力。

  Args:
    env: Environment instance. / 强化学习环境实例。
    asset_cfg: Scene entity configuration. / 目标实体配置。

  Returns:
    Tensor of shape (num_envs,). / 扭矩平方和张量。
  """
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(
    torch.square(asset.data.actuator_force[:, asset_cfg.actuator_ids]), dim=1
  )


def joint_vel_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Penalize joint velocities on the articulation using L2 squared kernel.

  关节转速 L2 平方惩罚项：$\sum_{i} \dot{q}_i^2$。用于抑制高速晃腿与不必要的剧烈转动。

  Args:
    env: Environment instance. / 强化学习环境实例。
    asset_cfg: Scene entity configuration. / 目标实体配置。

  Returns:
    Tensor of shape (num_envs,). / 关节转速平方和张量。
  """
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)


def joint_acc_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Penalize joint accelerations on the articulation using L2 squared kernel.

  关节角加速度 L2 平方惩罚项：$\sum_{i} \ddot{q}_i^2$。有效消除高频颤抖与冲击震荡。

  Args:
    env: Environment instance. / 强化学习环境实例。
    asset_cfg: Scene entity configuration. / 目标实体配置。

  Returns:
    Tensor of shape (num_envs,). / 关节加速度平方和张量。
  """
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)


def action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Penalize the rate of change of the actions using L2 squared kernel.

  动作一阶变化率 L2 平方惩罚项：$\| a_t - a_{t-1} \|_2^2$。
  作用于原始策略网络输出，惩罚前后决策步之间的急剧跳变，提升动作平滑度。

  Operates on raw policy output (before per-term scale/offset).

  Returns:
    Tensor of shape (num_envs,). / 动作一阶变化率平方和。
  """
  return torch.sum(
    torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1
  )


def action_acc_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Penalize the acceleration of the actions using L2 squared kernel.

  动作二阶加速度 L2 平方惩罚项：$\| a_t - 2 a_{t-1} + a_{t-2} \|_2^2$。
  衡量策略控制量在连续三个时间步内的加速度剧烈程度，防止控制信号震荡。

  Operates on raw policy output (before per-term scale/offset).

  Returns:
    Tensor of shape (num_envs,). / 动作二阶差分平方和。
  """
  action_acc = (
    env.action_manager.action
    - 2 * env.action_manager.prev_action
    + env.action_manager.prev_prev_action
  )
  return torch.sum(torch.square(action_acc), dim=1)


def joint_pos_limits(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Penalize joint positions if they cross the soft limits.

  软性关节限位越界惩罚项：
  当关节角 $q_i$ 越过设定的软安全下界或上界时产生单向线性惩罚：
  $$\text{penalty} = \sum_i \max(q_{min, i} - q_i, 0) + \max(q_i - q_{max, i}, 0)$$

  Args:
    env: Environment instance. / 强化学习环境实例。
    asset_cfg: Scene entity configuration. / 目标实体配置。

  Returns:
    Tensor of shape (num_envs,). / 越界累计量张量。
  """
  asset: Entity = env.scene[asset_cfg.name]
  soft_joint_pos_limits = asset.data.soft_joint_pos_limits
  assert soft_joint_pos_limits is not None
  out_of_limits = -(
    asset.data.joint_pos[:, asset_cfg.joint_ids]
    - soft_joint_pos_limits[:, asset_cfg.joint_ids, 0]
  ).clip(max=0.0)
  out_of_limits += (
    asset.data.joint_pos[:, asset_cfg.joint_ids]
    - soft_joint_pos_limits[:, asset_cfg.joint_ids, 1]
  ).clip(min=0.0)
  return torch.sum(out_of_limits, dim=1)


class posture:
  """Penalize the deviation of the joint positions from the default positions.

  关节标称姿态保持奖励类。
  计算当前关节角度与默认标称姿态之间的高斯核奖励：
  $$R_{\text{posture}} = \exp\left( - \frac{1}{N} \sum_{i=1}^N \frac{(q_i - q_{0, i})^2}{\sigma_i^2} \right)$$
  在初始化时预先将各关节名称匹配的标准差字典解析为 GPU 张量，避免每次调用重复解析开销。

  Note: This is implemented as a class so that we can resolve the standard deviation
  dictionary into a tensor and thereafter use it in the __call__ method.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    """Initialize posture reward and resolve standard deviation weights per joint.

    初始化姿态奖励项并解析关节标准差权重。
    """
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    self.default_joint_pos = default_joint_pos

    _, joint_names = asset.find_joints(
      cfg.params["asset_cfg"].joint_names,
    )

    _, _, std = resolve_matching_names_values(
      data=cfg.params["std"],
      list_of_strings=joint_names,
    )
    self.std = torch.tensor(std, device=env.device, dtype=torch.float32)

  def __call__(
    self, env: ManagerBasedRlEnv, std, asset_cfg: SceneEntityCfg
  ) -> torch.Tensor:
    """Evaluate exponential posture reward. / 计算高斯姿态保持奖励。"""
    del std  # Unused / 已在 init 中预解析
    asset: Entity = env.scene[asset_cfg.name]
    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    desired_joint_pos = self.default_joint_pos[:, asset_cfg.joint_ids]
    error_squared = torch.square(current_joint_pos - desired_joint_pos)
    return torch.exp(-torch.mean(error_squared / (self.std**2), dim=1))


class electrical_power_cost:
  """Penalize electrical power consumption of actuators.

  执行器机械做功功耗惩罚类。
  计算关节瞬时机械功率 $P_{mech} = \tau \cdot \dot{q}$，并仅对正功部分进行单向惩罚：
  $$\text{cost} = \sum_i \max(\tau_i \dot{q}_i, 0)$$
  不惩罚负功（再生制动发电阶段），促使策略学会利用自然重力摆动与动能势能转换节约能耗。
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    """Initialize electrical power cost term and cache joint/actuator indices.

    初始化功耗惩罚项并缓存关节与执行器索引。
    """
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]

    joint_ids, _ = asset.find_joints(
      cfg.params["asset_cfg"].joint_names,
    )
    actuator_ids, _ = asset.find_actuators(
      cfg.params["asset_cfg"].joint_names,
    )
    self._joint_ids = torch.tensor(joint_ids, device=env.device, dtype=torch.long)
    self._actuator_ids = torch.tensor(actuator_ids, device=env.device, dtype=torch.long)

  def __call__(self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Evaluate positive mechanical power sum. / 计算正向机械功率总和。"""
    asset: Entity = env.scene[asset_cfg.name]
    tau = asset.data.actuator_force[:, self._actuator_ids]
    qd = asset.data.joint_vel[:, self._joint_ids]
    mech = tau * qd
    mech_pos = torch.clamp(mech, min=0.0)  # Don't penalize regen / 不惩罚回馈制动
    return torch.sum(mech_pos, dim=1)


def flat_orientation_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize non-flat base orientation.

  机体水平姿态正则化惩罚项：
  通过机体坐标系下的投影重力水平分量衡量躯干倾角：
  $$\text{penalty} = g_{b, x}^2 + g_{b, y}^2$$
  当机器人完全水平直立时，重力方向与机体 z 轴共线，水平分量为 0；出现倾斜翻滚时产生二次惩罚。

  Args:
    env: Reinforcement learning environment. / 强化学习环境实例。
    asset_cfg: Scene entity configuration. / 目标实体配置。

  Returns:
    Tensor of shape (num_envs,). / 姿态偏离水平面的倾斜惩罚张量。
  """
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
