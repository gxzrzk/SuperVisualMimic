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

"""Useful methods for MDP observations.

马尔可夫决策过程 (MDP) 观测算子库。
提供强化学习本体感知 (Proprioception) 与外部感知 (Exteroception) 核心观测特征提取函数：
- 基座机体坐标系线速度与角速度 ($v_b, \omega_b$)
- 机体投影重力矢量 ($R_b^T g$)
- 相对标称零位的关节位置偏差与速度 ($q - q_0, \dot{q}$)
- 上一决策步历史动作 ($a_{t-1}$)
- 任务期望目标指令 ($c_t$)
- 内置传感器测量值与光线投射高度扫描图 (height_scan)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, RayCastSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


##
# Root state / 机器人基座状态观测
##


def base_lin_vel(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Base link linear velocity in base body frame.

  机体局部坐标系下的基座线速度矢量 $v_b \in \mathbb{R}^3$。

  Args:
    env: Reinforcement learning environment. / 环境实例。
    asset_cfg: Scene entity configuration. / 目标实体配置。

  Returns:
    Tensor of shape (num_envs, 3). / 线速度张量。
  """
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_lin_vel_b


def base_ang_vel(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Base link angular velocity in base body frame.

  机体局部坐标系下的基座角速度矢量 $\omega_b \in \mathbb{R}^3$。

  Args:
    env: Reinforcement learning environment. / 环境实例。
    asset_cfg: Scene entity configuration. / 目标实体配置。

  Returns:
    Tensor of shape (num_envs, 3). / 角速度张量。
  """
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_ang_vel_b


def projected_gravity(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Gravity vector projected into the robot's base body frame.

  投影至机器人机体坐标系下的重力方向单位矢量 $g_b = R_b^T \begin{bmatrix} 0 & 0 & -1 \end{bmatrix}^T$。
  用于向策略网络提供重力倾角与机体姿态倾斜信息。

  Args:
    env: Reinforcement learning environment. / 环境实例。
    asset_cfg: Scene entity configuration. / 目标实体配置。

  Returns:
    Tensor of shape (num_envs, 3). / 投影重力张量。
  """
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.projected_gravity_b


##
# Joint state / 关节本体状态观测
##


def joint_pos_rel(
  env: ManagerBasedRlEnv,
  biased: bool = False,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Joint position relative to default configuration.

  关节位置相对于标称默认姿态的偏差量：$\Delta q = q - q_{default}$。

  Args:
    env: Reinforcement learning environment. / 环境实例。
    biased: Whether to use sensor biased joint positions (with noise/drift). / 是否使用带偏置误差的关节测量。
    asset_cfg: Scene entity configuration specifying joint_ids. / 目标实体及关节切片配置。

  Returns:
    Tensor of shape (num_envs, num_selected_joints). / 相对关节角度张量。
  """
  asset: Entity = env.scene[asset_cfg.name]
  default_joint_pos = asset.data.default_joint_pos
  assert default_joint_pos is not None
  jnt_ids = asset_cfg.joint_ids
  joint_pos = asset.data.joint_pos_biased if biased else asset.data.joint_pos
  return joint_pos[:, jnt_ids] - default_joint_pos[:, jnt_ids]


def joint_vel_rel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Joint velocity relative to default configuration.

  关节速度相对于默认速度的偏差量：$\Delta \dot{q} = \dot{q} - \dot{q}_{default}$。

  Args:
    env: Reinforcement learning environment. / 环境实例。
    asset_cfg: Scene entity configuration specifying joint_ids. / 目标实体及关节切片配置。

  Returns:
    Tensor of shape (num_envs, num_selected_joints). / 相对关节速度张量。
  """
  asset: Entity = env.scene[asset_cfg.name]
  default_joint_vel = asset.data.default_joint_vel
  assert default_joint_vel is not None
  jnt_ids = asset_cfg.joint_ids
  return asset.data.joint_vel[:, jnt_ids] - default_joint_vel[:, jnt_ids]


##
# Actions / 动作历史观测
##


def last_action(env: ManagerBasedRlEnv, action_name: str | None = None) -> torch.Tensor:
  """Policy action output from the previous control step.

  上一控制时间步策略网络输出的控制动作 $a_{t-1}$。

  Args:
    env: Reinforcement learning environment. / 环境实例。
    action_name: Specific action term name, or None to return full flat action. / 动作子项名称；None 表示全部平坦动作。

  Returns:
    Tensor of shape (num_envs, action_dim). / 历史动作张量。
  """
  if action_name is None:
    return env.action_manager.action
  return env.action_manager.get_term(action_name).raw_action


##
# Commands / 任务指令观测
##


def generated_commands(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Current goal command tensor generated by command manager.

  当前由指令管理器生成的目标指令张量（如目标线速度、偏航角速度期望）。

  Args:
    env: Reinforcement learning environment. / 环境实例。
    command_name: Name of the active command term. / 指令子项名称。

  Returns:
    Tensor of shape (num_envs, command_dim). / 目标指令张量。
  """
  command = env.command_manager.get_command(command_name)
  assert command is not None
  return command


##
# Sensors / 硬件与感知传感器观测
##


def builtin_sensor(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Get observation from a built-in sensor by name.

  根据名称获取 MuJoCo 原生内置传感器测量数据张量（如 IMU、陀螺仪、接触力计等）。

  Args:
    env: Reinforcement learning environment. / 环境实例。
    sensor_name: Name of the built-in sensor. / 内置传感器名称。

  Returns:
    Tensor of shape (num_envs, sensor_dim). / 传感器测量张量。
  """
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, BuiltinSensor)
  return sensor.data


def height_scan(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  offset: float = 0.0,
  miss_value: float | None = None,
) -> torch.Tensor:
  """Height scan from a raycast sensor.

  从光线投射传感器获取局部地表高程扫描深度图：
  计算传感器原点高度与光线求交击中点高度的垂直距离：
  $$h_i = z_{sensor} - z_{hit, i} - \text{offset}$$
  若光线未击中任何障碍物（distance < 0），则填充最大测距或指定的 miss_value。

  Returns the height of the sensor frame above each hit point.

  Args:
    env: The environment. / 强化学习环境实例。
    sensor_name: Name of a RayCastSensor in the scene. / 场景中光线投射传感器的注册名称。
    offset: Constant offset subtracted from heights. / 从测得高度中扣除的基准垂直偏置量（米）。
    miss_value: Value to use for rays that miss (distance < 0).
      Defaults to the sensor's ``max_distance``. / 针对未命中光线填充的缺省值（默认取最大量程）。

  Returns:
    Tensor of shape [B, N] where B is num_envs and N is num_rays.
    形状为 (num_envs, num_rays) 的高程扫描深度张量。
  """
  sensor: RayCastSensor = env.scene[sensor_name]
  if miss_value is None:
    miss_value = sensor.cfg.max_distance
  heights = (
    sensor.data.pos_w[:, 2].unsqueeze(1) - sensor.data.hit_pos_w[..., 2] - offset
  )
  miss_mask = sensor.data.distances < 0
  return torch.where(miss_mask, torch.full_like(heights, miss_value), heights)
