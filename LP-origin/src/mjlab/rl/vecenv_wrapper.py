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

"""RSL-RL vectorized environment wrapper.

RSL-RL 向量化仿真环境包装器模块。
负责将基于管理器架构的仿真环境 (ManagerBasedRlEnv) 适配转换为 RSL-RL 算法库所需的 ``VecEnv`` 接口。
将各角色观测字典封装为 ``TensorDict``，处理动作截断 (action clipping)、
组合终止/截断标志并向 extras 注入 ``time_outs`` 掩码以支持无穷视界任务下的贝尔曼广义优势估计 (GAE)。
"""

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.utils.spaces import Space


class RslRlVecEnvWrapper(VecEnv):
  """Vectorized environment wrapper adhering to the RSL-RL VecEnv interface.

  RSL-RL 向量化环境适配器类。
  桥接 ManagerBasedRlEnv 与 RSL-RL PPO 训练管线：
  1. 统一管理并行环境数、动作维度与设备放置；
  2. 将多组观测封装为带批量维度的 PyTorch TensorDict；
  3. 执行全局动作限幅截断（若配置 clip_actions）；
  4. 区分超时截断与任务失败，在无限视界任务中向 extras 填充 ``time_outs`` 掩码以支撑正确的 GAE 状态价值自举。
  """

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    clip_actions: float | None = None,
  ):
    """Initialize vectorized environment wrapper.

    初始化向量化环境包装器并调用初始 reset。

    Args:
      env: Underlying manager-based RL environment. / 底层强化学习环境。
      clip_actions: Optional absolute bound to clip policy actions. / 可选的动作绝对值裁剪阈值。
    """
    self.env = env
    self.clip_actions = clip_actions

    self.num_envs = self.unwrapped.num_envs
    self.device = torch.device(self.unwrapped.device)
    self.max_episode_length = self.unwrapped.max_episode_length
    self.num_actions = self.unwrapped.action_manager.total_action_dim
    self._modify_action_space()

    # Reset at the start since rsl_rl does not call reset explicitly at startup
    # 启动时执行一次重置，因为 RSL-RL 训练器在初始化时不会主动调用 reset()
    self.env.reset()

  @property
  def cfg(self) -> ManagerBasedRlEnvCfg:
    """Environment configuration specification. / 环境配置对象。"""
    return self.unwrapped.cfg

  @property
  def render_mode(self) -> str | None:
    """Simulation visual rendering mode. / 仿真渲染模式。"""
    return self.env.render_mode

  @property
  def observation_space(self) -> Space:
    """Observation space of the environment. / 环境观测空间。"""
    return self.env.observation_space

  @property
  def action_space(self) -> Space:
    """Action space of the environment. / 环境动作空间。"""
    return self.env.action_space

  @classmethod
  def class_name(cls) -> str:
    """Class name string. / 类名字符串。"""
    return cls.__name__

  @property
  def unwrapped(self) -> ManagerBasedRlEnv:
    """The base unwrapped reinforcement learning environment. / 底层未包装的环境实例。"""
    return self.env.unwrapped

  # Properties.

  @property
  def episode_length_buf(self) -> torch.Tensor:
    """Tensor storing elapsed step count per environment. / 各环境已推进时间步计数张量。"""
    return self.unwrapped.episode_length_buf

  @episode_length_buf.setter
  def episode_length_buf(self, value: torch.Tensor) -> None:  # pyright: ignore[reportIncompatibleVariableOverride]
    self.unwrapped.episode_length_buf = value

  def seed(self, seed: int = -1) -> int:
    """Set random seed for environment RNGs. / 设置环境随机发生器种子。"""
    return self.unwrapped.seed(seed)

  def get_observations(self) -> TensorDict:
    """Retrieve current observations wrapped into a TensorDict.

    获取当前环境的观测字典，并包装为 RSL-RL 所需的 TensorDict。
    """
    obs_dict = self.unwrapped.observation_manager.compute()
    return TensorDict(obs_dict, batch_size=[self.num_envs])

  def reset(self) -> tuple[TensorDict, dict]:
    """Reset all environments and return initial observations TensorDict and extras.

    重置所有环境，返回初始观测 TensorDict 与附加信息字典。
    """
    obs_dict, extras = self.env.reset()
    return TensorDict(obs_dict, batch_size=[self.num_envs]), extras

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
    """Execute action step across all environments.

    在所有并行环境中推进一个控制时间步：
    1. 若配置 clip_actions，则执行张量截断 $\text{clamp}(a, -c, c)$；
    2. 推进物理与环境状态，收集观测、奖励、终止和截断掩码；
    3. 合并终止与截断为总完成标志 $dones = terminated \lor truncated$；
    4. 若为无限视界 (Infinite Horizon)，将截断掩码存入 extras["time_outs"]，保证 GAE 正确自举价值。

    Args:
      actions: Policy action tensor of shape (num_envs, num_actions).
               策略网络输出的动作张量。

    Returns:
      Tuple of (observations TensorDict, rewards, dones, extras).
      四元组：(观测 TensorDict, 标量奖励, 回合完成掩码, 额外信息字典)。
    """
    if self.clip_actions is not None:
      actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
    obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
    term_or_trunc = terminated | truncated
    assert isinstance(rew, torch.Tensor)
    assert isinstance(term_or_trunc, torch.Tensor)
    dones = term_or_trunc.to(dtype=torch.long)
    if not self.cfg.is_finite_horizon:
      extras["time_outs"] = truncated
    return (
      TensorDict(obs_dict, batch_size=[self.num_envs]),
      rew,
      dones,
      extras,
    )

  def close(self) -> None:
    """Close the environment and release simulation resources. / 关闭环境并释放仿真资源。"""
    return self.env.close()

  # Private methods.

  def _modify_action_space(self) -> None:
    """Adjust environment action space bounds when action clipping is enabled.

    当启用动作限幅截断时，重新构造环境的单环境与批量动作空间 Box 范围。
    """
    if self.clip_actions is None:
      return

    from mjlab.utils.spaces import Box, batch_space

    self.unwrapped.single_action_space = Box(
      shape=(self.num_actions,), low=-self.clip_actions, high=self.clip_actions
    )
    self.unwrapped.action_space = batch_space(
      self.unwrapped.single_action_space, self.num_envs
    )
