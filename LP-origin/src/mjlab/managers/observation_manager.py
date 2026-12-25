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

r"""Observation manager for computing observations.

状态观测管理器模块。
负责组织并计算强化学习策略 (Actor) 与价值网络 (Critic) 的观测输入向量。
提供完整的观测数据处理流水线：
$$\text{Raw Observation} \xrightarrow{\text{compute}} \xrightarrow{\text{noise}} \xrightarrow{\text{clip}} \xrightarrow{\text{scale}} \xrightarrow{\text{nan\_check}} \xrightarrow{\text{delay}} \xrightarrow{\text{history}} \text{Group Output}$$
支持随机传感器时延建模 (DelayBuffer)、时序滑动窗口历史缓冲 (CircularBuffer)、
噪声破坏 (NoiseModel)、NaN/Inf 安全数值熔断机制以及组间多项拼接。
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import torch
from prettytable import PrettyTable

from mjlab.managers.manager_base import ManagerBase, ManagerTermBaseCfg
from mjlab.utils.buffers import CircularBuffer, DelayBuffer
from mjlab.utils.noise import noise_cfg, noise_model
from mjlab.utils.noise.noise_cfg import NoiseCfg, NoiseModelCfg


@dataclass
class ObservationTermCfg(ManagerTermBaseCfg):
  """Configuration for an observation term.

  观测子项配置数据类。
  定义单个观测维度的计算函数、噪声扰动、数值限幅截断、尺度缩放、仿真硬件时延与时序历史窗口。

  Processing pipeline: compute → noise → clip → scale → delay → history.
  数据处理流：计算原值 $\to$ 添加噪声 $\to$ 截断限幅 $\to$ 尺度缩放 $\to$ 时延缓冲 $\to$ 时序历史缓存。
  Delay models sensor latency. History provides temporal context. Both are optional
  and can be combined.
  """

  noise: NoiseCfg | NoiseModelCfg | None = None
  """Noise model to apply to the observation. / 应用于该观测项的噪声模型（高斯白噪声、均匀噪声或有状态噪声）。"""

  clip: tuple[float, float] | None = None
  """Range (min, max) to clip the observation values. / 数值限幅区间 (min, max)；超出部分执行 clamp 截断。"""

  scale: tuple[float, ...] | float | torch.Tensor | None = None
  """Scaling factor(s) to multiply the observation by. / 观测值各维度的缩放比例因子。"""

  delay_min_lag: int = 0
  """Minimum lag (in steps) for delayed observations. Lag sampled uniformly from
  [min_lag, max_lag]. Convert to ms: lag * (1000 / control_hz).
  延迟观测的最小时间步滞后数。各步滞后在 [min_lag, max_lag] 内均匀采样。换算为毫秒：$\text{lag} \times (1000 / f_{ctrl})$。
  """

  delay_max_lag: int = 0
  """Maximum lag (in steps) for delayed observations. Use min=max for constant delay.
  延迟观测的最大时间步滞后数。若 min=max 则为恒定确定性时延。
  """

  delay_per_env: bool = True
  """If True, each environment samples its own lag. If False, all environments share
  the same lag at each step.
  若为 True，每个环境独立采样各自的时延；若为 False 则所有环境在每步共享相同的时延采样。
  """

  delay_hold_prob: float = 0.0
  """Probability of reusing the previous lag instead of resampling. Useful for
  temporally correlated latency patterns.
  沿用上一时间步时延而不重新采样的概率（马尔可夫保持概率），用于模拟时间相关的传感器网络抖动。
  """

  delay_update_period: int = 0
  """Resample lag every N steps (models multi-rate sensors). If 0, update every step.
  每隔 N 个时间步重新采样一次时延（用于建模不同采样率的低频传感器）；若为 0 则每步刷新。
  """

  delay_per_env_phase: bool = True
  """If True and update_period > 0, stagger update timing across envs to avoid
  synchronized resampling.
  若为 True 且 update_period > 0，在各并行环境间错开时延更新相位，避免全局同步突变。
  """

  history_length: int = 0
  """Number of past observations to keep in history. 0 = no history.
  在时序历史缓存中保留的历史观测帧数。0 表示不维护历史（仅保留当前帧）。
  """

  flatten_history_dim: bool = True
  """Whether to flatten the history dimension into observation.

  是否将时序历史维度展平至观测向量维度中。
  When True and concatenate_terms=True, uses term-major ordering:
  当为 True 且启用子项拼接时，采用项主序 (term-major) 排列：
  $[A_{t0}, A_{t1}, \dots, A_{tH-1}, B_{t0}, B_{t1}, \dots, B_{tH-1}, \dots]$。
  """


@dataclass
class ObservationGroupCfg:
  """Configuration for an observation group.

  观测分组配置数据类。
  将多个相关的观测子项打包为一个命名分组。通常用于将观测解耦为不同的角色
  （例如供策略网络决策的 "actor" 组、供价值网络估计回报的 "critic" 特权组）。
  """

  terms: dict[str, ObservationTermCfg]
  """Dictionary mapping term names to their configurations. / 子项名称到观测项配置对象的映射字典。"""

  concatenate_terms: bool = True
  """Whether to concatenate all terms into a single tensor. If False, returns
  a dict mapping term names to their individual tensors.
  是否将该组内所有观测子项沿指定维度拼接为单一平坦张量；若为 False 则返回以项名称为键的张量字典。
  """

  concatenate_dim: int = -1
  """Dimension along which to concatenate terms. Default -1 (last dimension).
  拼接子项的目标张量维度，默认为 -1（最后一维）。
  """

  enable_corruption: bool = False
  """Whether to apply noise corruption to observations. Set to True during
  training for domain randomization, False during evaluation.
  是否启用噪声扰动与传感器污染。训练阶段开启以增强鲁棒性，评估或 Sim2Real 部署时关闭。
  """

  history_length: int | None = None
  """Group-level history length override. If set, applies to all terms in
  this group. If None, each term uses its own ``history_length`` setting.
  组级别的历史窗口长度覆盖项。若设置，将统一覆盖该组内所有子项的 ``history_length``；若为 None 则遵循各子项独立配置。
  """

  flatten_history_dim: bool = True
  """Whether to flatten history into the observation dimension. If True,
  observations have shape ``(num_envs, obs_dim * history_length)``. If False,
  shape is ``(num_envs, history_length, obs_dim)``.
  是否展平时序历史维度。若为 True，观测张量形状为 ``(num_envs, obs_dim * history_length)``；
  若为 False，形状为 ``(num_envs, history_length, obs_dim)``。
  """

  nan_policy: Literal["disabled", "warn", "sanitize", "error"] = "disabled"
  """NaN/Inf handling policy for observations in this group.

  该组观测针对 NaN/Inf 异常浮点数的安全熔断策略：
  - 'disabled': 关闭检测（默认，性能最高）
  - 'warn': 打印包含异常子项名称及环境索引的警告，并自动将 NaN 替换为 0.0（便于调试定位）
  - 'sanitize': 静默将 NaN/Inf 替换为 0.0，防止策略梯度爆炸并保障生产环境稳定
  - 'error': 遇到 NaN/Inf 时立即抛出 ValueError 异常中断（严格调试模式）
  """

  nan_check_per_term: bool = True
  """If True, check each observation term individually to identify NaN source.
  If False, check only the final concatenated output (faster but less informative).
  Only applies when nan_policy != 'disabled'.
  若为 True，在每个子项进入缓冲前单独进行 NaN 校验，便于精准定位异常源；
  若为 False，仅在最终组装拼接后的整张量上进行单次检测（速度更快）。
  """


class ObservationManager(ManagerBase):
  """Manages observation computation for the environment.

  观测管理器核心实现类。
  统一计算、转换并组织各观测组与子项：
  1. 计算原始物理观测数据；
  2. 注入高斯/均匀/状态噪声模型；
  3. 进行数值截断与维度缩放；
  4. 实施 NaN/Inf 异常检测与数值净化；
  5. 维护多步传感器延迟模型 (DelayBuffer)；
  6. 维护滑动时序历史窗口 (CircularBuffer) 并按需展平；
  7. 拼接成最终的一维或多维张量，并提供单步内部缓存避免重复计算。
  """

  def __init__(self, cfg: dict[str, ObservationGroupCfg], env):
    """Initialize observation manager.

    初始化观测管理器并预计算各组观测维度。

    Args:
      cfg: Mapping of group names to ObservationGroupCfg configs. / 观测分组配置字典。
      env: Reinforcement learning environment. / 强化学习环境实例。
    """
    self.cfg = deepcopy(cfg)
    super().__init__(env=env)

    self._group_obs_dim: dict[str, tuple[int, ...] | list[tuple[int, ...]]] = dict()

    # Precompute aggregate tensor shapes per group / 预计算各组最终输出张量的形状规格
    for group_name, group_term_dims in self._group_obs_term_dim.items():
      if self._group_obs_concatenate[group_name]:
        term_dims = torch.stack(
          [torch.tensor(dims, device="cpu") for dims in group_term_dims], dim=0
        )
        if len(term_dims.shape) > 1:
          if self._group_obs_concatenate_dim[group_name] >= 0:
            dim = self._group_obs_concatenate_dim[group_name] - 1
          else:
            dim = self._group_obs_concatenate_dim[group_name]
          dim_sum = torch.sum(term_dims[:, dim], dim=0)
          term_dims[0, dim] = dim_sum
          term_dims = term_dims[0]
        else:
          term_dims = torch.sum(term_dims, dim=0)
        self._group_obs_dim[group_name] = tuple(term_dims.tolist())
      else:
        self._group_obs_dim[group_name] = group_term_dims

    self._obs_buffer: dict[str, torch.Tensor | dict[str, torch.Tensor]] | None = None

  def __str__(self) -> str:
    """Pretty-printed string representation of observation terms and shapes.

    格式化打印所有观测组、子项名称及其张量维度的详细表格。
    """
    msg = f"<ObservationManager> contains {len(self._group_obs_term_names)} groups.\n"
    for group_name, group_dim in self._group_obs_dim.items():
      table = PrettyTable()
      table.title = f"Active Observation Terms in Group: '{group_name}'"
      if self._group_obs_concatenate[group_name]:
        table.title += f" (shape: {group_dim})"  # type: ignore
      table.field_names = ["Index", "Name", "Shape"]
      table.align["Name"] = "l"
      obs_terms = zip(
        self._group_obs_term_names[group_name],
        self._group_obs_term_dim[group_name],
        self._group_obs_term_cfgs[group_name],
        strict=False,
      )
      for index, (name, dims, term_cfg) in enumerate(obs_terms):
        if term_cfg.history_length > 0 and term_cfg.flatten_history_dim:
          # Flattened history: show (9,) ← 3×(3,) / 展平历史：直观展示单帧维度与历史长度
          original_size = int(np.prod(dims)) // term_cfg.history_length
          original_shape = (original_size,) if len(dims) == 1 else dims[1:]
          shape_str = f"{dims}  ← {term_cfg.history_length}×{original_shape}"
        else:
          shape_str = str(tuple(dims))
        table.add_row([index, name, shape_str])
      msg += table.get_string()
      msg += "\n"
    return msg

  def get_active_iterable_terms(
    self, env_idx: int
  ) -> Sequence[tuple[str, Sequence[float]]]:
    """Get active observation terms and values for a specific environment index.

    获取指定环境索引对应的各观测项名称与浮点数值序列。

    Args:
      env_idx: Specific environment index. / 目标环境标量索引。
    """
    terms = []

    if self._obs_buffer is None:
      self.compute()
    assert self._obs_buffer is not None
    obs_buffer: dict[str, torch.Tensor | dict[str, torch.Tensor]] = self._obs_buffer

    for group_name, _ in self.group_obs_dim.items():
      if not self.group_obs_concatenate[group_name]:
        buffers = obs_buffer[group_name]
        assert isinstance(buffers, dict)
        for name, term in buffers.items():
          terms.append((group_name + "-" + name, term[env_idx].cpu().tolist()))  # type: ignore[unsupported-operator]
        continue

      idx = 0
      data = obs_buffer[group_name]
      assert isinstance(data, torch.Tensor)
      for name, shape in zip(
        self._group_obs_term_names[group_name],
        self._group_obs_term_dim[group_name],
        strict=False,
      ):
        data_length = np.prod(shape)
        term = data[env_idx, idx : idx + data_length]
        terms.append((group_name + "-" + name, term.cpu().tolist()))
        idx += data_length

    return terms

  # Properties.

  @property
  def active_terms(self) -> dict[str, list[str]]:
    """Mapping of group names to their active term names. / 观测组到子项名称列表的映射字典。"""
    return self._group_obs_term_names

  @property
  def group_obs_dim(self) -> dict[str, tuple[int, ...] | list[tuple[int, ...]]]:
    """Dimensions of the final output tensors for each observation group. / 各观测组输出张量形状。"""
    return self._group_obs_dim

  @property
  def group_obs_term_dim(self) -> dict[str, list[tuple[int, ...]]]:
    """Dimensions of each individual observation term within groups. / 各观测组内各子项张量维度列表。"""
    return self._group_obs_term_dim

  @property
  def group_obs_concatenate(self) -> dict[str, bool]:
    """Whether terms are concatenated for each group. / 各组是否执行张量拼接标志。"""
    return self._group_obs_concatenate

  # Methods.

  def get_term_cfg(self, group_name: str, term_name: str) -> ObservationTermCfg:
    """Retrieve the configuration of a specific observation term.

    获取指定组内特定子项的配置对象。

    Args:
      group_name: Name of the observation group. / 观测组名称。
      term_name: Name of the observation term. / 观测子项名称。

    Returns:
      Matching ObservationTermCfg object. / 匹配的子项配置对象。
    """
    if group_name not in self._group_obs_term_names:
      raise ValueError(f"Group '{group_name}' not found in active groups.")
    if term_name not in self._group_obs_term_names[group_name]:
      raise ValueError(f"Term '{term_name}' not found in group '{group_name}'.")
    index = self._group_obs_term_names[group_name].index(term_name)
    return self._group_obs_term_cfgs[group_name][index]

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> dict[str, float]:
    """Reset observation buffers, noise models, and delay queues for specified environments.

    重置指定环境的观测内部缓存、类子项状态、噪声模型以及时延/历史滑动窗口。

    Args:
      env_ids: Environment indices undergoing reset; None resets all.
               重置的环境索引；None 表示全部重置。

    Returns:
      Empty logging dictionary. / 空日志字典。
    """
    # Invalidate cache since reset envs will have different observations.
    # 废弃单步缓存以避免重置后读取到旧状态
    self._obs_buffer = None

    for group_name, group_cfg in self._group_obs_class_term_cfgs.items():
      for term_cfg in group_cfg:
        term_cfg.func.reset(env_ids=env_ids)
      for term_name in self._group_obs_term_names[group_name]:
        batch_ids = None if isinstance(env_ids, slice) else env_ids
        if term_name in self._group_obs_term_delay_buffer[group_name]:
          self._group_obs_term_delay_buffer[group_name][term_name].reset(
            batch_ids=batch_ids
          )
        if term_name in self._group_obs_term_history_buffer[group_name]:
          self._group_obs_term_history_buffer[group_name][term_name].reset(
            batch_ids=batch_ids
          )
    for mod in self._group_obs_class_instances.values():
      mod.reset(env_ids=env_ids)
    return {}

  def _check_and_handle_nans(
    self, tensor: torch.Tensor, context: str, policy: str
  ) -> torch.Tensor:
    """Check for NaN/Inf and handle according to policy.

    检测观测张量中的 NaN/Inf 浮点异常，并根据既定策略进行熔断处理。

    Args:
      tensor: Observation tensor to check. / 待检查的观测张量。
      context: Context string for error/warning messages (e.g., "actor/base_lin_vel").
               用于错误/警告信息的上下文标识。
      policy: NaN handling policy ("disabled", "warn", "sanitize", "error").
              熔断策略。

    Returns:
      The tensor, potentially sanitized depending on policy.
      处理后的张量（若策略为 sanitize/warn 则将异常值替换为 0.0）。

    Raises:
      ValueError: If policy is "error" and NaN/Inf detected. / 若为 error 策略且检测到异常。
    """
    if policy == "disabled":
      return tensor

    has_nan = torch.isnan(tensor).any()
    has_inf = torch.isinf(tensor).any()

    if not (has_nan or has_inf):
      return tensor

    if policy == "error":
      nan_mask = torch.isnan(tensor).any(dim=-1) | torch.isinf(tensor).any(dim=-1)
      nan_env_ids = torch.where(nan_mask)[0].cpu().tolist()
      raise ValueError(
        f"NaN/Inf detected in observation '{context}' "
        f"for environments: {nan_env_ids[:10]}"
      )

    if policy == "warn":
      nan_mask = torch.isnan(tensor).any(dim=-1) | torch.isinf(tensor).any(dim=-1)
      nan_env_ids = torch.where(nan_mask)[0].cpu().tolist()
      print(
        f"[ObservationManager] NaN/Inf in '{context}' "
        f"(envs: {nan_env_ids[:5]}). Sanitizing to 0."
      )

    # Sanitize (applies to both "warn" and "sanitize" policies).
    # 静默净化：将 NaN/±Inf 统一替换为 0.0
    return torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)

  def compute(
    self, update_history: bool = False
  ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
    """Compute and return observations for all groups.

    计算并返回所有组的观测张量。
    具备单步缓存优化：若在同一控制周期多次调用（如 step() 后调用 get_observations()），
    且 update_history=False，则直接返回缓存结果，防止时延缓冲区被重复推进。

    Args:
      update_history: Whether to advance circular history buffers.
                      是否推进滑动时序历史窗口队列（通常仅在真实环境 step 推进时为 True）。

    Returns:
      Dictionary mapping group names to their output tensors or sub-dictionaries.
      包含各组观测的字典。
    """
    # Return cached observations if not updating and cache exists.
    # This prevents double-pushing to delay buffers when compute() is called
    # multiple times per control step (e.g., in get_observations() after step()).
    if not update_history and self._obs_buffer is not None:
      return self._obs_buffer

    obs_buffer: dict[str, torch.Tensor | dict[str, torch.Tensor]] = dict()
    for group_name in self._group_obs_term_names:
      obs_buffer[group_name] = self.compute_group(group_name, update_history)
    self._obs_buffer = obs_buffer
    return obs_buffer

  def compute_group(
    self, group_name: str, update_history: bool = False
  ) -> torch.Tensor | dict[str, torch.Tensor]:
    """Compute observations for a single observation group through the full processing pipeline.

    执行单个观测组的完整处理流水线：
    1. 调用子项函数计算物理量；
    2. 若配置噪声且开启 enable_corruption，则注入噪声模型；
    3. 限幅截断与数值缩放；
    4. 执行逐项 NaN/Inf 检查与安全熔断；
    5. 送入 DelayBuffer 获取带滞后的时延观测值；
    6. 送入 CircularBuffer 提取多步时序历史；
    7. 拼接成统一的大张量或以字典格式返回。

    Args:
      group_name: Name of the group to compute. / 目标观测组名称。
      update_history: Whether to push new observations to history buffers. / 是否将新帧压入历史缓冲。

    Returns:
      Concatenated observation tensor or dict of term tensors. / 拼接张量或子项张量字典。
    """
    group_cfg = self.cfg[group_name]
    group_term_names = self._group_obs_term_names[group_name]
    group_obs: dict[str, torch.Tensor] = {}
    obs_terms = zip(
      group_term_names, self._group_obs_term_cfgs[group_name], strict=False
    )
    for term_name, term_cfg in obs_terms:
      obs: torch.Tensor = term_cfg.func(self._env, **term_cfg.params).clone()
      # Noise corruption / 噪声注入
      if isinstance(term_cfg.noise, noise_cfg.NoiseCfg):
        obs = term_cfg.noise.apply(obs)
      elif isinstance(term_cfg.noise, noise_cfg.NoiseModelCfg):
        obs = self._group_obs_class_instances[term_name](obs)
      # Value clipping / 数值限幅
      if term_cfg.clip:
        obs = obs.clip_(min=term_cfg.clip[0], max=term_cfg.clip[1])
      # Scaling / 尺度缩放
      if term_cfg.scale is not None:
        scale = term_cfg.scale
        assert isinstance(scale, torch.Tensor)
        obs = obs.mul_(scale)

      # Check for NaN/Inf before delay/history buffers (per-term checking).
      # 在压入延迟/历史缓冲区前进行逐项异常检测，防止脏数据污染历史队列
      if group_cfg.nan_check_per_term and group_cfg.nan_policy != "disabled":
        obs = self._check_and_handle_nans(
          obs, context=f"{group_name}/{term_name}", policy=group_cfg.nan_policy
        )

      # Hardware sensor delay modeling / 硬件传感器时延模拟
      if term_cfg.delay_max_lag > 0:
        delay_buffer = self._group_obs_term_delay_buffer[group_name][term_name]
        delay_buffer.append(obs)
        obs = delay_buffer.compute()
      # Temporal history buffer / 时序历史滑动窗口管理
      if term_cfg.history_length > 0:
        circular_buffer = self._group_obs_term_history_buffer[group_name][term_name]
        if update_history or not circular_buffer.is_initialized:
          circular_buffer.append(obs)

        if term_cfg.flatten_history_dim:
          group_obs[term_name] = circular_buffer.buffer.reshape(self._env.num_envs, -1)
        else:
          group_obs[term_name] = circular_buffer.buffer
      else:
        group_obs[term_name] = obs

    # Final NaN check for non-per-term checking / 非逐项模式下的组级 NaN 校验
    if not group_cfg.nan_check_per_term and group_cfg.nan_policy != "disabled":
      if self._group_obs_concatenate[group_name]:
        # Will check after concatenation below / 拼接后统一检查
        pass
      else:
        for term_name in group_obs:
          group_obs[term_name] = self._check_and_handle_nans(
            group_obs[term_name],
            context=f"{group_name}/{term_name}",
            policy=group_cfg.nan_policy,
          )

    # Tensor concatenation / 张量拼接
    if self._group_obs_concatenate[group_name]:
      result = torch.cat(
        list(group_obs.values()), dim=self._group_obs_concatenate_dim[group_name]
      )
      # Final check for concatenated result (non-per-term checking).
      if not group_cfg.nan_check_per_term and group_cfg.nan_policy != "disabled":
        result = self._check_and_handle_nans(
          result, context=group_name, policy=group_cfg.nan_policy
        )
      return result
    return group_obs

  def _prepare_terms(self) -> None:
    """Parse configurations, instantiate noise models, and initialize delay/history buffers.

    解析观测配置：
    1. 深拷贝配置防止组间相互污染；
    2. 解析 SceneEntityCfg 并绑定实体；
    3. 根据需要分配并初始化 DelayBuffer 与 CircularBuffer；
    4. 计算输出张量的实际分维度。
    """
    self._group_obs_term_names: dict[str, list[str]] = dict()
    self._group_obs_term_dim: dict[str, list[tuple[int, ...]]] = dict()
    self._group_obs_term_cfgs: dict[str, list[ObservationTermCfg]] = dict()
    self._group_obs_class_term_cfgs: dict[str, list[ObservationTermCfg]] = dict()
    self._group_obs_concatenate: dict[str, bool] = dict()
    self._group_obs_concatenate_dim: dict[str, int] = dict()
    self._group_obs_class_instances: dict[str, noise_model.NoiseModel] = {}
    self._group_obs_term_delay_buffer: dict[str, dict[str, DelayBuffer]] = dict()
    self._group_obs_term_history_buffer: dict[str, dict[str, CircularBuffer]] = dict()

    for group_name, group_cfg in self.cfg.items():
      group_cfg: ObservationGroupCfg | None
      if group_cfg is None:
        print(f"group: {group_name} set to None, skipping...")
        continue

      self._group_obs_term_names[group_name] = list()
      self._group_obs_term_dim[group_name] = list()
      self._group_obs_term_cfgs[group_name] = list()
      self._group_obs_class_term_cfgs[group_name] = list()
      group_entry_delay_buffer: dict[str, DelayBuffer] = dict()
      group_entry_history_buffer: dict[str, CircularBuffer] = dict()

      self._group_obs_concatenate[group_name] = group_cfg.concatenate_terms
      self._group_obs_concatenate_dim[group_name] = (
        group_cfg.concatenate_dim + 1
        if group_cfg.concatenate_dim >= 0
        else group_cfg.concatenate_dim
      )

      for term_name, term_cfg in group_cfg.terms.items():
        term_cfg: ObservationTermCfg | None
        if term_cfg is None:
          print(f"term: {term_name} set to None, skipping...")
          continue

        # NOTE: This deepcopy is important to avoid cross-group contamination of term configs
        # 注意：此处深拷贝至关重要，防止跨组共享同一配置对象导致覆盖污染
        term_cfg = deepcopy(term_cfg)
        self._resolve_common_term_cfg(term_name, term_cfg)

        if not group_cfg.enable_corruption:
          term_cfg.noise = None
        if group_cfg.history_length is not None:
          term_cfg.history_length = group_cfg.history_length
          term_cfg.flatten_history_dim = group_cfg.flatten_history_dim
        self._group_obs_term_names[group_name].append(term_name)
        self._group_obs_term_cfgs[group_name].append(term_cfg)
        if hasattr(term_cfg.func, "reset") and callable(term_cfg.func.reset):
          self._group_obs_class_term_cfgs[group_name].append(term_cfg)

        obs_dims = tuple(term_cfg.func(self._env, **term_cfg.params).shape)

        if term_cfg.scale is not None:
          term_cfg.scale = torch.tensor(
            term_cfg.scale, dtype=torch.float, device=self._env.device
          )

        if term_cfg.noise is not None and isinstance(
          term_cfg.noise, noise_cfg.NoiseModelCfg
        ):
          noise_model_cls = term_cfg.noise.class_type
          assert issubclass(noise_model_cls, noise_model.NoiseModel), (
            f"Class type for observation term '{term_name}' NoiseModelCfg"
            f" is not a subclass of 'NoiseModel'. Received: '{type(noise_model_cls)}'."
          )
          self._group_obs_class_instances[term_name] = noise_model_cls(
            term_cfg.noise, num_envs=self._env.num_envs, device=self._env.device
          )

        if term_cfg.delay_max_lag > 0:
          group_entry_delay_buffer[term_name] = DelayBuffer(
            min_lag=term_cfg.delay_min_lag,
            max_lag=term_cfg.delay_max_lag,
            batch_size=self._env.num_envs,
            device=self._env.device,
            per_env=term_cfg.delay_per_env,
            hold_prob=term_cfg.delay_hold_prob,
            update_period=term_cfg.delay_update_period,
            per_env_phase=term_cfg.delay_per_env_phase,
          )

        if term_cfg.history_length > 0:
          group_entry_history_buffer[term_name] = CircularBuffer(
            max_len=term_cfg.history_length,
            batch_size=self._env.num_envs,
            device=self._env.device,
          )
          old_dims = list(obs_dims)
          old_dims.insert(1, term_cfg.history_length)
          obs_dims = tuple(old_dims)
          if term_cfg.flatten_history_dim:
            obs_dims = (obs_dims[0], int(np.prod(obs_dims[1:])))

        self._group_obs_term_dim[group_name].append(obs_dims[1:])
      self._group_obs_term_delay_buffer[group_name] = group_entry_delay_buffer
      self._group_obs_term_history_buffer[group_name] = group_entry_history_buffer
