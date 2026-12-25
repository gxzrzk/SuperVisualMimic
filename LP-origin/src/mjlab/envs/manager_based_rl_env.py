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

"""Manager-based RL environment orchestration.

基于管理器架构的强化学习核心仿真环境模块。
负责统一调度底层 MuJoCo Warp GPU 批量仿真器与上层高阶强化学习功能管理器：
- 事件管理器 (EventManager): 领域随机化与初始位姿设置；
- 指令管理器 (CommandManager): 目标速度与航向角重采样；
- 动作管理器 (ActionManager): 动作切分、历史维护与底层扭矩/目标下发；
- 观测管理器 (ObservationManager): 传感器数据读取、时延、时序滤波与特征组装；
- 终止管理器 (TerminationManager): 超时截断与摔倒判定；
- 奖励管理器 (RewardManager): 步长归一化加权奖励计算；
- 课程学习与指标管理器 (CurriculumManager / MetricsManager): 难度进阶与自定义监控上报。
"""

import math
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np
import torch
import warp as wp
from prettytable import PrettyTable

from mjlab.envs import types
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers.action_manager import ActionManager, ActionTermCfg
from mjlab.managers.command_manager import (
  CommandManager,
  CommandTermCfg,
  NullCommandManager,
)
from mjlab.managers.curriculum_manager import (
  CurriculumManager,
  CurriculumTermCfg,
  NullCurriculumManager,
)
from mjlab.managers.event_manager import EventManager, EventTermCfg
from mjlab.managers.metrics_manager import (
  MetricsManager,
  MetricsTermCfg,
  NullMetricsManager,
)
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationManager
from mjlab.managers.reward_manager import RewardManager, RewardTermCfg
from mjlab.managers.termination_manager import TerminationManager, TerminationTermCfg
from mjlab.scene import Scene
from mjlab.scene.scene import SceneCfg
from mjlab.sim import SimulationCfg
from mjlab.sim.sim import Simulation
from mjlab.utils import random as random_utils
from mjlab.utils.logging import print_info
from mjlab.utils.spaces import Box
from mjlab.utils.spaces import Dict as DictSpace
from mjlab.viewer.debug_visualizer import DebugVisualizer
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig


@dataclass(kw_only=True)
class ManagerBasedRlEnvCfg:
  """Configuration for a manager-based RL environment.

  基于管理器架构的强化学习环境顶层配置类。
  定义仿真场景、控制频率分频比 (decimation)、各管理器子项集合以及强化学习视界与奖励缩放规则。

  The environment step size is ``sim.mujoco.timestep * decimation``. For example,
  with a 2ms physics timestep and decimation=10, the environment runs at 50Hz.
  """

  # Base environment configuration / 基础仿真环境配置

  decimation: int
  """Number of physics simulation steps per environment step. Higher values mean
  coarser control frequency. Environment step duration = physics_dt * decimation.
  每个高层策略控制步所包含的物理仿真微步数（分频比）。环境时间步长：$dt_{env} = dt_{phys} \times \text{decimation}$。
  """

  scene: SceneCfg
  """Scene configuration defining terrain, entities, and sensors. The scene
  specifies ``num_envs``, the number of parallel environments.
  场景配置（定义地形、机器人实体、外接传感器及并行环境数）。
  """

  observations: dict[str, ObservationGroupCfg] = field(default_factory=dict)
  """Observation groups configuration. Each group (e.g., "actor", "critic") contains
  observation terms that are concatenated. Groups can have different settings for
  noise, history, and delay.
  观测分组配置字典（如策略网络 "actor" 组与价值网络 "critic" 组）。
  """

  actions: dict[str, ActionTermCfg] = field(default_factory=dict)
  """Action terms configuration. Each term controls a specific entity/aspect
  (e.g., joint positions). Action dimensions are concatenated across terms.
  动作子项配置字典（定义各控制关节组或底盘轮系）。
  """

  events: dict[str, EventTermCfg] = field(
    default_factory=lambda: {
      "reset_scene_to_default": EventTermCfg(
        func=reset_scene_to_default,
        mode="reset",
      )
    }
  )
  """Event terms for domain randomization and state resets. Default includes
  ``reset_scene_to_default`` which resets entities to their initial state.
  Can be set to empty to disable all events including default reset.
  事件子项配置字典（涵盖启动 startup、回合重置 reset、周期 interval 及单步 step 扰动）。
  """

  seed: int | None = None
  """Random seed for reproducibility. If None, a random seed is used. The actual
  seed used is stored back into this field after initialization.
  全局随机种子。
  """

  sim: SimulationCfg = field(default_factory=SimulationCfg)
  """Simulation configuration including physics timestep, solver iterations,
  contact parameters, and NaN guarding.
  底层仿真配置（物理时间步长、求解器迭代次数、接触模型及显存扩展参数）。
  """

  viewer: ViewerConfig = field(default_factory=ViewerConfig)
  """Viewer configuration for rendering (camera position, resolution, etc.).
  离线/在线渲染器与交互界面配置。
  """

  # RL-specific configuration / 强化学习专用配置

  episode_length_s: float = 0.0
  """Duration of an episode (in seconds).
  单个回合最大仿真时长（秒）。最大步数计算公式为：
  $\text{max\_steps} = \lceil \text{episode\_length\_s} / (dt_{phys} \times \text{decimation}) \rceil$。
  """

  rewards: dict[str, RewardTermCfg] = field(default_factory=dict)
  """Reward terms configuration. / 奖励子项配置字典。"""

  terminations: dict[str, TerminationTermCfg] = field(default_factory=dict)
  """Termination terms configuration. If empty, episodes never reset. Use
  ``mdp.time_out`` with ``time_out=True`` for episode time limits.
  终止判定配置字典。
  """

  commands: dict[str, CommandTermCfg] = field(default_factory=dict)
  """Command generator terms (e.g., velocity targets). / 任务目标指令生成项配置字典。"""

  curriculum: dict[str, CurriculumTermCfg] = field(default_factory=dict)
  """Curriculum terms for adaptive difficulty. / 课程学习难度递进项配置字典。"""

  metrics: dict[str, MetricsTermCfg] = field(default_factory=dict)
  """Custom metric terms for logging per-step values as episode averages. / 自定义统计监控指标配置字典。"""

  is_finite_horizon: bool = False
  """Whether the task has a finite or infinite horizon. Defaults to False (infinite).

  任务是否为有限视界 (Finite Horizon)。默认为 False（无限视界）：
  - **Finite horizon (True)**: 时间截断属于任务边界，截断时不自举未来价值 ($V(s')=0$)；
  - **Infinite horizon (False)**: 时间限制仅为人工截断，在 GAE 中通过 extras["time_outs"] 正常自举未来状态价值。
  """

  scale_rewards_by_dt: bool = True
  """Whether to multiply rewards by the environment step duration (dt).

  是否将单步奖励乘以环境时间步长 $dt_{env}$ 进行物理时间归一化。
  """


class ManagerBasedRlEnv:
  """Manager-based RL environment.

  强化学习主环境实现类。
  遵循 Gym/Gymnasium 向量化环境契约，全面封装 GPU 并行计算与各子管理器：
  - 采用高度优化的 decimation 循环驱动 MuJoCo Warp 物理推进；
  - 精心编排前向运动学计算位置，确保在策略决策与观测组装前只执行单次高效的 ``sim.forward()``；
  - 自动管理环境内部重置与时序缓存生命周期。
  """

  is_vector_env = True
  metadata = {
    "render_modes": [None, "rgb_array"],
    "mujoco_version": mujoco.__version__,
    "warp_version": wp.config.version,
  }
  cfg: ManagerBasedRlEnvCfg

  def __init__(
    self,
    cfg: ManagerBasedRlEnvCfg,
    device: str,
    render_mode: str | None = None,
    **kwargs,
  ) -> None:
    """Initialize environment, simulation context, and managers.

    初始化强化学习主环境。

    Args:
      cfg: Environment configuration. / 环境配置对象。
      device: Compute device string (e.g. 'cuda:0', 'cpu'). / 计算设备标识字符串。
      render_mode: Optional rendering mode ('rgb_array' or None). / 图像渲染模式。
    """
    # Initialize base environment state / 初始化基础状态变量
    self.cfg = cfg
    if self.cfg.seed is not None:
      self.cfg.seed = self.seed(self.cfg.seed)
    self._sim_step_counter = 0
    self.extras = {}
    self.obs_buf = {}

    # Initialize scene and simulation / 组装场景图并初始化底层 GPU 仿真引擎
    self.scene = Scene(self.cfg.scene, device=device)
    self.sim = Simulation(
      num_envs=self.scene.num_envs,
      cfg=self.cfg.sim,
      model=self.scene.compile(),
      device=device,
    )

    self.scene.initialize(
      mj_model=self.sim.mj_model,
      model=self.sim.model,
      data=self.sim.data,
    )

    # Wire sensor context to simulation for sense_graph
    # 若存在相机或光线投射传感器，将感知上下文绑定到底层仿真
    if self.scene.sensor_context is not None:
      self.sim.set_sensor_context(self.scene.sensor_context)

    # Print environment info / 打印环境配置汇总表格
    print_info("")
    table = PrettyTable()
    table.title = "Base Environment"
    table.field_names = ["Property", "Value"]
    table.align["Property"] = "l"
    table.align["Value"] = "l"
    table.add_row(["Number of environments", self.num_envs])
    table.add_row(["Environment device", self.device])
    table.add_row(["Environment seed", self.cfg.seed])
    table.add_row(["Physics step-size", self.physics_dt])
    table.add_row(["Environment step-size", self.step_dt])
    print_info(table.get_string())
    print_info("")

    # Initialize RL-specific state / 初始化强化学习步数与离线渲染器
    self.common_step_counter = 0
    self.episode_length_buf = torch.zeros(
      cfg.scene.num_envs, device=device, dtype=torch.long
    )
    self.render_mode = render_mode
    self._offline_renderer: OffscreenRenderer | None = None
    if self.render_mode == "rgb_array":
      renderer = OffscreenRenderer(
        model=self.sim.mj_model, cfg=self.cfg.viewer, scene=self.scene
      )
      renderer.initialize()
      self._offline_renderer = renderer
    self.metadata["render_fps"] = 1.0 / self.step_dt

    # Load all managers / 按严格拓扑依赖次序依次构建所有管理器
    self.load_managers()
    self.setup_manager_visualizers()

  # Properties.

  @property
  def num_envs(self) -> int:
    """Number of parallel environments. / 并行仿真环境数量。"""
    return self.scene.num_envs

  @property
  def physics_dt(self) -> float:
    """Physics simulation step size in seconds. / 底层物理引擎积分步长时间（秒）。"""
    return self.cfg.sim.mujoco.timestep

  @property
  def step_dt(self) -> float:
    """Environment control step size in seconds (physics_dt * decimation). / 高层控制周期步长（秒）。"""
    return self.cfg.sim.mujoco.timestep * self.cfg.decimation

  @property
  def device(self) -> str:
    """Compute device string. / 计算设备标识字符串。"""
    return self.sim.device

  @property
  def max_episode_length_s(self) -> float:
    """Maximum episode length in seconds. / 单回合最大时长（秒）。"""
    return self.cfg.episode_length_s

  @property
  def max_episode_length(self) -> int:
    """Maximum episode length in environment control steps. / 单回合最大控制步数。"""
    return math.ceil(self.max_episode_length_s / self.step_dt)

  @property
  def unwrapped(self) -> "ManagerBasedRlEnv":
    """Get the unwrapped environment (base case for wrapper chains). / 获取解包后的环境实例。"""
    return self

  # Methods.

  def setup_manager_visualizers(self) -> None:
    """Collect manager visualizers for interactive UI rendering. / 收集具备可视化调试能力的管理器。"""
    self.manager_visualizers = {}
    if getattr(self.command_manager, "active_terms", None):
      self.manager_visualizers["command_manager"] = self.command_manager
    self.manager_visualizers["event_manager"] = self.event_manager

  def load_managers(self) -> None:
    """Load and initialize all managers.

    加载并初始化所有环境管理器。
    严格依赖次序：
    1. EventManager: 声明 DR 模型字段并触发 GPU per-world 显存扩展；
    2. CommandManager: 生成目标指令（必须在观测前初始化）；
    3. ActionManager 与 ObservationManager: 处理控制动作与观测状态；
    4. 强化学习业务管理器: TerminationManager, RewardManager, CurriculumManager, MetricsManager；
    5. 构建 Gym Space 观测与动作空间；
    6. 执行 startup 启动事件。
    """
    # Event manager (required before everything else for domain randomization)
    # 事件管理器：优先初始化以便为领域随机化申请独立 GPU 模型内存
    self.event_manager = EventManager(self.cfg.events, self)
    print_info(f"[INFO] {self.event_manager}")

    self.sim.expand_model_fields(self.event_manager.domain_randomization_fields)

    # Command manager (must be before observation manager since observations may reference commands)
    # 指令管理器：必须在观测管理器之前构建，因为观测项可能引用指令目标
    if len(self.cfg.commands) > 0:
      self.command_manager = CommandManager(self.cfg.commands, self)
    else:
      self.command_manager = NullCommandManager()
    print_info(f"[INFO] {self.command_manager}")

    # Action and observation managers / 动作与观测管理器
    self.action_manager = ActionManager(self.cfg.actions, self)
    print_info(f"[INFO] {self.action_manager}")
    self.observation_manager = ObservationManager(self.cfg.observations, self)
    print_info(f"[INFO] {self.observation_manager}")

    # Other RL-specific managers / 其他强化学习管理器
    self.termination_manager = TerminationManager(self.cfg.terminations, self)
    print_info(f"[INFO] {self.termination_manager}")
    self.reward_manager = RewardManager(
      self.cfg.rewards, self, scale_by_dt=self.cfg.scale_rewards_by_dt
    )
    print_info(f"[INFO] {self.reward_manager}")
    if len(self.cfg.curriculum) > 0:
      self.curriculum_manager = CurriculumManager(self.cfg.curriculum, self)
    else:
      self.curriculum_manager = NullCurriculumManager()
    print_info(f"[INFO] {self.curriculum_manager}")
    if len(self.cfg.metrics) > 0:
      self.metrics_manager = MetricsManager(self.cfg.metrics, self)
    else:
      self.metrics_manager = NullMetricsManager()
    print_info(f"[INFO] {self.metrics_manager}")

    # Configure spaces for the environment / 注册 Gym 动作与观测空间
    self._configure_gym_env_spaces()

    # Initialize startup events if defined / 执行一次性 startup 启动随机化事件
    if "startup" in self.event_manager.available_modes:
      self.event_manager.apply(mode="startup")

  def get_observations(self) -> dict[str, torch.Tensor]:
    """Return the current observations.

    获取当前观测字典。若在环境首次重置前被调用，则自动执行初始观测计算。
    """
    if not self.obs_buf:
      # First call; env hasn't been reset yet / 首次调用，环境尚未重置
      self.obs_buf = self.observation_manager.compute(update_history=True)
    return self.obs_buf

  def reset(
    self,
    *,
    seed: int | None = None,
    env_ids: torch.Tensor | None = None,
    options: dict[str, Any] | None = None,
  ) -> tuple[types.VecEnvObs, dict]:
    """Reset specified environments or all environments.

    重置指定环境：
    1. 调用 `_reset_idx` 触发各子管理器重置与 reset 随机化事件；
    2. 下发初始数据并执行正向运动学计算 `sim.forward()`；
    3. 执行传感器感知 `sim.sense()` 并生成初始观测 `obs_buf`。

    Args:
      seed: Optional new seed. / 可选新随机种子。
      env_ids: Specific environment indices to reset; None resets all. / 重置的环境索引。
      options: Optional configuration dictionary. / 可选附加选项。

    Returns:
      Tuple of (observations dictionary, extras dictionary). / (观测字典, 附加信息字典)。
    """
    del options  # Unused / 未使用
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)
    if seed is not None:
      self.seed(seed)
    self._reset_idx(env_ids)
    self.scene.write_data_to_sim()
    self.sim.forward()
    self.sim.sense(dt=self.step_dt)
    self.command_manager.after_sense()
    self.obs_buf = self.observation_manager.compute(update_history=True)
    return self.obs_buf, self.extras

  def step(self, action: torch.Tensor) -> types.VecEnvStepReturn:
    """Run one environment step: apply actions, simulate, compute RL signals.

    执行一个完整的环境决策时间步：
    1. 动作路由与预处理：分发给 ActionManager；
    2. 物理子步循环（按 decimation 频率）：下发扭矩目标 $\to$ 写入仿真内存 $\to$ 单步物理步进 $\to$ 更新实体时序；
    3. 步数计数累加；
    4. 评估终止条件 (TerminationManager) 与计算标量奖励 (RewardManager)；
    5. 识别触发终止与超时的环境，执行局部 `_reset_idx` 重置；
    6. 执行单一关键的 ``sim.forward()`` 正向运动学重推导（同时刷新未重置环境的动力学衍生量与刚重置环境的新位姿）；
    7. 推进指令倒计时与执行 step/interval 扰动事件；
    8. 硬件感知与观测组装。

    Args:
      action: Policy action tensor of shape (num_envs, total_action_dim).
              策略网络下发的控制动作张量。

    Returns:
      VecEnvStepReturn 5-tuple: (obs, reward, terminated, time_outs, extras).
      环境返回五元组：(观测, 奖励, 失败终止, 超时截断, 额外诊断字典)。
    """
    self.action_manager.process_action(action.to(self.device))

    # Physics decimation sub-stepping loop / 物理仿真微步积分循环
    for _ in range(self.cfg.decimation):
      self._sim_step_counter += 1
      self.action_manager.apply_action()
      self.scene.write_data_to_sim()
      self.sim.step()
      self.scene.update(dt=self.physics_dt)

    # Update env counters / 推进环境时间步计数
    self.episode_length_buf += 1
    self.common_step_counter += 1

    # Check terminations and compute rewards / 评估终止与计算奖励
    self.reset_buf = self.termination_manager.compute()
    self.reset_terminated = self.termination_manager.terminated
    self.reset_time_outs = self.termination_manager.time_outs

    self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
    self.metrics_manager.compute()

    # Reset envs that terminated/timed-out / 自动重置结束或超时的局部环境
    reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
    if len(reset_env_ids) > 0:
      self._reset_idx(reset_env_ids)
      self.scene.write_data_to_sim()

    # Single forward() call: recompute derived quantities from current qpos/qvel
    # 单次高效正向运动学推导：为所有环境更新空间位姿与速度衍生量
    self.sim.forward()

    self.command_manager.compute(dt=self.step_dt)

    # Apply step-rate and interval perturbations / 执行单步与周期性外力扰动事件
    if "step" in self.event_manager.available_modes:
      self.event_manager.apply(mode="step", dt=self.step_dt)
    if "interval" in self.event_manager.available_modes:
      self.event_manager.apply(mode="interval", dt=self.step_dt)

    # Sensor sensing and observation pipeline / 传感器感知与观测流线装配
    self.sim.sense(dt=self.step_dt)
    self.command_manager.after_sense()
    self.obs_buf = self.observation_manager.compute(update_history=True)

    return (
      self.obs_buf,
      self.reward_buf,
      self.reset_terminated,
      self.reset_time_outs,
      self.extras,
    )

  def render(self) -> np.ndarray | None:
    """Render a frame from the environment.

    渲染当前仿真画面的 RGB 图像帧。
    """
    if self.render_mode == "human" or self.render_mode is None:
      return None
    elif self.render_mode == "rgb_array":
      if self._offline_renderer is None:
        raise ValueError("Offline renderer not initialized")
      debug_callback = (
        self.update_visualizers if hasattr(self, "update_visualizers") else None
      )
      self._offline_renderer.update(self.sim.data, debug_vis_callback=debug_callback)
      return self._offline_renderer.render()
    else:
      raise NotImplementedError(
        f"Render mode {self.render_mode} is not supported. "
        f"Please use: {self.metadata['render_modes']}."
      )

  def close(self) -> None:
    """Close the environment and release offscreen renderer resources.

    关闭环境并释放离线渲染管线资源。
    """
    if self._offline_renderer is not None:
      self._offline_renderer.close()

  @staticmethod
  def seed(seed: int = -1) -> int:
    """Set global random seed for simulation and numpy RNGs.

    设置仿真与全局随机生成器种子。
    """
    if seed == -1:
      seed = np.random.randint(0, 10_000)
    print_info(f"Setting seed: {seed}")
    random_utils.seed_rng(seed)
    return seed

  def update_visualizers(self, visualizer: DebugVisualizer) -> None:
    """Update debug visualizers for managers and scene sensors.

    调用各管理器与场景传感器的调试标记绘制例程。
    """
    for mod in self.manager_visualizers.values():
      mod.debug_vis(visualizer)
    for sensor in self.scene.sensors.values():
      sensor.debug_vis(visualizer)

  # Private methods.

  def _configure_gym_env_spaces(self) -> None:
    """Construct Gymnasium-compatible observation and action space representations.

    构建与 Gymnasium 规范兼容的观测空间与动作空间定义（支持批量与单环境切片）。
    """
    from mjlab.utils.spaces import batch_space

    self.single_observation_space = DictSpace()
    for group_name, group_term_names in self.observation_manager.active_terms.items():
      has_concatenated_obs = self.observation_manager.group_obs_concatenate[group_name]
      group_dim = self.observation_manager.group_obs_dim[group_name]
      if has_concatenated_obs:
        assert isinstance(group_dim, tuple)
        self.single_observation_space.spaces[group_name] = Box(
          shape=group_dim, low=-math.inf, high=math.inf
        )
      else:
        assert not isinstance(group_dim, tuple)
        group_term_cfgs = self.observation_manager._group_obs_term_cfgs[group_name]
        group_space = DictSpace()
        for term_name, term_dim, _term_cfg in zip(
          group_term_names, group_dim, group_term_cfgs, strict=False
        ):
          group_space.spaces[term_name] = Box(
            shape=term_dim, low=-math.inf, high=math.inf
          )
        self.single_observation_space.spaces[group_name] = group_space

    action_dim = sum(self.action_manager.action_term_dim)
    self.single_action_space = Box(shape=(action_dim,), low=-math.inf, high=math.inf)

    self.observation_space = batch_space(self.single_observation_space, self.num_envs)
    self.action_space = batch_space(self.single_action_space, self.num_envs)

  def _reset_idx(self, env_ids: torch.Tensor | None = None) -> None:
    """Internal reset routine for specified environments.

    指定环境重置子程序：
    按严格时序重置课程学习、物理仿真状态、场景实体、重置事件与各子管理器内部缓冲区。
    """
    self.curriculum_manager.compute(env_ids=env_ids)
    self.sim.reset(env_ids)
    self.scene.reset(env_ids)

    # Trigger reset event terms (e.g. domain randomization, initial pose sampling)
    # 触发 reset 模式事件（如位姿重采样、关节角度初始化）
    if "reset" in self.event_manager.available_modes:
      env_step_count = self._sim_step_counter // self.cfg.decimation
      self.event_manager.apply(
        mode="reset", env_ids=env_ids, global_env_step_count=env_step_count
      )

    # NOTE: This is order sensitive / 注意：各管理器重置具有顺序依赖性
    self.extras["log"] = dict()
    # observation manager / 观测管理器
    info = self.observation_manager.reset(env_ids)
    self.extras["log"].update(info)
    # action manager / 动作管理器
    info = self.action_manager.reset(env_ids)
    self.extras["log"].update(info)
    # rewards manager / 奖励管理器
    info = self.reward_manager.reset(env_ids)
    self.extras["log"].update(info)
    # metrics manager / 指标管理器
    info = self.metrics_manager.reset(env_ids)
    self.extras["log"].update(info)
    # curriculum manager / 课程管理器
    info = self.curriculum_manager.reset(env_ids)
    self.extras["log"].update(info)
    # command manager / 指令管理器
    info = self.command_manager.reset(env_ids)
    self.extras["log"].update(info)
    # event manager / 事件管理器
    info = self.event_manager.reset(env_ids)
    self.extras["log"].update(info)
    # termination manager / 终止管理器
    info = self.termination_manager.reset(env_ids)
    self.extras["log"].update(info)
    # reset the episode length buffer / 清零回合累计已进行步数
    self.episode_length_buf[env_ids] = 0
