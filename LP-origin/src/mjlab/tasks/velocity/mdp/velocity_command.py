"""Uniform velocity command generator for locomotion tasks.

统一线速度与角速度指令生成器 (用于足式/轮式机器人移动与强化学习任务):
- 支持在机体坐标系 (Body Frame) 下均匀采样 2D 线速度 $(v_x^b, v_y^b)$ 与偏航角速度 $\omega_z^b$
- 支持航向角追踪控制模式 (Heading Control Mode):
  $$\omega_z^b = \text{clip}(k_{\text{heading}} \cdot \text{wrap\_to\_pi}(\psi_{\text{target}} - \psi_{\text{base}}), \omega_{\min}, \omega_{\max})$$
- 支持静态驻立环境比率 (Standing Environments) 与初始速度扰动注入 (Initial Velocity Randomization)
- 提供与 Viser 交互式 Viewer 集成的实时摇杆 (Joystick GUI) 覆盖控制与 3D 箭头矢量调试可视化
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  wrap_to_pi,
)

if TYPE_CHECKING:
  import viser

  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


class UniformVelocityCommand(CommandTerm):
  """Command generator for uniform linear and angular velocity commands in the body frame.

  机体坐标系下均匀线速度与偏航角速度指令项:
  1. 速度指令采样: 在预设区间内均匀采样 $[v_x, v_y, \omega_z]$。
  2. 航向角闭环控制: 若开启 `heading_command`，则通过比例控制器将期望航向角偏差映射为角速度指令。
  3. 误差指标记录: 累计跟踪速度误差用于 Curriculum 或训练日志监控。
  4. GUI 摇杆接入: 支持通过 Viser Web 交互界面实时覆盖选定环境的速度指令。
  """

  cfg: UniformVelocityCommandCfg

  def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedRlEnv):
    """Initialize the uniform velocity command term.

    初始化均匀速度指令生成器:
    - 校验航向角控制配置的合法性
    - 分配机体指令、航向目标、误差张量及指标张量缓冲
    """
    super().__init__(cfg, env)

    if self.cfg.heading_command and self.cfg.ranges.heading is None:
      raise ValueError("heading_command=True but ranges.heading is set to None.")
    if self.cfg.ranges.heading and not self.cfg.heading_command:
      raise ValueError("ranges.heading is set but heading_command=False.")

    self.robot: Entity = env.scene[cfg.entity_name]

    # Command buffers / 指令与控制状态缓冲区
    # vel_command_b: [num_envs, 3] -> (v_x, v_y, omega_z) in base body frame
    self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
    self.heading_target = torch.zeros(self.num_envs, device=self.device)
    self.heading_error = torch.zeros(self.num_envs, device=self.device)
    self.is_heading_env = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self.is_standing_env = torch.zeros_like(self.is_heading_env)

    # Tracking error metric accumulators / 跟踪误差指标统计
    self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)

    # Set by create_gui() when the viewer is active.
    # Viser GUI 交互手柄
    self._joystick_enabled: viser.GuiCheckboxHandle | None = None
    self._joystick_sliders: list[viser.GuiSliderHandle] = []
    self._joystick_get_env_idx: Callable[[], int] | None = None

  @property
  def command(self) -> torch.Tensor:
    """Return the active velocity commands in body frame [num_envs, 3].

    获取当前机体坐标系下的速度指令张量 [num_envs, 3]: (v_x, v_y, omega_z)。
    """
    return self.vel_command_b

  def _update_metrics(self) -> None:
    """Accumulate velocity tracking errors normalized by command duration.

    更新并累积速度跟踪误差指标:
    - 计算线速度 2D 欧氏误差与偏航角速度绝对值误差
    - 按最大指令重采样步数归一化，用于课程学习与自适应步进评估
    """
    max_command_time = self.cfg.resampling_time_range[1]
    max_command_step = max_command_time / self._env.step_dt
    self.metrics["error_vel_xy"] += (
      torch.norm(
        self.vel_command_b[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2], dim=-1
      )
      / max_command_step
    )
    self.metrics["error_vel_yaw"] += (
      torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2])
      / max_command_step
    )

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    """Resample velocity and heading commands for specified environments.

    为指定环境索引集重新随机采样速度与航向指令:
    1. 均匀采样 $[v_x, v_y, \omega_z]$
    2. 若启用航向控制，采样 $\psi_{\text{target}}$ 并根据 `rel_heading_envs` 判定是否为航向控制环境
    3. 根据 `rel_standing_envs` 标记部分环境为驻立静止环境 (零速度目标)
    4. 根据 `init_velocity_prob` 直接为仿真机器人根节点赋予指令速度 (初速度热启动/速度状态注入)
    """
    r = torch.empty(len(env_ids), device=self.device)
    self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
    self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
    self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)
    if self.cfg.heading_command:
      assert self.cfg.ranges.heading is not None
      self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
      self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
    self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs

    # Initial velocity state warm-start / 初始速度状态注入
    init_vel_mask = r.uniform_(0.0, 1.0) < self.cfg.init_velocity_prob
    init_vel_env_ids = env_ids[init_vel_mask]
    if len(init_vel_env_ids) > 0:
      root_pos = self.robot.data.root_link_pos_w[init_vel_env_ids]
      root_quat = self.robot.data.root_link_quat_w[init_vel_env_ids]
      lin_vel_b = self.robot.data.root_link_lin_vel_b[init_vel_env_ids]
      lin_vel_b[:, :2] = self.vel_command_b[init_vel_env_ids, :2]
      root_lin_vel_w = quat_apply(root_quat, lin_vel_b)
      root_ang_vel_b = self.robot.data.root_link_ang_vel_b[init_vel_env_ids]
      root_ang_vel_b[:, 2] = self.vel_command_b[init_vel_env_ids, 2]
      root_state = torch.cat(
        [root_pos, root_quat, root_lin_vel_w, root_ang_vel_b], dim=-1
      )
      self.robot.write_root_state_to_sim(root_state, init_vel_env_ids)

  def _update_command(self) -> None:
    """Update active commands based on heading control error and standing flags.

    根据航向误差与驻立标记动态更新每步指令:
    - 航向误差: $e_{\psi} = \text{wrap\_to\_pi}(\psi_{\text{target}} - \psi_{\text{robot}})$
    - 角速度映射: $\omega_z = \text{clip}(k_p \cdot e_{\psi}, \omega_{\min}, \omega_{\max})$
    - 驻立环境清零: $v = 0, \omega = 0$
    """
    if self.cfg.heading_command:
      self.heading_error = wrap_to_pi(self.heading_target - self.robot.data.heading_w)
      env_ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
      self.vel_command_b[env_ids, 2] = torch.clip(
        self.cfg.heading_control_stiffness * self.heading_error[env_ids],
        min=self.cfg.ranges.ang_vel_z[0],
        max=self.cfg.ranges.ang_vel_z[1],
      )
    standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
    self.vel_command_b[standing_env_ids, :] = 0.0

  # GUI.

  def create_gui(
    self,
    name: str,
    server: "viser.ViserServer",
    get_env_idx: Callable[[], int],
  ) -> None:
    """Create velocity joystick sliders in the Viser viewer.

    在 Viser 可视化器中创建速度摇杆交互滑块控件:
    - 包含使能复选框、各轴最大值调节滑块与实时指令滑块 (lin_vel_x, lin_vel_y, ang_vel_z)
    - 提供一键归零 (Zero) 按钮
    """
    from viser import Icon

    ranges = self.cfg.ranges

    axes = [
      ("lin_vel_x", ranges.lin_vel_x[1]),
      ("lin_vel_y", ranges.lin_vel_y[1]),
      ("ang_vel_z", ranges.ang_vel_z[1]),
    ]
    sliders: list = []

    with server.gui.add_folder(name.capitalize()):
      enabled = server.gui.add_checkbox("Enable", initial_value=False)

      for label, max_val in axes:
        max_input = server.gui.add_slider(
          f"Max {label}",
          initial_value=max_val,
          step=0.1,
          min=0.1,
          max=10.0,
        )
        slider = server.gui.add_slider(
          label,
          min=-max_val,
          max=max_val,
          step=0.05,
          initial_value=0.0,
        )

        @max_input.on_update
        def _(_ev, _s=slider, _m=max_input) -> None:
          _s.min = -_m.value
          _s.max = _m.value

        sliders.append(slider)

      zero_btn = server.gui.add_button("Zero", icon=Icon.SQUARE_X)

      @zero_btn.on_click
      def _(_) -> None:
        for s in sliders:
          s.value = 0.0

    # Store GUI state for compute() override.
    # 记录 GUI 控件引用以支持 compute() 阶段覆盖指令
    self._joystick_enabled = enabled
    self._joystick_sliders = sliders
    self._joystick_get_env_idx = get_env_idx

  def compute(self, dt: float) -> None:
    """Step command term and apply GUI joystick overrides if active.

    单步推进指令发生器:
    - 执行基类计时器更新与重采样逻辑
    - 若 GUI 摇杆使能，将交互滑块设定值注入对应聚焦环境的机体速度指令
    """
    super().compute(dt)
    if self._joystick_enabled is not None and self._joystick_enabled.value:
      assert self._joystick_get_env_idx is not None
      idx = self._joystick_get_env_idx()
      for i, s in enumerate(self._joystick_sliders):
        self.vel_command_b[idx, i] = s.value

  # Visualization.

  def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
    """Draw velocity command and actual velocity arrows in 3D scene.

    在 3D 仿真视口中绘制期望速度与实际速度三维箭头:
    - 蓝色箭头: 期望机体线速度 (Command Linear Velocity)
    - 绿色箭头: 期望机体偏航角速度 (Command Yaw Rate)
    - 青色箭头: 实际机体线速度 (Actual Linear Velocity)
    - 浅绿箭头: 实际机体偏航角速度 (Actual Yaw Rate)
    """
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return

    cmds = self.command.cpu().numpy()
    base_pos_ws = self.robot.data.root_link_pos_w.cpu().numpy()
    base_quat_w = self.robot.data.root_link_quat_w
    base_mat_ws = matrix_from_quat(base_quat_w).cpu().numpy()
    lin_vel_bs = self.robot.data.root_link_lin_vel_b.cpu().numpy()
    ang_vel_bs = self.robot.data.root_link_ang_vel_b.cpu().numpy()

    scale = self.cfg.viz.scale
    z_offset = self.cfg.viz.z_offset

    for batch in env_indices:
      base_pos_w = base_pos_ws[batch]
      base_mat_w = base_mat_ws[batch]
      cmd = cmds[batch]
      lin_vel_b = lin_vel_bs[batch]
      ang_vel_b = ang_vel_bs[batch]

      # Skip if robot appears uninitialized (at origin).
      # 跳过尚未初始化或位于原点的机器人
      if np.linalg.norm(base_pos_w) < 1e-6:
        continue

      # Helper to transform local to world coordinates.
      # 局部机体坐标到世界坐标系转换闭包: p_w = p_{base} + R_{base} * v_{local}
      def local_to_world(
        vec: np.ndarray, pos: np.ndarray = base_pos_w, mat: np.ndarray = base_mat_w
      ) -> np.ndarray:
        return pos + mat @ vec

      # Command linear velocity arrow (blue).
      # 期望线速度矢量 (蓝色)
      cmd_lin_from = local_to_world(np.array([0, 0, z_offset]) * scale)
      cmd_lin_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([cmd[0], cmd[1], 0])) * scale
      )
      visualizer.add_arrow(
        cmd_lin_from, cmd_lin_to, color=(0.2, 0.2, 0.6, 0.6), width=0.015
      )

      # Command angular velocity arrow (green).
      # 期望偏航角速度矢量 (绿色)
      cmd_ang_from = cmd_lin_from
      cmd_ang_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([0, 0, cmd[2]])) * scale
      )
      visualizer.add_arrow(
        cmd_ang_from, cmd_ang_to, color=(0.2, 0.6, 0.2, 0.6), width=0.015
      )

      # Actual linear velocity arrow (cyan).
      # 实际线速度矢量 (青色)
      act_lin_from = local_to_world(np.array([0, 0, z_offset]) * scale)
      act_lin_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([lin_vel_b[0], lin_vel_b[1], 0])) * scale
      )
      visualizer.add_arrow(
        act_lin_from, act_lin_to, color=(0.0, 0.6, 1.0, 0.7), width=0.015
      )

      # Actual angular velocity arrow (light green).
      # 实际偏航角速度矢量 (浅绿)
      act_ang_from = act_lin_from
      act_ang_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([0, 0, ang_vel_b[2]])) * scale
      )
      visualizer.add_arrow(
        act_ang_from, act_ang_to, color=(0.0, 1.0, 0.4, 0.7), width=0.015
      )


@dataclass(kw_only=True)
class UniformVelocityCommandCfg(CommandTermCfg):
  """Configuration for uniform velocity command generator.

  均匀速度指令生成器配置类:
  - `entity_name`: 目标实体/机器人名称
  - `heading_command`: 是否开启偏航航向角闭环控制
  - `heading_control_stiffness`: 航向角误差比例反馈刚度 $k_p$
  - `rel_standing_envs`: 目标速度强制设为 0 的驻立静止环境占比
  - `rel_heading_envs`: 启用航向角控制的环境在全部环境中的占比
  - `init_velocity_prob`: 重采样时直接将指令速度写入机器人物理状态的概率
  - `ranges`: 速度与航向采样取值区间
  - `viz`: 3D 箭头调试渲染外观参数 (偏移量与缩放系数)
  """

  entity_name: str
  heading_command: bool = False
  heading_control_stiffness: float = 1.0
  rel_standing_envs: float = 0.0
  rel_heading_envs: float = 1.0
  init_velocity_prob: float = 0.0

  @dataclass
  class Ranges:
    """Value sampling intervals for commands.

    速度与航向指令的均匀随机采样区间范围:
    - `lin_vel_x`: 前向线速度区间 $[v_{x,\min}, v_{x,\max}]$ (m/s)
    - `lin_vel_y`: 侧向横移速度区间 $[v_{y,\min}, v_{y,\max}]$ (m/s)
    - `ang_vel_z`: 偏航回转角速度区间 $[\omega_{z,\min}, \omega_{z,\max}]$ (rad/s)
    - `heading`: 绝对航向角目标区间 $[\psi_{\min}, \psi_{\max}]$ (rad)
    """

    lin_vel_x: tuple[float, float]
    lin_vel_y: tuple[float, float]
    ang_vel_z: tuple[float, float]
    heading: tuple[float, float] | None = None

  ranges: Ranges

  @dataclass
  class VizCfg:
    """Visualization configuration for debug arrows.

    调试箭头渲染参数:
    - `z_offset`: 箭头根部相对于基座的垂直偏移高度 (m)
    - `scale`: 箭头长度几何缩放比例系数
    """

    z_offset: float = 0.2
    scale: float = 0.5

  viz: VizCfg = field(default_factory=VizCfg)

  def build(self, env: ManagerBasedRlEnv) -> UniformVelocityCommand:
    """Instantiate the command term for the given environment."""
    return UniformVelocityCommand(self, env)

  def __post_init__(self):
    """Validate consistency between heading command flag and range configuration."""
    if self.heading_command and self.ranges.heading is None:
      raise ValueError(
        "The velocity command has heading commands active (heading_command=True) but "
        "the `ranges.heading` parameter is set to None."
      )
