"""Tests for native viewer custom action dispatch / 原生 MuJoCo 查看器动作分发机制测试.

本测试模块验证基于 GLFW/MuJoCo 原生窗口的查看器（NativeMujocoViewer）动作事件派发逻辑：
- 切换动作分发（Toggle Actions）：曲线绘制开/关（`TOGGLE_PLOTS`）、调试可视化标记开/关（`TOGGLE_DEBUG_VIS`）、全多环境视口显示（`TOGGLE_SHOW_ALL_ENVS`）；
- 环境索引切换动作（Cycle Environments）：上一个/下一个聚焦观察环境（`PREV_ENV` / `NEXT_ENV`）并在边界处循环回绕（Wrap-around）。
"""

from __future__ import annotations

from unittest.mock import MagicMock

from mjlab.viewer.base import ViewerAction
from mjlab.viewer.native.viewer import NativeMujocoViewer


def _make_viewer(num_envs: int = 3) -> NativeMujocoViewer:
  """Create a mock NativeMujocoViewer instance.
  
  构造带有预设并行环境数量的 NativeMujocoViewer 虚拟测试实例。
  """
  env = MagicMock()
  env.cfg.viewer.env_idx = 0
  env.unwrapped.num_envs = num_envs
  return NativeMujocoViewer(env, MagicMock())


def test_toggle_actions_dispatch_by_action_enum():
  """Test toggling plot, debug vis, and all-envs visualization flags.
  
  测试各类布尔状态切换动作通过 ViewerAction 枚举进行分发并翻转查看器内部标志。
  """
  v = _make_viewer()

  # Toggle real-time performance plots / 切换实时性能曲线绘制
  assert not v._show_plots
  assert v._handle_custom_action(ViewerAction.TOGGLE_PLOTS, None)
  assert v._show_plots

  # Toggle debug visualization / 切换调试几何可视化元素
  assert v._show_debug_vis
  assert v._handle_custom_action(ViewerAction.TOGGLE_DEBUG_VIS, None)
  assert not v._show_debug_vis

  # Toggle all-environments rendering / 切换全部环境同时渲染
  assert not v._show_all_envs
  assert v._handle_custom_action(ViewerAction.TOGGLE_SHOW_ALL_ENVS, None)
  assert v._show_all_envs


def test_prev_next_env_actions_wrap_and_succeed():
  """Test switching active observed environment wraps around boundaries.
  
  测试 PREV_ENV 与 NEXT_ENV 动作在首尾环境索引之间的循环回绕机制（如 0 -> 2 -> 0）。
  """
  v = _make_viewer(num_envs=3)
  v.env_idx = 0

  # Previous from 0 wraps to 2 / 索引 0 向前切换回绕至 2
  assert v._handle_custom_action(ViewerAction.PREV_ENV, None)
  assert v.env_idx == 2

  # Next from 2 wraps to 0 / 索引 2 向后切换回绕至 0
  assert v._handle_custom_action(ViewerAction.NEXT_ENV, None)
  assert v.env_idx == 0
