"""Visualize NaN dump states in Viser.

在 Viser Web 端可视化分析仿真物理数值爆炸 (NaN Dump) 现场转储状态。
加载转储文件（.npz 状态快照 + .mjb 编译模型），提供时间步滑块逐帧回溯分析导致 NaN 崩溃的异常动作或接触力。

Example:
  uv run viz-nan /tmp/mjlab/nan_dumps/nan_dump_20251014_095857.npz
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import tyro
import viser

import mjlab
from mjlab.viewer.viser import ViserMujocoScene


class NanDumpViewer:
  """Viewer for NaN dump files.

  NaN 数值转储交互式可视化器。
  """

  def __init__(self, dump_path: str | Path):
    """Load NaN dump file, compiled MuJoCo model, and initialize Viser server.

    加载 NaN 转储 npz 文件与 mjb 二进制模型，提取发生数值爆炸的环境索引与历史帧序列。
    """
    self.dump_path = Path(dump_path)
    self.output_dir = self.dump_path.parent

    print(f"Loading NaN dump from: {self.dump_path}")
    self.dump = np.load(self.dump_path, allow_pickle=True)
    self.metadata = self.dump["_metadata"].item()

    model_file = self.output_dir / self.metadata["model_file"]
    print(f"Loading model from: {model_file}")
    self.model = mujoco.MjModel.from_binary_path(str(model_file))
    self.data = mujoco.MjData(self.model)

    self.state_keys = sorted(
      [k for k in self.dump.keys() if k.startswith("states_step_")],
      key=lambda x: int(x.split("_")[-1]),
    )
    self.num_steps = len(self.state_keys)
    self.num_envs_dumped = self.metadata["num_envs_dumped"]
    self.dumped_env_ids = self.metadata["dumped_env_ids"]

    print("\nDump info:")
    print(f"  Total environments: {self.metadata['num_envs_total']}")
    print(f"  Dumped environments: {self.num_envs_dumped}")
    print(f"  Dumped env IDs: {self.dumped_env_ids}")
    print(f"  NaN detected in envs: {self.metadata['nan_env_ids']}")
    print(f"  Buffer size: {self.num_steps} steps")
    print(f"  State size: {self.metadata['state_size']}")

    self.server = viser.ViserServer(label="NaN Dump Viewer")
    self.current_step = 0
    self.current_env = 0
    self.scene = ViserMujocoScene.create(self.server, self.model, num_envs=1)

  def setup(self) -> None:
    """Setup the viewer GUI and scene.

    配置 Viser 前端控件：回放步长滑块、环境编号滑块与场景渲染设置。
    """
    self.info_html = self.server.gui.add_html(self._get_info_html())

    with self.server.gui.add_folder("Playback"):
      self.step_slider = self.server.gui.add_slider(
        "Step",
        min=0,
        max=self.num_steps - 1,
        step=1,
        initial_value=0,
        hint=f"Scrub through {self.num_steps} captured states",
      )

      @self.step_slider.on_update
      def _(_) -> None:
        self.current_step = int(self.step_slider.value)
        self._update_state()

      if self.num_envs_dumped > 1:
        self.env_slider = self.server.gui.add_slider(
          "Environment",
          min=0,
          max=self.num_envs_dumped - 1,
          step=1,
          initial_value=0,
          hint=f"Select environment (0-{self.num_envs_dumped - 1})",
        )

        @self.env_slider.on_update
        def _(_) -> None:
          self.current_env = int(self.env_slider.value)
          self._update_state()

    # Add standard visualization options (hide debug viz control since no env).
    self.scene.create_visualization_gui(show_debug_viz_control=False)

    # Initial state update.
    self._update_state()

  def _get_info_html(self) -> str:
    """Generate info HTML.

    生成包含当前步长、环境 ID 与 NaN 状态警示的 HTML 状态卡片。
    """
    nan_env_ids = self.metadata["nan_env_ids"]
    nan_env_str = ", ".join(str(e) for e in nan_env_ids[:10])
    if len(nan_env_ids) > 10:
      nan_env_str += "..."

    step_name = self.state_keys[self.current_step]
    step_num = int(step_name.split("_")[-1])

    actual_env_id = self.dumped_env_ids[self.current_env]
    is_nan_env = actual_env_id in nan_env_ids
    nan_indicator = "⚠️ NaN Detected" if is_nan_env else "✓ Clean"

    return f"""
      <div style="font-size: 0.85em; line-height: 1.25; padding: 0 1em 0.5em 1em;">
        <strong>Step:</strong> {step_num}<br/>
        <strong>Environment:</strong> {actual_env_id}<br/>
        <strong>Status:</strong> {nan_indicator}<br/>
        <strong>NaN envs:</strong> {nan_env_str}
      </div>
    """

  def _update_state(self) -> None:
    """Update the visualization to show the current state.

    从转储数据中提取当前环境与时间步的状态向量，通过 mj_setState 注入 MuJoCo 并执行正向运动学计算更新画面。
    """
    state_key = self.state_keys[self.current_step]
    states = self.dump[state_key]
    state = states[self.current_env]

    # Set state and compute derived quantities.
    mujoco.mj_setState(self.model, self.data, state, mujoco.mjtState.mjSTATE_PHYSICS)
    mujoco.mj_forward(self.model, self.data)

    # Update scene from single-environment MuJoCo data.
    self.scene.update_from_mjdata(self.data)

    # Update info display.
    self.info_html.content = self._get_info_html()

  def run(self) -> None:
    """Run the viewer (blocks until server is stopped).

    启动服务器事件循环（阻塞运行直到用户中断退出）。
    """
    print("\nUse the sliders to scrub through states.")
    print("Press Ctrl+C to exit.")

    try:
      while True:
        import time

        # Check if visualization settings changed and need a refresh.
        if self.scene.needs_update:
          self.scene.refresh_visualization()

        time.sleep(0.1)
    except KeyboardInterrupt:
      print("\nShutting down...")
      self.server.stop()


def run_viewer(dump_path: tyro.conf.Positional[str]):
  """View NaN dump states in Viser.

  启动 Viser 可视化器展示 NaN 转储状态。

  Args:
    dump_path: Path to nan_dump_TIMESTAMP.npz file.
               转储文件路径。
  """
  viewer = NanDumpViewer(dump_path)
  viewer.setup()
  viewer.run()


def main():
  """CLI entry point for viz-nan command.

  viz-nan 命令行主入口。
  """
  tyro.cli(run_viewer, description=__doc__, config=mjlab.TYRO_FLAGS)


if __name__ == "__main__":
  main()
