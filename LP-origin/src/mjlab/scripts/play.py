"""Script to play RL agent with RSL-RL.
使用 RSL-RL 进行强化学习策略推理与可视化播放的脚本。

本脚本支持：
1. 加载本地检查点 (.pt) 或通过 Weights & Biases (W&B) 自动拉取/缓存模型权重。
2. 支持三种智能体推理模式：trained (预训练策略网络)、zero (零动作恒定输出)、random (随机动作采样)。
3. 提供双视图后端支持：原生 GLFW 交互窗口 (NativeMujocoViewer) 或基于 Web 的三维可视化流 (ViserPlayViewer)。
4. 交互式键盘控制与在线扰动：支持键盘速度指令、目标点导航及实时拖拽障碍物 (KEYBOARD_CONTROL=2)。
"""

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Literal

import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.raycast_occlusion import disable_raycast_near_occlusion
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import get_wandb_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer


@dataclass(frozen=True)
class PlayConfig:
  """Configuration parameters for the play script.
  策略回放运行时的参数配置类。
  """
  agent: Literal["zero", "random", "trained"] = "trained"
  """Agent control mode: 'trained' (neural policy), 'zero' (zeros action), 'random' (uniform random).
  智能体控制模式：'trained' (神经网络策略), 'zero' (全零动作), 'random' ([-1, 1] 均匀随机动作)。
  """
  wandb_run_path: str | None = None
  """W&B run path in format 'entity/project/run_id' for downloading checkpoints.
  W&B 运行路径 (格式为 'entity/project/run_id')，用于从云端同步模型检查点。
  """
  wandb_checkpoint_name: str | None = None
  """Optional checkpoint name within the W&B run to load (e.g. 'model_4000.pt').
  W&B 运行中要加载的指定检查点文件名 (例如 'model_4000.pt')。
  """
  checkpoint_file: str | None = None
  """Path to a local checkpoint file (.pt). If provided, overrides wandb_run_path.
  本地模型权重文件路径 (.pt)。若指定则优先于 W&B 下载。
  """
  num_envs: int | None = None
  """Number of parallel simulation environments to override.
  覆盖默认的并行仿真环境实例数量。
  """
  device: str | None = None
  """Computation device for inference ('cuda:0', 'cpu', etc.).
  推理计算设备 ('cuda:0'、'cpu' 等)。
  """
  video: bool = False
  """Whether to record video of the playback session.
  是否录制策略运行过程的 RGB 视频。
  """
  video_length: int = 200
  """Length of recorded video in simulation steps.
  录制视频的仿真时间步总长度 (steps)。
  """
  video_height: int | None = None
  """Offscreen render camera frame height in pixels.
  离屏渲染相机的画面高度 (像素)。
  """
  video_width: int | None = None
  """Offscreen render camera frame width in pixels.
  离屏渲染相机的画面宽度 (像素)。
  """
  camera: int | str | None = None
  """Camera name or ID for video recording or rendering.
  用于录制或渲染的主相机名称或索引 ID。
  """
  viewer: Literal["auto", "native", "viser"] = "auto"
  """Viewer backend: 'native' (GLFW window), 'viser' (web browser), or 'auto' (native if display exists).
  视图渲染后端：'native' (MuJoCo GLFW 本地窗口), 'viser' (Web 浏览器), 'auto' (存在显示环境时首选 native)。
  """
  no_terminations: bool = False
  """Disable all termination conditions (useful for viewing with dummy agents).
  禁用所有环境终止/早停重置条件 (便于长时间观察或调试 Dummy 动作)。
  """
  disable_raycast_near_occlusion: bool = False
  """Disable task-configured near-field raycast occlusion randomization.
  禁用任务中配置的近场射线遮挡 (Raycast Occlusion) 域随机化，恢复全透视感知。
  """


# Prefix for identifying manually draggable obstacle entities in the scene.
# 用于在仿真场景实体中识别可手动拖拽交互障碍物的前缀标识符。
_MANUAL_PLAY_OBSTACLE_ENTITY_PREFIX = "manual_obstacle"


def _compose_overlay_callbacks(
  *callbacks: Callable[[], tuple[str, str] | None] | None,
) -> Callable[[], tuple[str, str] | None] | None:
  """Compose multiple HUD overlay callbacks into a single combined callback.
  将多个 HUD 界面文本覆层回调函数聚合成单一组合回调。

  Args:
    *callbacks: Overlay generators returning (labels, values) tuples or None.
      返回 (labels, values) 文本元组或 None 的覆层生成函数。

  Returns:
    A unified callback function combining all active HUD sections, or None.
    聚合后的覆层回调函数；若无有效回调则返回 None。
  """
  valid_callbacks = [callback for callback in callbacks if callback is not None]
  if not valid_callbacks:
    return None

  def composed() -> tuple[str, str] | None:
    sections: list[tuple[str, str]] = []
    for callback in valid_callbacks:
      section = callback()
      if section is not None:
        sections.append(section)

    if not sections:
      return None
    if len(sections) == 1:
      return sections[0]

    labels = "\n\n".join(section[0] for section in sections)
    values = "\n\n".join(section[1] for section in sections)
    return labels, values

  return composed


def _build_manual_obstacle_overlay_callback(
  env: RslRlVecEnvWrapper,
) -> Callable[[], tuple[str, str] | None] | None:
  """Build an overlay callback displaying positions and hotkeys for manual draggable obstacles.
  构建 HUD 状态覆层回调：显示可拖拽障碍物的世界坐标位置与交互操作快捷键。

  Args:
    env: The wrapped vectorized environment.
      向量化仿真环境封装对象。

  Returns:
    Overlay callback function, or None if no manual obstacles are in the scene.
    覆层回调函数；若当前场景中未包含手动障碍物实体则返回 None。
  """
  real_env = env.unwrapped
  obstacle_names = sorted(
    name
    for name in real_env.scene.entities
    if name.startswith(_MANUAL_PLAY_OBSTACLE_ENTITY_PREFIX)
  )
  if not obstacle_names:
    return None

  def overlay() -> tuple[str, str]:
    obstacle_positions = []
    for obstacle_name in obstacle_names:
      obstacle = real_env.scene[obstacle_name]
      obstacle_pos = obstacle.data.root_link_pos_w[0].detach().cpu().tolist()
      display_name = obstacle_name.removeprefix(
        f"{_MANUAL_PLAY_OBSTACLE_ENTITY_PREFIX}_"
      )
      obstacle_positions.append(
        f"{display_name.upper()}: {obstacle_pos[0]:+.2f}, {obstacle_pos[1]:+.2f}, {obstacle_pos[2]:+.2f}"
      )

    labels = (
      "Manual Obstacles\n"
      "----------------\n"
      "Mode\n"
      "Draggable\n"
      "Static\n"
      "Select\n"
      "Move XY\n"
      "Move Plane\n"
      "Rotate\n"
      "Reset\n"
      "Markers\n"
      "Obstacle XYZ"
    )
    values = (
      "\n"
      "\n"
      "KEYBOARD_CONTROL=2\n"
      "A and B only\n"
      "Terrain pillars/walls/rough tiles\n"
      "Left double-click obstacle\n"
      "Ctrl+Shift+Right drag\n"
      "Ctrl+Right drag\n"
      "Ctrl+Left drag\n"
      "Enter\n"
      "A=yellow top marker, B=magenta top marker\n" + "\n".join(obstacle_positions)
    )
    return labels, values

  return overlay


def run_play(task_id: str, cfg: PlayConfig):
  """Execute playback loop for the specified task and configuration.
  执行指定任务与配置下的策略回放主循环。

  流程：
  1. 初始化 PyTorch 后端与计算设备。
  2. 加载环境与强化学习策略配置 (可动态关闭近场射线遮挡与终止条件)。
  3. 获取模型权重文件 (本地 .pt 或通过 W&B 云端自动同步)。
  4. 构建向量化环境 (ManagerBasedRlEnv 及 RslRlVecEnvWrapper)。
  5. 实例化推理策略：Trained (MjlabOnPolicyRunner)、PolicyZero 或 PolicyRandom。
  6. 检测交互控制模式 (KEYBOARD_CONTROL=1 目标/速度导航，KEYBOARD_CONTROL=2 障碍物拖拽)。
  7. 启动可视化视图 (Native GLFW 或 Viser Web) 并开启主循环。

  Args:
    task_id: Unique task identifier in the task registry.
      任务注册表中的任务唯一标识符 (例如 'Mjlab-G1-Flat-v0')。
    cfg: Command-line play configuration.
      策略回放运行时的参数配置对象。
  """
  configure_torch_backends()

  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  # Load environment and agent configurations.
  # 加载环境配置 (play=True 启用回放特定参数) 与强化学习策略配置。
  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)

  # Optionally disable near-field raycast occlusion domain randomization.
  # 可选：关闭近场射线遮挡域随机化。
  if cfg.disable_raycast_near_occlusion:
    disabled_groups = disable_raycast_near_occlusion(env_cfg)
    if disabled_groups:
      disabled_names = ", ".join(disabled_groups)
      print(
        "[INFO] Disabled raycast near-occlusion DR for "
        f"observation groups: {disabled_names}"
      )
    else:
      print(
        "[WARN] --disable-raycast-near-occlusion was requested, "
        "but no task-configured near-occlusion params were found."
      )

  DUMMY_MODE = cfg.agent in {"zero", "random"}
  TRAINED_MODE = not DUMMY_MODE

  # Disable terminations if requested (useful for indefinite free-roam observation).
  # 若用户要求禁用终止条件，清空终止项字典以防止跌倒或越界重置。
  if cfg.no_terminations:
    env_cfg.terminations = {}
    print("[INFO]: Terminations disabled")

  log_dir: Path | None = None
  resume_path: Path | None = None
  if TRAINED_MODE:
    # Resolve checkpoint from local path or W&B run.
    # 解析模型检查点权重路径：优先读取本地 checkpoint_file，否则从 W&B 拉取。
    log_root_path = (Path("logs") / "rsl_rl" / agent_cfg.experiment_name).resolve()
    if cfg.checkpoint_file is not None:
      resume_path = Path(cfg.checkpoint_file)
      if not resume_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")
      print(f"[INFO]: Loading checkpoint: {resume_path.name}")
    else:
      if cfg.wandb_run_path is None:
        raise ValueError(
          "`wandb_run_path` is required when `checkpoint_file` is not provided."
        )
      resume_path, was_cached = get_wandb_checkpoint_path(
        log_root_path, Path(cfg.wandb_run_path), cfg.wandb_checkpoint_name
      )
      # Extract run_id and checkpoint name from path for display.
      # 提取 run_id 和 checkpoint 名称以供终端日志显示。
      run_id = resume_path.parent.name
      checkpoint_name = resume_path.name
      cached_str = "cached" if was_cached else "downloaded"
      print(
        f"[INFO]: Loading checkpoint: {checkpoint_name} (run: {run_id}, {cached_str})"
      )
    log_dir = resume_path.parent

  # Override environment numbers and camera resolution if specified.
  # 覆盖环境数量与离屏渲染分辨率设置。
  if cfg.num_envs is not None:
    env_cfg.scene.num_envs = cfg.num_envs
  if cfg.video_height is not None:
    env_cfg.viewer.height = cfg.video_height
  if cfg.video_width is not None:
    env_cfg.viewer.width = cfg.video_width

  render_mode = "rgb_array" if (TRAINED_MODE and cfg.video) else None
  if cfg.video and DUMMY_MODE:
    print(
      "[WARN] Video recording with dummy agents is disabled (no checkpoint/log_dir)."
    )
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)

  # Attach video recorder wrapper if recording is enabled.
  # 若启用视频录制，包装 VideoRecorder 并在指定步长触发录屏。
  if TRAINED_MODE and cfg.video:
    print("[INFO] Recording videos during play")
    assert log_dir is not None  # log_dir is set in TRAINED_MODE block
    env = VideoRecorder(
      env,
      video_folder=log_dir / "videos" / "play",
      step_trigger=lambda step: step == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )

  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  if DUMMY_MODE:
    # Setup dummy zero or uniform random policy.
    # 设置全零动作策略或均匀随机策略。
    action_shape: tuple[int, ...] = env.unwrapped.action_space.shape
    if cfg.agent == "zero":

      class PolicyZero:
        """Constant zero-action policy.
        恒全零动作测试策略。
        """
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return torch.zeros(action_shape, device=env.unwrapped.device)

      policy = PolicyZero()
    else:

      class PolicyRandom:
        """Uniform random action policy sampled from [-1, 1].
        均匀随机动作策略，采样于 [-1, 1] 区间。
        """
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return 2 * torch.rand(action_shape, device=env.unwrapped.device) - 1

      policy = PolicyRandom()
  else:
    # Load trained neural network actor from checkpoint.
    # 从检查点加载神经网络 Actor 策略模型并置于推理模式。
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(
      str(resume_path), load_cfg={"actor": True}, strict=True, map_location=device
    )
    policy = runner.get_inference_policy(device=device)

  # Handle "auto" viewer selection.
  # 处理 viewer 模式的自动推断：存在 DISPLAY 或 WAYLAND_DISPLAY 时选择 native，否则回退到 viser。
  if cfg.viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved_viewer = "native" if has_display else "viser"
    del has_display
  else:
    resolved_viewer = cfg.viewer

  # Check if keyboard control is enabled and get the keyboard command term.
  # 检查是否启用了键盘交互控制，并从命令管理器中挂载键盘按键回调。
  key_callback = None
  overlay_callback = None
  manual_obstacle_overlay = _build_manual_obstacle_overlay_callback(env)
  from mjlab.tasks.velocity.mdp.keyboard_command import get_keyboard_control_mode

  keyboard_control_mode = get_keyboard_control_mode()
  if keyboard_control_mode is not None:
    # Try to get the keyboard command from command manager.
    # Supports: KeyboardVelocityCommand, KeyboardGoalTrackingCommand,
    # KeyboardCircularGoalTrackingCommand
    # 尝试从命令管理器中获取键盘控制项。
    from mjlab.tasks.velocity.mdp import KeyboardVelocityCommand
    from mjlab.tasks.velocity.mdp.keyboard_command import (
      KeyboardCircularGoalTrackingCommand,
      KeyboardGoalTrackingCommand,
    )

    real_env = env.unwrapped
    if hasattr(real_env, "command_manager"):
      for term in real_env.command_manager._terms.values():
        if isinstance(
          term,
          (
            KeyboardVelocityCommand,
            KeyboardGoalTrackingCommand,
            KeyboardCircularGoalTrackingCommand,
          ),
        ):
          key_callback = term.handle_key
          print(
            f"[INFO] Keyboard control callback registered with viewer "
            f"({type(term).__name__})."
          )
          break
      if key_callback is None:
        print("[WARN] KEYBOARD_CONTROL enabled but no keyboard command term found.")

  if keyboard_control_mode == 2 and manual_obstacle_overlay is None:
    print(
      "[WARN] KEYBOARD_CONTROL=2 requested, but this task does not expose a "
      "manual play obstacle. Falling back to keyboard goal control only."
    )

  if manual_obstacle_overlay is not None:
    print(
      "[INFO] Manual obstacles enabled. Only the dedicated A/B draggable "
      "obstacles can be moved; terrain-generated obstacles remain static. "
      "Left-double-click an obstacle, then use Ctrl+Shift+right-drag to move "
      "it in the ground plane."
    )

  # Check for FixedSequentialGoalCommand to enable overlay display
  # 检查场景是否配置了顺序固定目标指令，挂载目标跟踪 HUD 覆层信息。
  from mjlab.tasks.velocity.mdp.reachable_goal_command import FixedSequentialGoalCommand

  real_env = env.unwrapped
  if hasattr(real_env, "command_manager"):
    for term in real_env.command_manager._terms.values():
      if isinstance(term, FixedSequentialGoalCommand):
        # Create overlay callback using the command term's method
        overlay_callback = term.get_overlay_info
        print("[INFO] Goal tracking overlay enabled for FixedSequentialGoalCommand.")
        break

  # Merge all HUD overlay callbacks together.
  # 聚合所有活跃的 HUD 界面覆层回调。
  overlay_callback = _compose_overlay_callbacks(
    overlay_callback,
    manual_obstacle_overlay,
  )

  if manual_obstacle_overlay is not None and resolved_viewer != "native":
    raise RuntimeError(
      "KEYBOARD_CONTROL=2 manual obstacle dragging requires the native MuJoCo "
      "viewer. Re-run with a local display or pass --viewer native."
    )

  # Launch selected viewer loop.
  # 启动选定的视图主循环。
  if resolved_viewer == "native":
    NativeMujocoViewer(
      env, policy, key_callback=key_callback, overlay_callback=overlay_callback
    ).run()
  elif resolved_viewer == "viser":
    if key_callback is not None:
      print("[WARN] Keyboard control is not supported with Viser viewer.")
    ViserPlayViewer(env, policy).run()
  else:
    raise RuntimeError(f"Unsupported viewer backend: {resolved_viewer}")

  env.close()


def main():
  """CLI entry point for the play script.
  策略回放脚本的命令行主入口函数。

  利用 tyro 库实现两阶段参数解析：
  1. 首先解析位置参数 task_id (从 mjlab.tasks 注册表中动态校验)。
  2. 随后解析剩余命令行参数并注入 PlayConfig 数据类对象。
  """
  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  # Parse the rest of the arguments + allow overriding env_cfg and agent_cfg.
  agent_cfg = load_rl_cfg(chosen_task)

  args = tyro.cli(
    PlayConfig,
    args=remaining_args,
    default=PlayConfig(),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args, agent_cfg

  run_play(chosen_task, args)


if __name__ == "__main__":
  main()
