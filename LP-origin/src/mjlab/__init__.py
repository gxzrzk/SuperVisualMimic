"""mjlab package root initialization.

mjlab 仿真开发包根目录初始化模块
--------------------------------
提供全局环境与第三方库的运行时初始化：
1. `MJLAB_SRC_PATH`: mjlab 源码根目录路径
2. `TYRO_FLAGS`: CLI 命令行参数解析器 tyro 的通用全局标志（扁平帮助文档、禁用隐式布尔翻转、Python 集合语法解析）
3. `_configure_warp()`: 全局配置 NVIDIA Warp 显存与编译选项（禁用反向传播图记录以降低显存开销、控制编译日志详细度）
4. `_configure_mediapy()`: 自动绑定 imageio-ffmpeg 二进制路径，用于离屏高质量视频渲染与录制
5. `_import_registered_packages()`: 通过 Python entry_points 自动发现并注册第三方/扩展任务包 (group: 'mjlab.tasks')
"""

import os
from importlib.metadata import entry_points
from pathlib import Path

import tyro
import warp as wp

MJLAB_SRC_PATH: Path = Path(__file__).parent
"""mjlab 源码根目录绝对路径。"""

TYRO_FLAGS = (
  # Don't let users switch between types in unions. This produces a simpler CLI
  # with flatter helptext, at the cost of some flexibility. Type changes can
  # just be done in code.
  # 避免联合类型子命令切换，生成扁平清晰的 CLI 帮助信息
  tyro.conf.AvoidSubcommands,
  # Disable automatic flag conversion (e.g., use `--flag False` instead of
  # `--no-flag` for booleans).
  # 关闭布尔标志自动转换，统一使用 `--flag False` 显式传参
  tyro.conf.FlagConversionOff,
  # Use Python syntax for collections: --tuple (1,2,3) instead of --tuple 1 2 3.
  # Helps with wandb sweep compatibility: https://brentyi.github.io/tyro/wandb_sweeps/
  # 集合参数使用原生 Python 字面量语法（元组/列表），天然兼容 Weights & Biases 超参搜索 Sweeps
  tyro.conf.UsePythonSyntaxForLiteralCollections,
)


def _configure_warp() -> None:
  """Configure Warp globally for mjlab.

  全局配置 NVIDIA Warp 运行时选项：
  - 禁用自动求导反向图 (enable_backward=False)，大幅节省 GPU 显存
  - 通过环境变量 MJLAB_WARP_QUIET 灵活控制 JIT 内核编译日志输出
  """
  wp.config.enable_backward = False

  # Keep warp verbose by default to show kernel compilation progress.
  # Override with MJLAB_WARP_QUIET=1 environment variable if needed.
  quiet = os.environ.get("MJLAB_WARP_QUIET", "0").lower() in ("1", "true", "yes")
  wp.config.quiet = quiet


def _import_registered_packages() -> None:
  """Auto-discover and import packages registered via entry points.

  自动发现并动态导入通过 setup.py / pyproject.toml 注册的外部任务扩展包。
  Looks for packages registered under the 'mjlab.tasks' entry point group.
  Each discovered package is imported, which allows it to register custom
  environments with gymnasium.
  """
  mjlab_tasks = entry_points().select(group="mjlab.tasks")
  for entry_point in mjlab_tasks:
    try:
      entry_point.load()
    except Exception as e:
      print(f"[WARN] Failed to load task package {entry_point.name}: {e}")


def _configure_mediapy() -> None:
  """Point mediapy at the bundled imageio-ffmpeg binary.

  为 mediapy 视频处理库自动绑定 ffmpeg 执行文件路径。
  """
  import imageio_ffmpeg
  import mediapy

  mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())


_configure_warp()
_configure_mediapy()
_import_registered_packages()
