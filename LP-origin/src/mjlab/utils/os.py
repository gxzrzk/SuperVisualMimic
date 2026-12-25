"""Operating system, file system, and model checkpoint management utilities.

操作系统、文件系统与检查点管理工具模块 (OS & Checkpoint Utilities)
------------------------------------------------------------------
提供文件读取、YAML 序列化以及模型权重检查点 (Checkpoint) 的检索与云端同步：
1. `update_assets`: 扫描本地目录读取网格 OBJ/STL/PNG 资产为二进制字节，用于 MuJoCo VFS (虚拟文件系统)
2. `dump_yaml`: 将 Python 字典序列化导出为标准 YAML 配置文件
3. `get_checkpoint_path`: 通过正则表达式正则匹配本地日志目录中最新/指定轮次的权重文件 (`model_*.pt`)
4. `get_wandb_checkpoint_path`: 从 Weights & Biases (W&B) 在线运行记录中自动查询、下载并本地缓存模型检查点
"""

import re
from pathlib import Path
from typing import Any, Dict

import yaml


def update_assets(
  assets: Dict[str, Any],
  path: str | Path,
  meshdir: str | None = None,
  glob: str = "*",
  recursive: bool = False,
):
  """Update assets dictionary with files from a directory.

  从指定文件目录中读取网格与贴图资源，并以二进制流填充到 assets 虚拟字典中。

  Args:
    assets: Dictionary to update with file contents. Keys are asset paths, values are
      file contents as bytes. 目标资产字典。
    path: Path to directory containing asset files. 资产源目录。
    meshdir: Optional mesh directory prefix, typically `spec.meshdir`. If provided,
      will be prepended to asset keys. 网格前缀路径。
    glob: Glob pattern for file matching. Defaults to "*" (all files). 文件匹配通配符。
    recursive: If True, recursively search subdirectories. 是否递归检索子文件夹。
  """
  for f in Path(path).glob(glob):
    if f.is_file():
      asset_key = f"{meshdir}/{f.name}" if meshdir else f.name
      assets[asset_key] = f.read_bytes()
    elif f.is_dir() and recursive:
      update_assets(assets, f, meshdir, glob, recursive)


def dump_yaml(filename: Path, data: Dict, sort_keys: bool = False) -> None:
  """Saves data to a YAML file.

  将字典数据持久化写入 YAML 文件。

  Args:
      filename: The path to the YAML file. 目标文件路径。
      data: The data to save. Must be a dictionary. 待保存的字典。
      sort_keys: Whether to sort the keys in the YAML file. 是否排序键名。
  """
  if not filename.suffix:
    filename = filename.with_suffix(".yaml")
  filename.parent.mkdir(parents=True, exist_ok=True)
  with open(filename, "w") as f:
    yaml.dump(data, f, sort_keys=sort_keys)


def get_checkpoint_path(
  log_path: Path,
  run_dir: str = ".*",
  checkpoint: str = ".*",
  sort_alpha: bool = True,
) -> Path:
  """Get path to model checkpoint in input directory.

  在本地训练日志目录中检索符合正则模式的最优/最新检查点路径：
  `<log_path>/<run_dir>/<checkpoint>`。

  If `run_dir` and `checkpoint` are regex expressions, then the most recent
  (highest alphabetical order) run and checkpoint are selected. To disable this
  behavior, set `sort_alpha` to `False`.
  """
  if not log_path.exists():
    raise ValueError(f"Log path does not exist: {log_path}")
  # Exclude wandb_checkpoints directory which is used for caching downloaded checkpoints.
  runs = [
    log_path / run.name
    for run in log_path.iterdir()
    if run.is_dir() and run.name != "wandb_checkpoints" and re.match(run_dir, run.name)
  ]
  if len(runs) == 0:
    raise ValueError(f"No run directories found in {log_path} matching '{run_dir}'")
  if sort_alpha:
    runs.sort()
  else:
    runs = sorted(runs, key=lambda p: p.stat().st_mtime)
  run_path = runs[-1]

  model_checkpoints = [
    f.name for f in run_path.iterdir() if re.match(checkpoint, f.name)
  ]
  if len(model_checkpoints) == 0:
    raise ValueError(f"No checkpoint found in {run_path} matching {checkpoint}")
  model_checkpoints.sort(key=lambda m: f"{m:0>15}")
  checkpoint_file = model_checkpoints[-1]
  return run_path / checkpoint_file


def get_wandb_checkpoint_path(
  log_path: Path, run_path: Path, checkpoint_name: str | None = None
) -> tuple[Path, bool]:
  """Get checkpoint path from wandb, downloading if needed.

  从 Weights & Biases (W&B) 远程拉取模型检查点文件，若已缓存则直接复用。

  Returns:
    Tuple of (checkpoint_path, was_cached). 权重路径与是否命中缓存标志。
  """
  import wandb

  # Extract run_id from path (e.g., "entity/project/run_id" -> "run_id").
  run_id = str(run_path).split("/")[-1]
  download_dir = log_path / "wandb_checkpoints" / run_id

  # Query wandb API to find the latest checkpoint.
  api = wandb.Api()
  wandb_run = api.run(str(run_path))
  files = [
    file.name for file in wandb_run.files() if re.match(r"^model_\d+\.pt$", file.name)
  ]
  if checkpoint_name is None:
    checkpoint_file = max(files, key=lambda x: int(x.split("_")[1].split(".")[0]))
  else:
    if checkpoint_name not in files:
      raise ValueError(
        f"Checkpoint '{checkpoint_name}' not found in run {run_path}."
        f" Available: {files}"
      )
    checkpoint_file = checkpoint_name

  checkpoint_path = download_dir / checkpoint_file

  # If this checkpoint is not cached locally, download it.
  was_cached = checkpoint_path.exists()
  if not was_cached:
    download_dir.mkdir(parents=True, exist_ok=True)
    wandb_file = wandb_run.file(str(checkpoint_file))
    wandb_file.download(str(download_dir), replace=True)

  return checkpoint_path, was_cached
