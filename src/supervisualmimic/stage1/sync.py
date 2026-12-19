"""Retry an offline Stage 1 upload after the training process has closed its run."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import wandb


def sync(directory: Path) -> bool:
  info = json.loads((directory / "wandb.json").read_text())
  if info["mode"] != "offline":
    return True
  offline = Path(info["directory"])
  if not (offline / f"run-{info['id']}.wandb").is_file():
    print(f"[WARNING] No offline W&B data in {offline}")
    return False
  if (offline / f"run-{info['id']}.wandb.synced").exists():
    return True
  try:
    if not wandb.Api(timeout=10).viewer:
      return False
    subprocess.run(
      [str(Path(sys.executable).with_name("wandb")), "sync", str(offline)],
      check=True,
      timeout=300,
    )
  except (wandb.Error, subprocess.SubprocessError, OSError) as exc:
    print(f"[WARNING] Sync failed ({type(exc).__name__}). Retained {offline}.")
    return False
  return True


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directories", nargs="+", type=Path)
  results = [sync(directory) for directory in parser.parse_args().directories]
  if not all(results):
    raise SystemExit(1)


if __name__ == "__main__":
  main()
