"""Upload Stage 1 and Stage 2 W&B records during or after an online fallback."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def _command():
  # The legacy Python sync client can report success after a failed run upsert.
  return [str(Path(sys.executable).with_name("wandb")), "beta", "sync"]


class LiveSync:
  """Follow one offline journal without blocking policy updates."""

  def __init__(self, directory, offline):
    self.directory = directory
    self.offline = offline
    self.process = None
    self.retry_at = 0.0

  def poll(self):
    if self.process is not None and self.process.poll() is None:
      return
    if time.monotonic() < self.retry_at:
      return
    self.retry_at = time.monotonic() + 60
    log = self.directory / "wandb-sync.log"
    try:
      with log.open("a") as output:
        self.process = subprocess.Popen(
          [*_command(), "--live", str(self.offline)],
          stdout=output,
          stderr=subprocess.STDOUT,
        )
      print(f"[INFO] W&B live sync started. See {log}")
    except OSError as exc:
      print(f"[WARNING] W&B live sync unavailable ({exc}). Will retry.")

  def finish(self):
    # Called after wandb.finish() has written the final record. Never run
    # two uploaders against the same journal concurrently.
    if self.process is not None:
      try:
        if self.process.wait(timeout=60) == 0:
          return
      except subprocess.TimeoutExpired:
        self.process.kill()
        self.process.wait()
    sync(self.directory)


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
    subprocess.run(
      [*_command(), "--skip-synced", str(offline)],
      check=True,
      timeout=300,
    )
  except (subprocess.SubprocessError, OSError) as exc:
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
