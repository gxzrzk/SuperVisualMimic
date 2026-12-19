"""Stage 1 training. Each phase runs in its own process and W&B run."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
import wandb

from supervisualmimic import paths, recipes
from supervisualmimic.runners.runner import (
  Ratio,
  SuperVisualMimicRunner,
  write_run_file,
)
from supervisualmimic.scripts.common import create_env, setup_device
from supervisualmimic.tasks import MAIN_TASK
from supervisualmimic.tasks.terrain_env_cfgs import terrain_gencoord_env_cfg


def start_logging(directory, cfg, args):
  config = dict(
    runner_cfg=asdict(cfg),
    phase=args.phase,
    num_envs=args.num_envs,
    motions="dodge_new/train/walk",
    seed=args.seed,
    freeze_steps=args.freeze_steps if args.phase == "navigation" else 0,
  )
  mode = args.wandb
  if mode == "online":
    try:
      if not wandb.Api(timeout=10).viewer:
        raise RuntimeError("No authenticated W&B viewer")
    except Exception as error:
      print(
        f"[WARNING] W&B verification failed ({type(error).__name__}). Saving offline for wandb sync."
      )
      mode = "offline"
  run = wandb.init(
    project=cfg.wandb_project,
    group=args.group,
    name=cfg.run_name,
    config=config,
    dir=str(directory.resolve()),
    mode=mode,
  )
  info = {"id": run.id, "mode": mode, "directory": str(Path(run.dir).parent)}
  (directory / "wandb.json").write_text(json.dumps(info, indent=2))
  print("[INFO] W&B", info)


class StageRunner(SuperVisualMimicRunner):
  def before_step(self, step):
    pass

  def measures(self):
    cmd = self.motion_cmd
    manager = self.env.unwrapped.termination_manager
    result = {
      "Tracking/" + k: v.mean()
      for k, v in cmd.metrics.items()
      if k.startswith("error_")
    }
    ended = manager.get_term("motion_end") & ~manager.terminated
    result.update(
      {"completed": ended.float().sum(), "failures": manager.terminated.float().sum()}
    )
    return result

  def train_stage(self, folder, args):
    cfg = self.cfg
    self.log_dir = folder
    write_run_file(folder, self.recipe, self.task_id, cfg)
    self.env.reset()
    self._seed_sim_history()
    schedule = Ratio(
      self.env.num_envs
      * cfg.replay_ratio
      / (cfg.wm.num_batches * cfg.wm.batch_size * cfg.wm.horizon)
    )
    start = time.monotonic()
    losses, accum = {}, {}
    wm_time = policy_time = 0.0
    count = updates = 0
    for i in range(1, cfg.max_iterations + 1):
      self.before_step(i)
      self.step()
      count += 1
      for key, value in self.measures().items():
        accum[key] = accum.get(key, 0.0) + value.detach()
      for _ in range(schedule(i)):
        if self.replay_buffer.num_transitions < cfg.wm.horizon:
          continue
        data = (
          self.replay_buffer.sample(cfg.wm.horizon, cfg.wm.batch_size)
          for _ in range(cfg.wm.num_batches)
        )
        t = time.monotonic()
        losses.update(self.world_model_learner.update(data))
        wm_time += time.monotonic() - t
        t = time.monotonic()
        losses.update(self.policy_learner.update())
        policy_time += time.monotonic() - t
        updates += 1
      if i % cfg.log_interval == 0 or i == cfg.max_iterations:
        metrics = {k: v / count for k, v in accum.items()}
        if "completed" in accum:
          episodes = (accum["completed"] + accum["failures"]).clamp_min(1)
          metrics["Tracking/motion_completion_rate"] = accum["completed"] / episodes
          metrics["Tracking/early_termination_rate"] = accum["failures"] / episodes
        if "collisions" in accum:
          metrics["Safety/collision_rate"] = accum["collisions"] / accum[
            "episodes"
          ].clamp_min(1)
          metrics["Navigation/goals_per_episode"] = accum["finished_goals"] / accum[
            "episodes"
          ].clamp_min(1)
        if (
          losses
          and not torch.stack(
            [torch.isfinite(v).all() for v in losses.values() if torch.is_tensor(v)]
          ).all()
        ):
          raise FloatingPointError(f"Nonfinite loss at iteration {i} {losses}")
        metrics.update(
          {
            "Train/iteration": i,
            "Train/updates": updates,
            "Train/actor_lr": cfg.policy.lr,
            "Perf/peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
          }
        )
        self.logger.log(
          i - 1,
          cfg.max_iterations,
          time.monotonic() - start - wm_time - policy_time,
          wm_time,
          policy_time,
          losses | metrics,
          count * self.env.num_envs,
        )
        start = time.monotonic()
        count = 0
        wm_time = policy_time = 0.0
        accum.clear()
      if i % cfg.snapshot_interval == 0 or i == cfg.max_iterations:
        self._save_weights(folder)
        self._save_snapshot(folder, i)
        print(f"[INFO] Saved {folder} at {i}")
    if not updates:
      raise RuntimeError(
        "No gradient updates. Increase iterations or reduce batch size."
      )
    write_run_file(folder, self.recipe, self.task_id, cfg, finished=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("phase", choices=("tracking", "navigation"))
  parser.add_argument("--checkpoint", type=Path)
  parser.add_argument("--num-envs", type=int, default=4096)
  parser.add_argument("--iterations", type=int)
  parser.add_argument("--batch-size", type=int)
  parser.add_argument("--freeze-steps", type=int, default=5000)
  parser.add_argument("--snapshot-interval", type=int, default=1000)
  parser.add_argument("--group", default="Stage1")
  parser.add_argument("--project", default="SuperVisualMimic-Classroom")
  parser.add_argument(
    "--wandb", choices=("online", "offline", "disabled"), default="online"
  )
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--smoke", action="store_true")
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  nav = args.phase == "navigation"
  if nav and args.checkpoint is None:
    parser.error("navigation requires --checkpoint")
  if args.smoke:
    args.num_envs = min(32, args.num_envs)
    args.iterations = args.iterations or 24
    args.freeze_steps = min(args.freeze_steps, 14)
    args.snapshot_interval = 100
  if (
    min(
      args.num_envs,
      args.iterations if args.iterations is not None else 1,
      args.snapshot_interval,
      args.batch_size if args.batch_size is not None else 1,
    )
    < 1
    or args.freeze_steps < 0
  ):
    parser.error("Invalid training parameters")
  device = setup_device("cuda:0")
  torch.manual_seed(args.seed)
  folder = args.output or Path(
    "logs/stage1", args.phase, time.strftime("%Y%m%d-%H%M%S")
  )
  folder.mkdir(parents=True, exist_ok=False)
  print("[INFO] Run directory:", folder)
  clips = str(paths.data_dir() / "dodge_new/train/walk/*.npz")
  paths.require_clips(clips)
  recipe = recipes.get("five-view" if nav else "tracker")
  cfg = recipe.make_runner_cfg()
  cfg.wandb_project = args.project
  cfg.run_name = "Stage1B-Classroom-Navigation" if nav else "Stage1A-Walk-Tracking"
  cfg.max_iterations = args.iterations or (50000 if nav else 30000)
  cfg.snapshot_interval = args.snapshot_interval
  cfg.policy.batch_size = args.batch_size or (512 if nav else 4096)
  if args.smoke:
    cfg.policy.batch_size = 16
    cfg.policy.horizon = 4
    cfg.wm.batch_size = 32
    cfg.wm.num_batches = 1
    cfg.buffer_size = 64
    cfg.replay_ratio = 8
    cfg.log_interval = 4
  env_cfg = terrain_gencoord_env_cfg()
  recipe.prepare_env(env_cfg)
  env_cfg.seed = args.seed
  env_cfg.commands["motion"].motion_file = clips
  env_cfg.commands["motion"].sampling_mode = "external"
  runner_cls = StageRunner
  if nav:
    from .environment import configure
    from .navigation import NavigationRunner

    configure(env_cfg, cfg, args)
    runner_cls = NavigationRunner
  # Retry only the paired stage from the same launcher, never arbitrary checkpoints.
  paired = (
    nav
    and args.wandb == "online"
    and args.checkpoint == folder.parent.parent / "tracking" / folder.name
  )
  if paired:
    from .sync import sync

    sync(args.checkpoint)
  start_logging(folder, cfg, args)
  try:
    env = create_env(env_cfg, args.num_envs, device)
    try:
      runner = runner_cls(env, cfg, MAIN_TASK, recipe.name, device)
      runner.freeze_steps = args.freeze_steps
      runner.train_stage(folder, args)
    finally:
      env.close()
  except BaseException:
    wandb.finish(exit_code=1)
    raise
  wandb.finish()
  if args.wandb == "online":
    from .sync import sync

    sync(folder)
    if paired:
      sync(args.checkpoint)


if __name__ == "__main__":
  main()
