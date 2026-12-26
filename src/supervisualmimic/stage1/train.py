"""Joint classroom training from scratch."""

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
  write_run_file,
)
from supervisualmimic.scripts.common import create_env, setup_device
from supervisualmimic.tasks import MAIN_TASK
from supervisualmimic.tasks.terrain_env_cfgs import terrain_gencoord_env_cfg

from .environment import configure
from .runner import JointRunner
from .sync import LiveSync


def start_logging(directory, cfg, args):
  config = dict(
    runner_cfg=asdict(cfg),
    training="stage2-patrol" if args.stage2 else "joint-tracking",
    num_envs=args.num_envs,
    motions="dodge_v2/train" if args.stage2 else "dodge_new/train/walk",
    seed=args.seed,
  )
  mode = args.wandb
  if mode == "online":
    try:
      if not wandb.Api(timeout=10).viewer:
        raise RuntimeError("No authenticated W&B viewer")
    except Exception as error:
      print(
        f"[WARNING] W&B verification failed ({type(error).__name__}). Recording locally with live sync retries."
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
  if args.wandb == "online" and run.offline:
    uploader = LiveSync(directory, info["directory"])
    uploader.poll()
    return uploader
  return None


class Trainer(JointRunner):
  def train_joint(self, folder, uploader=None):
    cfg = self.cfg
    self.log_dir = folder
    write_run_file(folder, self.recipe, self.task_id, cfg)
    self.env.reset()
    self._seed_sim_history()
    self.setup_failure_replay()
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
      self.step()
      count += 1
      for key, value in self.measures().items():
        accum[key] = accum.get(key, 0.0) + value.detach()
      ready = self.replay_buffer.num_transitions >= max(
        cfg.wm.horizon, cfg.policy.horizon + 1
      )
      for _ in range(schedule(i) if ready else 0):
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
        for task in self._sim_slots:
          group = task.title()
          episodes = accum[f"{group}/episodes"].clamp_min(1)
          for key in ("collision", "fall", "outside", "failure", "timeout"):
            ratio = accum[f"{group}/{key}"] / episodes
            metrics[f"{group}/{key}_rate"] = ratio
          if f"{group}/patrol_collision" in accum:
            metrics[f"{group}/patrol_collision_rate"] = (
              accum[f"{group}/patrol_collision"] / episodes
            )
          metrics[f"{group}/goals_per_episode"] = accum[f"{group}/goals"] / episodes
        if hasattr(self.wm_env, "safety_metrics"):
          metrics.update(self.wm_env.safety_metrics())
        if cfg.latent_bc_weight:
          metrics["Train/bc_weight"] = cfg.latent_bc_weight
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
        if uploader is not None:
          uploader.poll()
      if i % cfg.snapshot_interval == 0 or i == cfg.max_iterations:
        self._save_weights(folder)
        self._save_snapshot(folder, i)
        print(f"[INFO] Saved {folder} at {i}")
    if not updates:
      raise RuntimeError(
        "No gradient updates. Increase iterations or reduce batch size."
      )
    write_run_file(folder, self.recipe, self.task_id, cfg, finished=True)


def main(*, stage2=False, trainer=Trainer, configure_env=configure):
  parser = argparse.ArgumentParser(
    description="Stage 2 classroom patrol" if stage2 else __doc__
  )
  if stage2:
    parser.add_argument(
      "--recent-dynamic-max-ratio",
      type=float,
      default=0.55,
      help="Maximum patrol collision share among recent failure starts",
    )
    parser.add_argument(
      "--no-imagination-replan",
      action="store_true",
      help="Use recorded references throughout imagined rollouts",
    )
    parser.add_argument(
      "--no-imagination-acceleration",
      action="store_true",
      help="Disable compiled FK, shared body positions and depth history caching",
    )
    parser.add_argument(
      "--no-future-patrol",
      action="store_true",
      help="Disable the Stage 2 Vision patrol forecast penalty",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
      "--joint",
      dest="joint",
      action="store_true",
      default=True,
      help="Train Motion and Vision equally (default)",
    )
    modes.add_argument(
      "--motion-only", dest="joint", action="store_false", help="Train only Motion"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
      "--checkpoint",
      type=Path,
      help="Stage 1 (fresh Vision) or matching Stage 2 checkpoint",
    )
    source.add_argument("--from-stage1", type=Path, help="Initialize all except Vision")
  else:
    parser.add_argument("--terrain-probes", action="store_true")
  parser.add_argument(
    "--failure-replay-version",
    type=int,
    choices=range(4),
    default=3,
    help="0 baseline, 1 recent, 2 archive, 3 adaptive",
  )
  parser.add_argument("--failure-memory-capacity", type=int, default=4096)
  parser.add_argument("--num-envs", type=int, default=4096)
  parser.add_argument("--iterations", type=int)
  parser.add_argument("--batch-size", type=int)
  parser.add_argument("--snapshot-interval", type=int, default=1000)
  parser.add_argument("--group", default="Patrol" if stage2 else "Joint")
  parser.add_argument("--project", default="SuperVisualMimic-Classroom")
  parser.add_argument(
    "--wandb", choices=("online", "offline", "disabled"), default="online"
  )
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--smoke", action="store_true")
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  args.stage2 = stage2
  if stage2:
    args.terrain_probes = False
    source_dir = args.checkpoint or args.from_stage1
    if source_dir is not None:
      for name in ("actor.pt", "critic.pt", "world_model.pt"):
        if not (source_dir / name).is_file():
          parser.error(f"Missing {source_dir / name}")
  if args.smoke:
    args.num_envs = min(32, args.num_envs)
    args.snapshot_interval = 100
  if args.iterations is None:
    args.iterations = 24 if args.smoke else (20000 if stage2 else 40000)
  if args.batch_size is None:
    args.batch_size = 16 if args.smoke else 512
  if stage2 and args.joint and (args.num_envs % 4 or args.batch_size % 4):
    parser.error(
      "Stage 2 joint environment and policy batch sizes must be multiples of 4"
    )
  recipe = recipes.get("four-view")
  cfg = recipe.make_runner_cfg()
  if args.failure_memory_capacity < 4:
    parser.error("Use at least four memory slots")
  cfg.failure_replay_version = args.failure_replay_version
  cfg.failure_memory_capacity = args.failure_memory_capacity
  if stage2:
    if not 0 <= args.recent_dynamic_max_ratio <= 1:
      parser.error("--recent-dynamic-max-ratio must be in [0, 1]")
    cfg.recent_dynamic_max_ratio = args.recent_dynamic_max_ratio
    cfg.policy.horizon = 48
  if args.smoke:
    cfg.policy.horizon = 4
  min_iterations = max(cfg.wm.horizon, cfg.policy.horizon + 1)
  if (
    args.num_envs < 2
    or args.num_envs % 2
    or args.batch_size < 2
    or args.batch_size % 2
    or args.snapshot_interval <= 0
    or args.iterations < min_iterations
  ):
    parser.error(
      "Use positive even environment and policy batch sizes and at least "
      f"{min_iterations} iterations for replay."
    )
  device = setup_device("cuda:0")
  torch.manual_seed(args.seed)
  folder = args.output or Path(
    "logs/stage2" if stage2 else "logs/stage1/joint", time.strftime("%Y%m%d-%H%M%S")
  )
  folder.mkdir(parents=True, exist_ok=False)
  print("[INFO] Run directory:", folder)
  clips = str(paths.data_dir() / "dodge_new/train/walk/*.npz")
  paths.require_clips(clips)
  cfg.wandb_project = args.project
  cfg.run_name = "Classroom-Joint-Tracking"
  if stage2:
    cfg.init_from = str(source_dir.resolve()) if source_dir else None
    cfg.run_name = "Classroom-Stage2-Patrol"
    if not args.joint:
      cfg.run_name += "-Motion"
    cfg.policy.lr = 1e-4
    cfg.wm.lr = 2e-4
  cfg.max_iterations = args.iterations
  cfg.snapshot_interval = args.snapshot_interval
  cfg.policy.batch_size = args.batch_size
  if args.smoke:
    cfg.wm.batch_size = 32
    cfg.wm.num_batches = 1
    cfg.buffer_size = 64
    cfg.replay_ratio = 8
    cfg.log_interval = 4
  env_cfg = terrain_gencoord_env_cfg()
  recipe.prepare_env(env_cfg)
  env_cfg.seed = args.seed
  env_cfg.commands["motion"].motion_file = clips
  if stage2:
    configure_env(env_cfg, cfg, joint=args.joint)
    if args.no_future_patrol:
      cfg.future_patrol_weight = 0.0
    cfg.imagination_replan = not args.no_imagination_replan
    cfg.accelerate_imagination = not args.no_imagination_acceleration
  else:
    configure_env(env_cfg, cfg, terrain_probes=args.terrain_probes)
  uploader = start_logging(folder, cfg, args)
  try:
    env = create_env(env_cfg, args.num_envs, device)
    try:
      runner = trainer(
        env,
        cfg,
        MAIN_TASK,
        "classroom-stage2-patrol" if stage2 else "classroom-joint-tracking",
        device,
        **({"fresh_vision": True} if stage2 and args.from_stage1 else {}),
      )
      runner.train_joint(folder, uploader)
    finally:
      env.close()
  except BaseException:
    wandb.finish(exit_code=1)
    raise
  else:
    wandb.finish()
  finally:
    if uploader is not None:
      uploader.finish()


if __name__ == "__main__":
  main()
