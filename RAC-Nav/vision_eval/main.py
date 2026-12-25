"""RAC scene evaluation and explicitly separate offline checks."""

import argparse
import json
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np

from . import ue
from .dashboard import Dashboard
from .monitor import monitor
from .navigation import ROOT, Surface, read_task
from .replay import Replay
from .robot import Robot


def plane(robot):
  origin, rotation = robot.pose()
  z = robot.cam._rays.numpy() @ rotation[2]
  return (
    np.where(z < 0, -origin[2] / np.minimum(z, -1e-8), 1e3) * robot.cam._ray_cos.numpy()
  ).reshape(5, 32, 48)


def run(args, out, ui):
  root = args.root.resolve()
  if args.mode == "live":
    ue.binary()
  task = read_task(root, args.scene, args.level, args.index)
  nav = Surface(task, root)
  r = Robot(args.checkpoint, args.seed, args.noisy, args.proprio_noise)
  r.reset(nav.yaw, args.start_pose)
  meta = dict(
    mode=args.mode,
    fast=args.fast,
    frame_stride=args.frame_stride,
    save_depth=args.save_depth,
    video_fps=50,
    scene=args.scene,
    episode=task["episode_id"],
    level=args.level,
    checkpoint=str(r.weights),
    seed=args.seed,
    start_pose=args.start_pose,
    noisy=args.noisy,
    proprio_noise=args.proprio_noise,
    origin_cm=nav.origin.tolist(),
    goal_m=nav.goal.tolist(),
    path_m=np.linalg.norm(np.diff(nav.path, axis=0), axis=1).sum(),
    capsules=len(r.caps.bodies),
  )
  (out / "metadata.json").write_text(json.dumps(meta, indent=2))
  np.save(out / "plan.npy", nav.path)
  dashboard = Dashboard(out, nav)
  live = args.mode == "live"
  limit = min(args.steps or (nav.limit if live else 100), nav.limit)
  status = "running"
  ui.update(limit=limit)
  dist = np.linalg.norm(nav.goal)
  timing = dict(depth=0.0, policy_physics=0.0, world=0.0, output=0.0)
  if ui.snapshot()["phase"] == "stopping":
    return dict(meta, status="stopped", steps=0)
  with (
    TemporaryDirectory(dir=ROOT / ".tmp") as setup_dir,
    ue.world(root, task, nav, r, Path(setup_dir), args.fast)
    if live
    else nullcontext() as world,
    Replay(out) as video,
    (out / "trace.jsonl").open("w") as log,
  ):
    if live:
      meta["doors"] = world.doors
      (out / "metadata.json").write_text(json.dumps(meta, indent=2))
      hit = world.check(r.capsules()[None], world.people)
      if hit:
        return dict(meta, status=hit, steps=0)

    def draw(label):
      jpeg = dashboard.draw(
        r,
        world.presentation(r) if live else None,
        world.people if live else {},
        args.mode.upper() + "   /   " + label,
      )
      video.append(r.steps, jpeg)
      ui.update(frame=r.steps)

    for step in range(limit):
      if not ui.boundary():
        status = "stopped"
        if r.steps:
          draw(status)
          ui.update(frame=r.steps + 1)
        break
      start = perf_counter()
      depth = world.capture(r) if live else plane(r)
      sensed = perf_counter()
      cmd = nav.command(r)
      r.act(depth, cmd)
      samples = r.advance()
      simulated = perf_counter()
      hit = world.advance(r, samples) if live else None
      advanced = perf_counter()
      people = world.people if live else {}
      dist = np.linalg.norm(r.data.qpos[:2] - nav.goal)
      if hit:
        status = hit
      elif r.fallen():
        status = "fall"
      elif dist <= nav.threshold:
        status = "success"
      elif r.steps >= nav.limit:
        status = "timeout"
      elif r.steps >= limit:
        status = "step_limit"
      record = dict(
        step=r.steps,
        t=r.steps * r.dt,
        qpos=r.data.qpos.tolist(),
        action=r.action.tolist(),
        command=cmd[0].tolist(),
        waypoint=nav.nav.state.waypoint[0].tolist(),
        remaining_m=dist,
        people={k: v[0].tolist() for k, v in people.items()},
        status=status,
      )
      print(json.dumps(record, allow_nan=False), file=log, flush=True)
      if args.save_depth:
        np.savez_compressed(
          out / f"{step:06d}.npz", depth=r.depth.numpy(), history=r.history.numpy()
        )
      if step % args.frame_stride == 0 or status != "running":
        draw(status)
      timing["depth"] += sensed - start
      timing["policy_physics"] += simulated - sensed
      timing["world"] += advanced - simulated
      timing["output"] += perf_counter() - advanced
      ui.update(step=r.steps, distance=float(dist), rate=r.steps / sum(timing.values()))
      if status != "running":
        break
  return dict(
    meta,
    status=status if live else "offline_" + status,
    steps=r.steps,
    active_seconds=timing,
    displacement_m=float(np.linalg.norm(r.data.qpos[:2])),
    remaining_m=dist,
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("mode", choices=["smoke", "live"])
  p.add_argument("--root", type=Path, default=ROOT / "data")
  p.add_argument("--scene", default="Storagehouse")
  p.add_argument(
    "--level", choices=["static", "dynamic_moderate", "dynamic_high"], default="static"
  )
  p.add_argument(
    "--index", type=int, default=9, help="zero-based row within scene and level"
  )
  p.add_argument("--checkpoint", type=Path)
  p.add_argument("--start-pose", choices=["keyframe", "stage2"], default="keyframe")
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--steps", type=int)
  p.add_argument(
    "--record",
    action="store_true",
    help="Compatibility flag. MP4 recording is automatic.",
  )
  for flag in ["noisy", "proprio-noise", "save-depth"]:
    p.add_argument("--" + flag, action="store_true")
  p.add_argument("--port", type=int, default=8765)
  p.add_argument("--web", action=argparse.BooleanOptionalAction, default=None)
  p.add_argument("--fast", action=argparse.BooleanOptionalAction, default=None)
  p.add_argument("--frame-stride", type=int)
  args = p.parse_args()
  if args.web is None:
    args.web = args.mode == "live"
  if args.fast is None:
    args.fast = args.mode == "live"
  if args.frame_stride is None:
    args.frame_stride = 1 if args.web else 5
  if args.frame_stride < 1 or not 0 <= args.port <= 65535:
    p.error("invalid frame stride or port")
  if args.steps is not None and args.steps < 1:
    p.error("positive --steps required")
  out = ROOT / "outputs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
  out.mkdir(parents=True)
  print(out, flush=True)
  with monitor(out, args.scene, args.port if args.web else None) as ui:
    result = None
    try:
      result = run(args, out, ui)
    except KeyboardInterrupt:
      result = dict(status="stopped", steps=ui.snapshot()["step"])
    except Exception as e:
      result = dict(status="runtime_error", error=str(e))
      raise
    finally:
      if result is not None:
        (out / "result.json").write_text(json.dumps(result, indent=2))
        ui.update(phase="finished", result=result["status"])
        print(json.dumps(result, indent=2))
        if args.web:
          sleep(1)  # let connected dashboards collect the terminal frame


if __name__ == "__main__":
  main()
