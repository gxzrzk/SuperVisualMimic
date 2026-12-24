"""Render kinematic references without checkpoints or policy training."""

import argparse
import math
import time
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from supervisualmimic.navigation import NavigationCfg
from supervisualmimic.terrain.classroom import FURNITURE, add_classroom
from supervisualmimic.terrain.obstacles import parkour_g1_robot_cfg

from .controller import ClassroomTeacher
from .database import DT


def scene():
  spec = parkour_g1_robot_cfg().spec_fn()
  add_classroom(spec.worldbody)
  model = spec.compile()
  model.vis.global_.offwidth = 1280
  model.vis.global_.offheight = 720
  model.vis.quality.offsamples = 2
  model.vis.headlight.ambient[:] = 0.5
  model.vis.headlight.diffuse[:] = 0.6
  return model


def playback(t, m, d, steps):
  import mujoco.viewer as viewer

  with viewer.launch_passive(m, d) as window:
    window.cam.distance = 4
    window.cam.elevation = -26
    start = time.monotonic()
    for i in range(steps):
      if not window.is_running():
        break
      d.qpos[:] = t.pose[0].cpu().numpy()
      mj.mj_forward(m, d)
      window.cam.lookat[:] = [*d.qpos[:2], 0.72]
      window.sync()
      t.step()
      time.sleep(max(0, start + (i + 1) * DT - time.monotonic()))


@lru_cache
def font(size):
  from PIL import ImageFont

  return ImageFont.truetype("DejaVuSans.ttf", size)


def overlay(image, t, trail, step):
  from PIL import Image, ImageDraw

  im = Image.fromarray(image)
  draw = ImageDraw.Draw(im)
  navy = "#102237"
  mint = "#5fedd2"
  white = "#f7fbff"
  gold = "#ffc04b"

  def text(x, y, s, size=20, color=white):
    draw.text((x, y), s, fill=color, font=font(size), anchor="lm")

  state = t.nav.state
  db = t.db
  frame = int(t.frame[0])
  clip = int(db.clip[frame])
  angle, speed = t.command[0].tolist()
  draw.rectangle((0, 0, 1279, 59), fill=navy)
  text(24, 30, "G1   /   MOTION TEACHER", 23, mint)
  text(400, 30, "Kinematic reference")
  text(805, 30, f"Goals reached   {int(state.goals_reached[0])}")
  text(1146, 30, f"{step * DT:05.2f} s")
  draw.rounded_rectangle((986, 78, 1258, 410), radius=14, fill=navy)

  def xy(p):
    return (1122 + 23 * p[0], 214 - 23 * p[1])

  draw.rectangle((1007, 99, 1237, 329), outline="#65819a", width=2)
  for box in FURNITURE:
    x, y = xy(box.center)
    w, h = np.array(box.size[:2]) * 11.5
    draw.rectangle((x - w, y - h, x + w, y + h), fill="#74879d")
  if len(trail) > 1:
    draw.line([xy(p) for p in trail], mint, width=3)
  future = t.plan[0, int(t.cursor[0]) :, :2].cpu().tolist()
  draw.line([xy(p) for p in future], white, width=3)
  for point, color in [(state.final_goal[0].tolist(), gold), (trail[-1], mint)]:
    x, y = xy(point)
    draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color, outline=navy)
  text(1008, 355, "Trail", 18, mint)
  text(1100, 355, "Plan", 18)
  text(1184, 355, "Goal", 18, gold)
  text(1008, 386, f"Switches   {int(t.switches[0])}", 18)
  draw.rectangle((0, 636, 1279, 719), fill=navy)
  text(24, 657, "SOURCE CLIP", 15, mint)
  text(24, 690, db.names[clip], 21)
  text(520, 657, "FRAME", 15, mint)
  text(520, 690, str(frame - int(db.starts[clip])))
  text(671, 657, "TARGET SPEED", 15, mint)
  text(671, 690, f"{speed:.2f} m/s")
  text(882, 657, "HEADING ERROR", 15, mint)
  text(882, 690, f"{math.degrees(angle):+.1f}°")
  text(1093, 657, "PLAN MARGIN", 15, mint)
  margin = float(t.margin[0])
  text(1093, 690, f"{margin:.2f} m", 20, white if margin >= 0 else gold)
  return im.tobytes()


def record(t, m, d, steps, path):
  from imageio_ffmpeg import write_frames

  path.parent.mkdir(parents=True, exist_ok=True)
  cam = mj.MjvCamera()
  mj.mjv_defaultCamera(cam)
  cam.distance = 3.7
  cam.elevation = -28
  cam.azimuth = 55
  opt = mj.MjvOption()
  opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
  furniture = [m.geom("classroom_" + b.name).id for b in FURNITURE]
  forward = np.array([math.cos(math.radians(55)), math.sin(math.radians(55))])
  trail = []
  contacts = 0
  with mj.Renderer(m, 720, 1280) as renderer:
    writer = write_frames(
      str(path),
      (1280, 720),
      fps=25,
      codec="libx264",
      quality=7,
      output_params=["-preset", "veryfast", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
      for i in range(steps):
        d.qpos[:] = t.pose[0].cpu().numpy()
        mj.mj_forward(m, d)
        contacts += int(
          any(c.dist <= 0 and any(g in furniture for g in c.geom) for c in d.contact)
        )
        if i % 2 == 0:
          trail.append(d.qpos[:2].copy())
          cam.lookat[:] = [*d.qpos[:2], 0.72]
          offset = m.geom_pos[furniture, :2] - d.qpos[:2]
          front = -offset @ forward
          side = np.abs(offset @ np.array([-forward[1], forward[0]]))
          m.geom_rgba[furniture, 3] = np.where(
            (front > 0) & (front < 3) & (side < 0.95), 0.22, 1
          )
          renderer.update_scene(d, camera=cam, scene_option=opt)
          writer.send(overlay(renderer.render(), t, trail, i))
        t.step()
    finally:
      writer.close()
  print(f"Saved {path}, {contacts}/{steps} frames touching furniture")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--seed", type=int, default=42)
  duration = NavigationCfg().episode_seconds
  parser.add_argument("--seconds", type=float, default=duration)
  parser.add_argument(
    "--live", action="store_true", help="Open the interactive MuJoCo viewer"
  )
  parser.add_argument(
    "--output", type=Path, default=Path("videos/teacher/reference.mp4")
  )
  args = parser.parse_args()
  if not 0 < args.seconds <= duration:
    parser.error(f"Choose a duration in (0, {duration:g}] seconds")
  torch.set_num_threads(min(4, torch.get_num_threads()))
  t = ClassroomTeacher(1, device=args.device, seed=args.seed)
  t.reset()
  steps = math.ceil(args.seconds / DT)
  m = scene()
  d = mj.MjData(m)
  if args.live:
    playback(t, m, d, steps)
  else:
    record(t, m, d, steps, args.output)
  print(
    f"Reached {int(t.nav.state.goals_reached[0])} goals, {int(t.switches[0])} transitions"
  )


if __name__ == "__main__":
  main()
