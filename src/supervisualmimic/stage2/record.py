"""Render one uncut, deterministic kinematic Teacher rollout."""

import argparse
import math
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from imageio_ffmpeg import write_frames
from PIL import Image, ImageDraw, ImageFont

from supervisualmimic.terrain.classroom import FURNITURE
from supervisualmimic.terrain.obstacles import parkour_g1_robot_cfg

from .scene import VIEWER_HULLS, VIEWER_SPEED, add_scene, place
from .teacher import DodgeTeacher, State


@lru_cache
def font(size):
  return ImageFont.truetype(
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", size, index=2
  )


def overlay(rgb, t, r, step, trail, boxes, lines):
  im = Image.fromarray(rgb)
  d = ImageDraw.Draw(im)
  navy, mint, white, gold = "#102237", "#5fedd2", "#f7fbff", "#ffc04b"
  colors = ("#ff6735", "#419aff", "#c887ff", "#a3e635")

  def text(x, y, s, size=19, c=white):
    d.text((x, y), s, fill=c, font=font(size), anchor="lm")

  def xy(p):
    return 1120 + 23 * p[0], 213 - 23 * p[1]

  d.rectangle((0, 0, 1279, 59), navy)
  text(24, 28, "STAGE 2    /    CBF 避让", 24, mint)
  state = State(int(t.state[r]))
  status = ["正常运动", "准备起跳", "腾空", "落地恢复"][state]
  turning = state == State.AIRBORNE and int(t.kind[r]) != 2
  if turning:
    status = "转身"
  text(
    335,
    28,
    f"Teacher    {state.name}  ·  {status}",
    20,
    mint if state == State.NORMAL else gold,
  )
  text(682, 28, f"巡航速度   {t.patrol.routes.speed:.2f} m/s")
  text(944, 28, f"到达目标   {int(t.nav.state.goals_reached[r])}")
  text(1148, 28, f"{step / 50:05.2f} s")
  d.rounded_rectangle((981, 78, 1258, 438), 14, navy)
  d.rectangle((1005, 98, 1235, 328), outline="#69819a", width=2)
  for box in FURNITURE:
    x, y = xy(box.center)
    w, h = np.array(box.size[:2]) * 11.5
    d.rectangle((x - w, y - h, x + w, y + h), "#738598")
  for line, c in zip(lines, colors, strict=True):
    d.line(line, c, width=1)
  if len(trail) > 1:
    d.line([xy(p) for p in trail], mint, width=3)
  for p, c in zip(
    [*boxes, t.nav.state.final_goal[r].tolist(), trail[-1]],
    [*colors, gold, mint],
    strict=True,
  ):
    x, y = xy(p)
    d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=c, outline=navy)
  text(1005, 350, "主机器人", 17, mint)
  text(1150, 350, "终点", 17, gold)
  for i, c in enumerate(colors):
    text(
      1005 + (i % 2) * 120,
      385 + (i // 2) * 30,
      f"巡航 {i + 1}  ·  {'AB'[t.patrol.route[r, i] % 2]}",
      16,
      c,
    )
  d.rectangle((0, 630, 1279, 719), navy)
  angle, speed = t.command[r].tolist()
  clip = t.db.names[t.db.clip[t.frame[r]]]
  tier = int(t.matcher.tier[r])
  label = [
    "行走 / 转向",
    "减速 / 调整",
    "后退" if "backward" in clip else "侧步",
    status,
  ][tier]
  if turning:
    label = "导航转向" if tier == 0 else "转身避让"
  if t.matcher.nudge_end[r] > 0:
    label = "主动让步"
  if t.matcher.waiting[r]:
    label = "站稳等待"
  d.rounded_rectangle((22, 78, 301, 131), 12, navy)
  text(
    40,
    103,
    f"起跳  {int(t.matcher.takeoffs[r])}    /    取消起跳  {int(t.matcher.cancelled[r])}",
    19,
    mint,
  )
  distance = np.linalg.norm(boxes[:, :2] - trail[-1], axis=-1).min()
  for x, a, b in [
    (24, f"P{tier}   参考动作", label),
    (179, "动作库片段", clip),
    (670, "导航速度", f"{speed:.2f} m/s"),
    (862, "导航相对角", f"{math.degrees(angle):+.1f}°"),
    (1070, "最近巡航中心", f"{distance:.2f} m"),
  ]:
    text(x, 651, a, 16, mint)
    text(x, 690, b, 17 if x == 179 else 22)
  return np.asarray(im).tobytes()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--row", type=int, default=17, choices=range(64))
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", default="cpu", help="Teacher inference device")
  parser.add_argument(
    "--output", type=Path, default=Path("VIDEOS/teacher_cbf_smooth.mp4")
  )
  args = parser.parse_args()
  torch.set_num_threads(4)
  r = args.row
  t = DodgeTeacher(
    64,
    seed=args.seed,
    device=args.device,
    patrol_count=len(VIEWER_HULLS),
    patrol_speed=VIEWER_SPEED,
  )
  t.reset()
  spec = parkour_g1_robot_cfg().spec_fn()
  add_scene(spec, "", hulls=VIEWER_HULLS)
  m = spec.compile()
  m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
  m.vis.quality.offsamples = 2
  m.vis.headlight.ambient[:] = 0.52
  m.vis.headlight.diffuse[:] = 0.58
  data = mj.MjData(m)
  cam = mj.MjvCamera()
  mj.mjv_defaultCamera(cam)
  cam.distance, cam.elevation, cam.azimuth = 4.7, -33, 55
  opt = mj.MjvOption()
  opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
  furniture = [m.geom("classroom_" + b.name).id for b in FURNITURE]
  hulls = [m.geom(h).id for h in VIEWER_HULLS]
  path = t.patrol.routes.pose(
    t.patrol.route[r, :, None],
    t.patrol.origin[r, :, None]
    + torch.arange(t.nav.max_steps + 1, device=t.ids.device) * t.patrol.stride,
  )[0]
  lines = [
    [(1120 + 23 * x, 213 - 23 * y) for x, y in points] for points in path.tolist()
  ]
  trail = []
  hits = np.zeros(2, dtype=int)
  counts = np.zeros(3, dtype=int)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with mj.Renderer(m, 720, 1280) as renderer:
    writer = write_frames(
      str(args.output),
      (1280, 720),
      fps=25,
      codec="libx264",
      quality=8,
      output_params=["-preset", "veryfast", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
      for i in range(t.nav.max_steps):
        data.qpos[:] = t.pose[r].cpu().numpy()
        boxes = t.patrol.boxes()[r].cpu().numpy()
        place(data, boxes)
        mj.mj_forward(m, data)
        for j, group in enumerate((furniture, hulls)):
          hits[j] += any(
            c.dist <= 0 and any(g in group for g in c.geom) for c in data.contact
          )
        counts[int(t.kind[r])] += 1
        if i % 2 == 0:
          trail.append(data.qpos[:2].copy())
          cam.lookat[:] = [*data.qpos[:2], 0.70]
          offset = m.geom_pos[furniture, :2] - data.qpos[:2]
          m.geom_rgba[furniture, 3] = np.where(
            (offset @ [0.574, 0.819] < 0) & (np.abs(offset @ [-0.819, 0.574]) < 0.92),
            0.22,
            1,
          )
          renderer.update_scene(data, camera=cam, scene_option=opt)
          writer.send(overlay(renderer.render(), t, r, i, trail, boxes, lines))
        t.step()
    finally:
      writer.close()
  print(
    args.output,
    "contact frames furniture/patrol",
    hits,
    "walk/side/jump",
    counts,
    "takeoffs/cancelled",
    int(t.matcher.takeoffs[r]),
    int(t.matcher.cancelled[r]),
    "goals",
    int(t.nav.state.goals_reached[r]),
  )


if __name__ == "__main__":
  main()
