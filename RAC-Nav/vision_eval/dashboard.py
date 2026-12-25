"""An atomically refreshed, local dashboard and a portable replay image."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size):
  return ImageFont.truetype("DejaVuSans.ttf", size)


class Dashboard:
  def __init__(self, out, nav):
    self.out, self.nav = out, nav
    self.track = []
    self.scale = 324 / max(np.ptp(nav.tree.data, axis=0))
    self.base = nav.tree.data.min(0)
    self.map = Image.new("RGB", (360, 360), "#101c29")
    ImageDraw.Draw(self.map).point(self.xy(nav.tree.data), fill="#395269")

  def xy(self, data):
    return list(
      map(tuple, (np.asarray(data) - self.base) * [self.scale, -self.scale] + [18, 342])
    )

  def draw(self, robot, photo, people, status):
    nav = self.nav
    frame = Image.new("RGB", (1200, 750), "#09111b")
    draw = ImageDraw.Draw(frame)
    draw.text(
      (22, 14), "G1   /   VISION     +     " + status, fill="#71edda", font=font(21)
    )
    if photo:
      frame.paste(photo, (20, 55))
    else:
      draw.rectangle((20, 55, 820, 505), fill="#101c29")
      draw.text((60, 240), "OFFLINE CHECK   /   PLANE ONLY", font=font(32))
      draw.text(
        (60, 295),
        "No UE rendering or pedestrian simulation",
        font=font(21),
        fill="#88a4bc",
      )
    chart = self.map.copy()
    pen = ImageDraw.Draw(chart)
    pen.line(self.xy(nav.path), fill="#ffc86b", width=2)
    xy = robot.data.qpos[:2].copy()
    self.track.append(xy)
    if len(self.track) > 1:
      pen.line(self.xy(self.track), fill="#71edda", width=3)
    for pt, color in [(nav.goal, "#ff7095"), (xy, "#71edda")] + [
      (p[0][:2], "#ff9965") for p in people.values()
    ]:
      x, y = self.xy([pt])[0]
      pen.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
    frame.paste(chart, (840, 55))
    speed = np.linalg.norm(robot.data.qvel[:2])
    remain = np.linalg.norm(nav.goal - xy)
    draw.text(
      (840, 435),
      f"{robot.steps * 0.02:6.2f} s    {speed:.2f} m/s    {remain:.2f} m",
      font=font(19),
    )
    for i, (name, color) in enumerate(
      [
        ("Plan", "#ffc86b"),
        ("Actual", "#71edda"),
        ("Goal", "#ff7095"),
        ("People", "#ff9965"),
      ]
    ):
      x = 840 + i * 87
      draw.ellipse((x, 480, x + 8, 488), fill=color)
      draw.text((x + 14, 474), name, font=font(16), fill="#a9c3db")
    for i, name in enumerate(["FRONT", "BACK", "LEFT", "RIGHT", "UP"]):
      x = 20 + 234 * i
      draw.text((x, 520), name, font=font(16), fill="#a9c3db")
      values = np.clip((robot.depth[i, 0].numpy() + 0.5) * 255, 0, 255).astype("uint8")
      frame.paste(
        Image.fromarray(values).resize((222, 148), Image.Resampling.NEAREST), (x, 551)
      )
    draw.text(
      (20, 715),
      "Latest policy depth     /     0.1 - 6.0 m     /     50 Hz simulation",
      font=font(15),
    )
    tmp = self.out / "frame.jpg"
    buffer = BytesIO()
    frame.save(buffer, format="JPEG", quality=90)
    jpeg = buffer.getvalue()
    tmp.write_bytes(jpeg)
    tmp.replace(self.out / "latest.jpg")
    return jpeg
