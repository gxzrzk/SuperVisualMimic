"""Live classroom Vision policy in a browser."""

import argparse
import time
from html import escape
from pathlib import Path
from queue import Empty, SimpleQueue

import mjviser
import numpy as np
import torch
import viser

from .playback import Playback, checkpoints, load_policy

ROOT = Path("logs/stage1/joint")
FRAMES = ("最新帧", "历史 1", "历史 2")


def depth_strip(depth, offset):
  pixels = ((depth[:, offset] + 0.5).clamp(0, 1) * 255).byte().numpy()
  strip = np.concatenate(pixels, axis=1)
  return np.repeat(strip[..., None], 3, axis=2)


class Viewer:
  def __init__(
    self,
    server,
    sim,
    models,
    policy,
    *,
    scan=lambda: checkpoints(ROOT),
    load=load_policy,
  ):
    self.scan, self.load = scan, load
    self.server = server
    self.sim = sim
    self.models = models
    self.policy = policy
    self.events = SimpleQueue()
    self.scene = mjviser.ViserMujocoScene(server, sim.model, 1)
    self.scene.site_groups_visible = [False] * 6
    self.scene._sync_visibilities()
    self.scene.camera_tracking_enabled = True
    self.goal = server.scene.add_icosphere(
      "/goal", radius=0.10, color=(246, 105, 72), visible=False
    )
    server.scene.world_axes.visible = False
    gui = server.gui
    gui.configure_theme(
      control_width="medium",
      dark_mode=True,
      show_logo=False,
      show_share_button=False,
      brand_color=(27, 153, 135),
    )
    gui.main_panel.dock_right()
    self.status = gui.add_html("")
    with gui.add_folder("仿真控制"):
      self.buttons("运行", ("暂停", "继续"))
      self.buttons("场景", ("重置", "重复场景", "切换目标"))
      self.buttons("倍率", ("0.5×", "1×", "2×"))
    if hasattr(sim, "set_policy_noise") and sim.mode != "Teacher":
      with gui.add_folder("训练噪声（切换后重复场景）"):
        self.action_noise = gui.add_checkbox(
          f"动作探索噪声 σ={sim.action_std:g}", sim.action_noise
        )
        self.proprio_noise = gui.add_checkbox("本体观测噪声", sim.proprio_noise)
        for checkbox in (self.action_noise, self.proprio_noise):
          checkbox.on_update(lambda _: self.events.put("策略噪声"))
    with gui.add_folder("模型选择"):
      self.run = gui.add_dropdown("训练批次", tuple(models))
      self.iteration = gui.add_dropdown("训练轮次", tuple(models[self.run.value]))
      self.active = (self.run.value, self.iteration.value)
      self.run.on_update(lambda _: self.events.put("批次"))
      self.buttons("权重", ("加载模型", "刷新列表"))
      self.message = gui.add_html("", visible=False)
    with gui.add_folder("视角与观测"):
      self.follow = gui.add_checkbox("相机跟随", True)
      self.follow.on_update(lambda _: self.events.put("恢复视角"))
      gui.add_button("恢复视角").on_click(lambda _: self.events.put("恢复视角"))
      self.marker = gui.add_checkbox("显示目标圆点", False)
      self.noise = gui.add_checkbox("深度噪声", sim.noisy)
      self.show = gui.add_checkbox("显示深度图", False)
      self.frame = gui.add_dropdown("深度帧", FRAMES, visible=False)
      self.image = gui.add_image(
        np.zeros((32, 240, 3), dtype=np.uint8), format="png", visible=False
      )
      self.legend = gui.add_html(
        '<div style="text-align:center">前　　后　　左　　右　　上</div>', visible=False
      )
    self.counts = gui.add_html("")
    self.camera()
    self.draw()

  def buttons(self, label, options):
    handle = self.server.gui.add_button_group(label, options)
    handle.on_click(lambda e: self.events.put(e.target.value))

  def camera(self):
    self.scene.camera_tracking_enabled = self.follow.value
    offset = [1.85, -2.3, 1.35] if self.follow.value else [0.0, -6.0, 10.5]
    for camera in [
      self.server.initial_camera,
      *(c.camera for c in self.server.get_clients().values()),
    ]:
      camera.position = np.array(offset)
      camera.look_at = np.zeros(3)
      camera.up_direction = np.array([0.0, 0.0, 1.0])

  def note(self, text):
    self.message.content = escape(text)
    self.message.visible = True

  def handle(self, action):
    p = self.sim
    if action in ("暂停", "继续"):
      p.paused = action == "暂停"
    elif action in ("重置", "重复场景"):
      p.reset(repeat=action == "重复场景")
      p.last_reason = action
    elif action == "策略噪声":
      p.set_policy_noise(self.action_noise.value, self.proprio_noise.value)
    elif action == "切换目标":
      p.switch_goal()
    elif action.endswith("×"):
      p.speed = float(action[:-1])
    elif action == "恢复视角":
      self.camera()
    elif action in ("批次", "刷新列表"):
      if action == "刷新列表":
        found = self.scan()
        if not found:
          self.note("没有可用的检查点，继续使用当前模型")
          return
        self.models = found
        self.run.options = tuple(found)
        self.note(f"已刷新，共 {len(found)} 个训练批次")
      self.iteration.options = tuple(self.models[self.run.value])
      self.iteration.value = self.iteration.options[0]
    elif action == "加载模型":
      selected = (self.run.value, self.iteration.value)
      try:
        policy = self.load(self.models[selected[0]][selected[1]])
      except (RuntimeError, ValueError, OSError, KeyError) as exc:
        self.note(f"加载失败，原模型仍可用。{exc}")
        return
      self.policy = policy
      self.active = selected
      p.stats.clear()
      p.reset(repeat=True)
      p.last_reason = "切换模型"
      self.note("已加载，从本场景起点重新运行")

  def draw(self):
    p = self.sim
    self.scene.update_from_mjdata(p.data)
    self.goal.visible = self.marker.value
    if self.marker.value:
      pos = np.array([*p.nav.state.final_goal[0].tolist(), 0.1])
      self.goal.position = pos - p.data.xpos[1] if self.follow.value else pos

  def panel(self, fps):
    p = self.sim
    mode = "已暂停" if p.paused else "运行中"
    color = "#ffbd69" if p.paused else "#47dcc1"
    run, k = self.active
    self.status.content = (
      '<div style="padding:10px 14px;line-height:1.65;background:#172e32;border-radius:8px">'
      f'<div style="font-size:18px;font-weight:600">G1 · {p.mode}　<span style="color:{color}">{mode}</span></div>'
      f"<div>{escape(run)}　<b>{k} 轮</b></div>"
      f"<div>{p.steps * p.dt:.2f} s　{p.speed:g}×　{fps:.0f} 步/秒</div></div>"
    )
    c = p.stats
    self.counts.content = (
      '<div style="padding:8px 14px;line-height:1.7;background:#202d37;border-radius:8px">'
      f"<b>回合 {c['episodes']}　到达 {c['goals']}　超时 {c['超时']}</b><br>"
      f"摔倒 {c['摔倒']}　碰撞 {c['碰撞']}　越界 {c['越界']}<br>"
      f"最近事件　{p.last_reason}</div>"
    )
    self.frame.visible = self.show.value
    show = self.show.value and p.depth is not None
    self.image.visible = self.legend.visible = show
    if show:
      self.image.image = depth_strip(p.depth, FRAMES.index(self.frame.value))

  def loop(self):
    deadline = draw_at = panel_at = started = time.monotonic()
    ticks = 0
    fps = 0.0
    while True:
      try:
        while True:
          self.handle(self.events.get_nowait())
          draw_at = panel_at = 0.0
      except Empty:
        pass
      p = self.sim
      now = time.monotonic()
      if not p.paused and now >= deadline:
        p.noisy = self.noise.value
        try:
          p.step(self.policy)
          ticks += 1
        except (RuntimeError, ValueError) as exc:
          p.paused = True
          self.note(f"仿真已暂停。{exc}")
        period = p.dt / p.speed
        deadline = now + period if now - deadline > period else deadline + period
      if now - started >= 1:
        fps = ticks / (now - started)
        ticks = 0
        started = now
      if now >= draw_at:
        self.draw()
        draw_at = now + 0.1 if p.paused else max(draw_at + 0.02, now)
      if now >= panel_at:
        self.panel(fps if not p.paused else 0)
        panel_at = now + 0.12
      time.sleep(
        0.01 if p.paused else min(0.005, max(0.0, deadline - time.monotonic()))
      )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", default=8080, type=int)
  parser.add_argument("--seed", default=42, type=int)
  parser.add_argument("--paused", action="store_true")
  args = parser.parse_args()
  torch.set_num_threads(3)
  models = checkpoints(ROOT)
  if not models:
    parser.error(f"No complete vision.pt snapshots under {ROOT}")
  path = next(iter(next(iter(models.values())).values()))
  policy = load_policy(path)
  sim = Playback(args.seed)
  serve(args, sim, models, policy, path)


def serve(args, sim, models, policy, path, **options):
  sim.paused = args.paused
  server = viser.ViserServer(
    host=args.host, port=args.port, label="SuperVisualMimic", verbose=False
  )
  try:
    viewer = Viewer(server, sim, models, policy, **options)
    print(f"{sim.mode} ready at http://{args.host}:{server.get_port()}  {path}")
    viewer.loop()
  except KeyboardInterrupt:
    pass
  finally:
    server.stop()


if __name__ == "__main__":
  main()
