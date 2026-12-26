"""Single-robot CPU playback of the classroom Vision policy."""

import copy
import re
from collections import Counter, deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile

import mujoco as mj
import numpy as np
import torch
from mjlab.scene import Scene

from supervisualmimic import recipes
from supervisualmimic.tasks.terrain_env_cfgs import terrain_gencoord_env_cfg
from supervisualmimic.teacher import ClassroomTeacher
from supervisualmimic.terrain.classroom import FURNITURE
from supervisualmimic.terrain.command import heading_of
from supervisualmimic.terrain.depth import DepthCamera, DepthCameraCfg
from supervisualmimic.terrain.depth_noise import EPISODE_NOISE_DIM

from .environment import configure


def checkpoints(root: Path, *, filename="vision.pt") -> dict[str, dict[str, Path]]:
  """Only publish completed snapshot directories, newest first."""
  runs = {}
  for run in sorted(root.glob("*/snapshots"), reverse=True):
    choices = {}
    for folder in sorted(
      (p for p in run.iterdir() if p.name.isdecimal()),
      key=lambda p: int(p.name),
      reverse=True,
    ):
      path = folder / filename
      if not (folder / "info.json").is_file():
        continue
      try:
        with ZipFile(path) as archive:
          if any(name.endswith("/data.pkl") for name in archive.namelist()):
            choices[folder.name] = path
      except (OSError, BadZipFile):
        continue
    if choices:
      runs[run.parent.name] = choices
  return runs


def load_policy(path):
  policy = torch.jit.load(str(path), map_location="cpu").eval()
  with torch.inference_mode():
    sample = policy(
      torch.zeros(1, DepthCameraCfg.four_view().num_pixels + 2), torch.zeros(1, 10, 93)
    )
    if sample.shape != (1, 29) or not torch.isfinite(sample).all():
      raise ValueError("Invalid Vision policy output")
  return policy


class Playback:
  configure_env = staticmethod(configure)
  teacher_cls = ClassroomTeacher
  mode = "Vision"

  def scene_boxes(self, offset=0):
    return None

  def move_scene(self, offset):
    pass

  def advance_navigation(self):
    self.nav.step(*self.location())

  def __init__(self, seed=42):
    recipe = recipes.get("four-view")
    cfg = recipe.make_runner_cfg()
    ec = terrain_gencoord_env_cfg()
    recipe.prepare_env(ec)
    self.configure_env(ec, cfg)
    ec.scene.sensors = ()  # Check native substep contacts directly.
    self.model = m = Scene(ec.scene, "cpu").compile()
    ec.sim.mujoco.apply(m)
    self.data = mj.MjData(m)
    self.substeps = ec.decimation
    self.dt = m.opt.timestep * self.substeps
    self.gyro = int(m.sensor("robot/imu_ang_vel").adr[0])
    self.furniture = {m.geom("classroom_" + box.name).id for box in FURNITURE}
    self.default = m.key_qpos[0, 7:].copy()
    self.actuated = m.actuator_trnid[:, 0] - 1
    scales = ec.actions["joint_pos"].scale
    self.scale = np.array(
      [
        next(
          v
          for k, v in scales.items()
          if re.fullmatch(k, m.joint(j).name.split("/")[-1])
        )
        for j in range(1, m.njnt)
      ]
    )
    # Match the indexing used by the training camera for this single free-root G1.
    indexing = SimpleNamespace(
      body_ids=torch.tensor(
        [i for i in range(1, m.nbody) if m.body(i).name.startswith("robot/")]
      ),
      joint_q_adr=torch.arange(7, m.nq),
    )
    scene = {"robot": SimpleNamespace(indexing=indexing)}
    env = SimpleNamespace(scene=scene, sim=SimpleNamespace(mj_model=m), device="cpu")
    vision = cfg.tasks.vision
    cam = vision.camera
    self.frame_shape = (len(cam.views), cam.height, cam.width)
    self.offsets = cam.frame_offsets
    self.lag = vision.lag
    self.cameras = {
      enabled: DepthCamera.classroom(
        env, replace(vision.camera, noise=replace(vision.camera.noise, enabled=enabled))
      )
      for enabled in (True, False)
    }
    self.images = deque(maxlen=self.lag[1] + self.offsets[-1] + 1)
    self.noisy = True
    self.teacher = self.teacher_cls(1, device="cpu", seed=seed)
    self.nav = self.teacher.nav
    self.nav.max_steps = np.inf  # Keep navigation active indefinitely in both viewers.
    self.rng = np.random.default_rng(seed)
    self.paused = False
    self.speed = 1.0
    self.stats = Counter()
    self.last_reason = "初始场景"
    self.reset()

  def reset(self, repeat=False):
    if repeat:
      self.nav.sampler.streams = copy.deepcopy(self.initial_streams)
    else:
      self.initial_streams = copy.deepcopy(self.nav.sampler.streams)
      self.scene_seed = int(self.rng.integers(2**31))
    torch.manual_seed(self.scene_seed)
    d = self.data
    mj.mj_resetData(self.model, d)
    d.qpos[:] = self.teacher.reset()[0].numpy()
    self.move_scene(0)
    d.qvel[6:] = self.teacher.dq[0, 0].numpy()
    mj.mj_forward(self.model, d)
    self.steps = 0
    self.episode_goals = 0
    self.stats["episodes"] += 1
    self.action = np.zeros(29)
    self.history = self.proprio().repeat(1, 10, 1)
    self.noise = torch.rand(1, EPISODE_NOISE_DIM) * 2 - 1
    self.images.clear()
    self.depth = None

  def switch_goal(self):
    old = self.nav.state.final_goal.clone()
    xy, yaw = self.location()
    for _ in range(8):
      self.nav.state.goal_node.fill_(-1)
      self.nav._update(self.nav.ids, xy, yaw)
      if not torch.equal(old, self.nav.state.final_goal):
        break
    self.last_reason = "已切换目标"

  def location(self):
    root = torch.tensor(self.data.qpos[None, :7], dtype=torch.float32)
    return root[:, :2], heading_of(root[:, 3:7])

  def proprio(self):
    d = self.data
    obs = np.concatenate(
      (
        -d.xmat[1, 6:9],
        d.sensordata[self.gyro : self.gyro + 3],
        d.qpos[7:] - self.default,
        d.qvel[6:],
        self.action,
      )
    )
    return torch.tensor(obs, dtype=torch.float32).view(1, 1, -1)

  def observe(self):
    # Reset already padded the history with one sample of the initial sensor.
    if self.steps:
      self.history = torch.cat((self.history[:, 1:], self.proprio()), 1)
    q = torch.tensor(self.data.qpos[None], dtype=torch.float32)
    # Render each incoming frame once, then sample the delayed temporal stack.
    frame = self.cameras[self.noisy](
      q[:, :7],
      q[:, 7:],
      torch.zeros(1, dtype=torch.long),
      self.noise,
      self.scene_boxes(),
    ).view(self.frame_shape)
    self.images.append(frame)
    lag = int(torch.randint(self.lag[0], self.lag[1] + 1, ()))
    self.depth = torch.stack(
      [
        self.images[-min(len(self.images), 1 + lag + offset)] for offset in self.offsets
      ],
      1,
    )
    return torch.cat((self.depth.reshape(1, -1), self.nav.state.command), 1)

  @torch.no_grad()
  def step(self, policy):
    if self.paused:
      return
    d = self.data
    self.action = policy(self.observe(), self.history)[0].numpy()
    if not np.isfinite(self.action).all():
      raise ValueError("Non-finite action")
    d.ctrl[:] = (self.default + self.scale * self.action)[self.actuated]
    hit = False
    for j in range(self.substeps):
      self.move_scene((j + 1) / self.substeps)
      mj.mj_step(self.model, d)
      hit = hit or any(
        c.dist <= 0 and (c.geom1 in self.furniture or c.geom2 in self.furniture)
        for c in d.contact
      )
    mj.mj_forward(self.model, d)
    self.steps += 1
    self.advance_navigation()
    self.stats["goals"] += int(self.nav.state.goals_reached[0]) - self.episode_goals
    self.episode_goals = int(self.nav.state.goals_reached[0])
    reasons = []
    if hit:
      reasons.append("碰撞")
    if abs(d.qpos[:2]).max() > 5:
      reasons.append("越界")
    if d.qpos[2] < 0.45 or d.xmat[1, 8] < 0.65:
      reasons.append("摔倒")
    if reasons:
      self.stats.update(reasons)
      self.last_reason = " / ".join(reasons)
      self.reset()
