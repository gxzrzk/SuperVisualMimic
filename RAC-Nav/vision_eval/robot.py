"""Frozen Stage 1/2 Vision playback with a plane and external metric depth."""

import re
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch
from mjlab.scene import Scene
from scipy.spatial.transform import Rotation

from supervisualmimic import recipes
from supervisualmimic.representations import PROPRIO_NOISE_HALF_WIDTHS
from supervisualmimic.stage1.environment import configure
from supervisualmimic.stage1.playback import Playback, checkpoints, load_policy
from supervisualmimic.tasks.terrain_env_cfgs import terrain_gencoord_env_cfg
from supervisualmimic.terrain.body_shape import fit_body_capsules
from supervisualmimic.terrain.depth import DepthCamera
from supervisualmimic.terrain.depth_noise import EPISODE_NOISE_DIM


def default_weights():
  runs = checkpoints(Path("../logs/stage2"))
  if not runs:
    raise FileNotFoundError("Pass --checkpoint pointing to vision.pt")
  return next(iter(next(iter(runs.values())).values()))


def stage2_start(yaw):
  """Select DodgeTeacher's idle frame without constructing a teacher or patrol."""
  from supervisualmimic import paths
  from supervisualmimic.teacher.controller import align
  from supervisualmimic.teacher.database import MotionDatabase

  db = MotionDatabase(paths.data_dir() / "dodge_v2/train/walk", smooth_legs=True)
  original = torch.tensor(["_v2_" not in p.stem for p in db.files])
  candidates = db.valid[original[db.clip[db.valid]]]
  cost = (
    db.velocity.square().sum(-1) + 0.01 * db.dq.square().sum(-1) + ~db.support.all(-1)
  )
  idle = candidates[cost[candidates].argmin()]
  root = torch.tensor(
    [[0, 0, 0, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]], dtype=torch.float32
  )
  return align(db, idle[None], root)[0, 0].numpy(), db.dq[idle].numpy()


class Robot:
  location = Playback.location

  def __init__(self, path=None, seed=42, noisy=False, proprio_noise=False):
    torch.manual_seed(seed)
    self.weights = Path(path or default_weights()).resolve()
    self.policy = load_policy(self.weights)
    recipe = recipes.get("five-view")
    cfg = recipe.make_runner_cfg()
    env = terrain_gencoord_env_cfg()
    recipe.prepare_env(env)
    configure(env, cfg)
    env.scene.sensors = ()

    def floor(spec):
      spec.worldbody.add_geom(
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        friction=[1, 0.005, 0.0001],
        name="ground",
      )

    env.scene.spec_fn = floor
    self.model = m = Scene(env.scene, "cpu").compile()
    env.sim.mujoco.apply(m)
    self.data = mj.MjData(m)
    self.substeps = env.decimation
    self.dt = m.opt.timestep * self.substeps
    if abs(self.dt - 0.02) > 1e-7 or m.nu != 29:
      raise ValueError("Expected 50 Hz G1")
    self.gyro = int(m.sensor("robot/imu_ang_vel").adr[0])
    self.default = m.key_qpos[0, 7:].copy()
    self.actuated = m.actuator_trnid[:, 0] - 1
    scales = env.actions["joint_pos"].scale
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
    ids = [i for i in range(1, m.nbody) if m.body(i).name.startswith("robot/")]
    self.caps = fit_body_capsules(m, ids)
    indexing = SimpleNamespace(
      body_ids=torch.tensor(ids), joint_q_adr=torch.arange(7, m.nq)
    )
    stub = SimpleNamespace(
      scene={"robot": SimpleNamespace(indexing=indexing)},
      sim=SimpleNamespace(mj_model=m),
    )
    vision = cfg.tasks.vision
    c = replace(vision.camera, noise=replace(vision.camera.noise, enabled=noisy))
    self.cam = DepthCamera(stub, torch.empty(1, 0, 10), c)
    self.offsets = c.frame_offsets
    self.lag = vision.lag
    self.images = deque(maxlen=self.lag[1] + self.offsets[-1] + 1)
    self.noise = torch.rand(1, EPISODE_NOISE_DIM) * 2 - 1
    self.mount = np.array(c.pos)
    self.tilt = np.eye(3)
    if noisy:
      self.mount += self.noise[0, :3].numpy() * np.array(c.noise.mount_shift)
      self.tilt = Rotation.from_euler(
        "xyz", self.noise[0, 3:6].numpy() * np.array(c.noise.mount_tilt)
      ).as_matrix()
    self.torso = m.body("robot/torso_link").id
    self.jitter = proprio_noise
    self.bounds = torch.repeat_interleave(
      torch.tensor(list(PROPRIO_NOISE_HALF_WIDTHS.values())),
      torch.tensor([3, 3, 29, 29, 29]),
    )
    self.reset(0)

  def reset(self, yaw, start_pose="keyframe"):
    d = self.data
    if start_pose == "stage2":
      mj.mj_resetData(self.model, d)
      d.qpos[:], d.qvel[6:] = stage2_start(yaw)
    elif start_pose == "keyframe":
      mj.mj_resetDataKeyframe(self.model, d, 0)
      d.qpos[:2] = 0
      d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    else:
      raise ValueError(start_pose)
    mj.mj_forward(self.model, d)
    self.action = np.zeros(29)
    self.history = self.proprio().repeat(1, 10, 1)
    self.images.clear()
    self.steps = 0

  def proprio(self):
    obs = Playback.proprio(self)
    return obs + (torch.rand_like(obs) * 2 - 1) * self.bounds if self.jitter else obs

  def pose(self):
    rot = self.data.xmat[self.torso].reshape(3, 3)
    return self.data.xpos[self.torso] + rot @ self.mount, rot @ self.tilt

  def capsules(self):
    c = self.caps
    rot = self.data.xmat[c.bodies].reshape(-1, 3, 3)
    pos = self.data.xpos[c.bodies]
    return np.column_stack(
      [pos + np.einsum("nij,nj->ni", rot, x) for x in (c.start, c.end)] + [c.radius]
    )

  @torch.inference_mode()
  def act(self, depth, command):
    if depth.shape != (5, 32, 48) or not np.isfinite(depth).all() or np.min(depth) < 0:
      raise ValueError("invalid five-view optical depth")
    if self.steps:
      self.history = torch.cat((self.history[:, 1:], self.proprio()), 1)
    cam = self.cam
    q = torch.tensor(self.data.qpos[None], dtype=torch.float32)
    pos, quat = cam._body_poses(q[:, :7], q[:, 7:])
    origin, rot = self.pose()
    rays = cam._rays @ torch.tensor(rot.T, dtype=torch.float32)
    own = cam._cast_at_robot(
      torch.tensor(origin[None], dtype=torch.float32),
      rays[None],
      pos[:, 1:],
      quat[:, 1:],
      q[:, :7],
      q[:, 7:],
    )
    raw = torch.minimum(
      own * cam._ray_cos, torch.as_tensor(depth, dtype=torch.float32).reshape(1, -1)
    )
    image = cam.process_depth(
      raw.clamp(cam.cfg.near, cam.cfg.far), self.noise, int(cam.cfg.noise.enabled)
    )
    self.images.append(image.reshape(5, 32, 48))
    lag = int(torch.randint(self.lag[0], self.lag[1] + 1, ()))
    self.depth = torch.stack(
      [self.images[-min(len(self.images), 1 + lag + i)] for i in self.offsets], 1
    )
    vision = torch.cat([self.depth.reshape(1, -1), command.reshape(1, 2).float()], 1)
    self.action = self.policy(vision, self.history)[0].numpy()
    if not np.isfinite(self.action).all():
      raise ValueError("invalid action")
    self.data.ctrl[:] = (self.default + self.scale * self.action)[self.actuated]

  def advance(self):
    samples = [self.capsules()]
    for _ in range(self.substeps):
      mj.mj_step(self.model, self.data)
      mj.mj_forward(self.model, self.data)
      samples.append(self.capsules())
    self.steps += 1
    return np.stack(samples)

  def fallen(self):
    return self.data.qpos[2] < 0.45 or self.data.xmat[1, 8] < 0.65
