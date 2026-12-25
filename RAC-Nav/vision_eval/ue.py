"""UnrealZoo runtime. No velocity controller, policy guard or robot reference path."""

import hashlib
import json
import os
from contextlib import contextmanager
from io import BytesIO
from types import SimpleNamespace

import numpy as np
from PIL import Image
from rac_harness import runtime_setup as setup
from rac_harness._runtime.unrealzoo.robot_geometry import (
  character_component_targets,
  prepare_geometry_endpoint,
)
from rac_harness.episode_setup import build_runtime_config, filter_pedestrians
from rac_harness.robot_visuals import VisualRig
from rac_harness.scene_doors import prepare_scene_doors, ue_binary_sha256
from rac_harness.scene_runtime import load_scene_runtime
from rac_harness.simulation.agents.dynamic_agent_spawner import DynamicAgentSpawner
from rac_harness.simulation.envs.dynamic_clock import UESingleTimerMotionClock
from rac_harness.simulation.envs.unrealzoo_track_env import (
  UnrealZooTrackEnv,
  unrealzoo_package_root,
)
from rac_navbench.data.human_appearance import HUMAN_APPEARANCE_IDS
from rac_navbench.data.robot_body_geometry import pedestrian_body
from scipy.spatial.transform import Rotation

from .collision import human_hit, static_hit
from .navigation import ROOT, SIGN
from .visual import Display, angles


def binary():
  files = list((ROOT / "runtime").glob("**/Binaries/Linux/UnrealZoo_UE5_7"))
  if len(files) != 1:
    raise FileNotFoundError(
      "Expected one extracted UnrealZoo 3.1.1 Linux package under vision_eval/runtime"
    )
  return files[0]


def door_navmesh(root, scene, output):
  """Supply the missing door policy only for the published v1.0 dev city pair."""
  source = root / "navmesh" / scene
  if scene != "ModularVictorianCity":
    return source
  raw = (source / "manifest.json").read_bytes()
  manifest = json.loads(raw)
  config = manifest.get("config", manifest)
  if "scene_policy" in config:
    return source
  # SHA256SUMS.txt for dev_city/navmesh/ModularVictorianCity. Do not infer a
  # policy for other geometry or change the original checksummed release.
  if (
    hashlib.sha256(raw).hexdigest()
    != "07a4b89c41436421e8c672b0b79c1a683ee23e5d305446272fa3c5e0a6ab3895"
  ):
    raise ValueError("Missing City door policy on unrecognized manifest")
  with (source / "surface.npz").open("rb") as f:
    if (
      hashlib.file_digest(f, "sha256").hexdigest()
      != "0cb0bf225de75069941a3b50ae083ec6194cc5a0789b94fffd5be3ad85e0714c"
    ):
      raise ValueError("City surface does not match the v1.0 development release")
  config["scene_policy"] = "city_all_leaf_blueprints_removed_v1"
  resolved = output / "door_navmesh"
  resolved.mkdir()
  (resolved / "manifest.json").write_text(json.dumps(manifest, indent=2))
  return resolved


@contextmanager
def world(root, task, nav, robot, output, fast=True):
  exe = binary()
  os.environ.update(
    UnrealEnv=str(ROOT / "runtime"), GYM_UNREALCV_BINARY_OVERRIDE=str(exe)
  )
  scene = task["map_id"]
  door_source = door_navmesh(root, scene, output)
  cfg = json.loads(
    (unrealzoo_package_root() / "envs/setting/Track" / f"{scene}.json").read_text()
  )
  args = SimpleNamespace(
    robot_appearance_id=20,
    resolution=(640, 360),
    human_appearance_ids=HUMAN_APPEARANCE_IDS,
    max_steps=task["max_steps"],
  )
  config = build_runtime_config(cfg, task, args)
  config["env_bin_override"] = str(exe)
  config["robot"]["pointgoal_bootstrap"] = dict(
    start_cm=task["robot"]["start"], yaw_deg=task["robot"]["start_yaw"]
  )
  config["runtime"].update(skip_world_object_color_index=True, reuse_launcher_map=True)
  config["runtime"].update(load_scene_runtime(root)[0].get(scene, {}))
  config["dynamic_navigation"].update(
    clock_policy="ue_motion_windows_v1", control_dt_s=0.1
  )
  if task.get("schema_version") == "racnav_social_activity_episode_v2":
    config["dynamic_navigation"]["pedestrian_control_mode"] = "scripted"
  sim = UnrealZooTrackEnv(config, render_quality=3, offscreen=True)
  try:
    prepare_geometry_endpoint(sim)
    sim.reset(seed=task["episode_seed"])
    client = sim.api.client
    setup.pause_for_setup(client)
    setup.isolate_auxiliary_pawns(sim)
    doors = prepare_scene_doors(
      client,
      scene,
      robot_name=sim.robot_name,
      binary_sha256=ue_binary_sha256(sim),
      episode=task,
      output_dir=output,
      source_root=root,
      scene_navmesh=door_source,
    )
    if not doors["door_open_command_success"]:
      raise RuntimeError("UE doors failed")
    rig = VisualRig(client)
    actor = sim.robot_name

    def call(target, function, args=None):
      return rig.call(target, function, **(args or {}))

    component_call, _, skin = character_component_targets(
      sim, call, rig.prop(actor, "CapsuleComponent"), rig.prop(actor, "Mesh")
    )
    component_call(
      skin, "SetVisibility", dict(bNewVisibility=False, bPropagateToChildren=True)
    )
    rig.call(actor, "SetActorEnableCollision", bNewActorEnableCollision=False)
    rig.call(actor, "SetActorTickEnabled", bEnabled=False)
    rig.call(actor, "SetActorHiddenInGame", bNewHidden=True)
    sim.set_robot_pose(task["robot"]["start"], task["robot"]["start_yaw"])
    people, rejected = filter_pedestrians(task)
    if rejected:
      raise RuntimeError("unsupported official actor types")
    spawner = DynamicAgentSpawner(sim, config, activity_station_policy="record")
    with setup.running_world_for_pedestrian_spawn(client, {}):
      actors = spawner.spawn_from_episode(people, episode=task)
    setup.restore_spawned_actor_initial_poses(spawner, actors, {})
    if actors:
      setup.configure_peer_movement(sim, actors)
    with UESingleTimerMotionClock(client, actor) as clock:
      clock.configure_observation_native_fps(50)
      spawner._runtime_clock = clock
      spawner.start_episode_navigation()
      world_state = UE(rig, clock, spawner, nav, robot, fast)
      world_state.doors = doors
      yield world_state
  finally:
    sim.close()


class UE:
  def __init__(self, rig, clock, spawner, nav, robot, fast=True):
    self.fast = fast
    self.rig, self.clock, self.spawner, self.nav = rig, clock, spawner, nav
    self.actor = spawner.sim_env.robot_name
    self.body_names = [robot.model.body(b).name for b in robot.caps.bodies]
    self.specs = {a["name"]: a["episode_spec"] for a in spawner.actors}
    self.cam, _ = setup.spawn_presentation_camera(spawner.sim_env, None)
    self.chase, _ = setup.spawn_presentation_camera(spawner.sim_env, None)
    if self.cam == self.chase:
      raise RuntimeError("camera allocation")
    self.setcam(self.cam, "size", [192, 192])
    self.setcam(self.cam, "fov", [115])
    self.setcam(self.chase, "size", [800, 450])
    self.setcam(self.chase, "fov", [85])
    if not np.isclose(
      float(rig.request(f"vget /camera/{self.cam}/fov")), 115, atol=0.01
    ):
      raise RuntimeError("wrong camera FOV")
    self.display = Display(rig, self.actor, robot)
    self.views = []
    for yaw, pitch, fx, fy in robot.cam.cfg.projections():
      mount = Rotation.from_euler("ZY", [yaw, pitch]).as_matrix()
      v, u = np.indices((32, 48))
      focal = 96 / np.tan(np.deg2rad(57.5))
      row = np.floor(96 + (v + 0.5 - 16) * focal / fy).astype(int)
      col = np.floor(96 + (u + 0.5 - 24) * focal / fx).astype(int)
      self.views.append((mount, row, col))
    self.sync(robot)
    self.people = self.states(0)

  def setcam(self, cam, key, values):
    result = self.rig.request(f"vset /camera/{cam}/{key} " + " ".join(map(str, values)))
    if str(result).strip().lower() != "ok":
      raise RuntimeError(str(result))

  def states(self, step):
    s = self.spawner
    s._activity_timestamp_s = None
    states = s.snapshot_states()
    if step % 5 == 0:
      s.update_navigation(step // 5, states)
    people = {}
    for state in s.annotate_activity_states(step // 5, states):
      if not state.get("present", True):
        continue
      if state["pose"] is None:
        raise RuntimeError("missing pedestrian pose")
      name = state["id"]
      center = (np.array(state["pose"][:3]) - self.nav.origin) * SIGN / 100
      r, h = pedestrian_body(
        self.specs[name].get("physical_geometry", self.specs[name])
      )
      people[name] = (center, r / 100, h / 100)
    return people

  def sync(self, robot):
    self.display.sync(robot, self.nav)

  def capture(self, robot):
    origin, rotation = robot.pose()
    batch = self.fast and robot.steps % 50 != 0
    if batch:
      # One ordered transport batch. Each render follows its own rotation.
      cmds = [
        f"vset /camera/{self.cam}/location " + " ".join(map(str, self.nav.ue(origin)))
      ]
      for mount, _, _ in self.views:
        cmds.extend(
          [
            f"vset /camera/{self.cam}/rotation "
            + " ".join(map(str, angles(rotation @ mount))),
            f"vget /camera/{self.cam}/depth npy",
          ]
        )
      clock_cmd = self.clock.now_command()
      start_reply, paused, *replies, end_reply = self.rig.client.request(
        [clock_cmd, "vget /action/game/is_paused", *cmds, clock_cmd], timeout=90
      )
      start = self.clock.parse_time_response(start_reply)
      end = self.clock.parse_time_response(end_reply)
      if str(paused).strip().lower() != "true":
        raise RuntimeError("UE running during sensing")
      if len(replies) != len(cmds) or any(
        str(reply).strip().lower() != "ok" for reply in [replies[0], *replies[1::2]]
      ):
        raise RuntimeError("UE camera batch failed")
      images = iter(replies[2::2])
    else:
      start = self.clock.now()
      if not self.clock.paused():
        raise RuntimeError("UE running during sensing")
      self.setcam(self.cam, "location", self.nav.ue(origin))
    views = []
    for mount, row, col in self.views:
      if not batch:
        self.setcam(self.cam, "rotation", angles(rotation @ mount))
      if robot.steps % 50 == 0:
        actual = np.fromstring(
          self.rig.request(f"vget /camera/{self.cam}/location"), sep=" "
        )
        if not np.allclose(actual, self.nav.ue(origin), atol=0.1, rtol=0):
          raise RuntimeError("camera translation mismatch")
        pitch, yaw, roll = map(
          float, self.rig.request(f"vget /camera/{self.cam}/rotation").split()
        )
        actual_rot = Rotation.from_euler(
          "ZYX", [yaw, -pitch, -roll], degrees=True
        ).as_matrix()
        expected = (rotation @ mount) * SIGN[:, None] * SIGN
        if not np.allclose(actual_rot, expected, atol=0.003):
          raise RuntimeError("camera orientation mismatch")
      depth = np.load(
        BytesIO(
          next(images)
          if batch
          else self.rig.request(f"vget /camera/{self.cam}/depth npy")
        ),
        allow_pickle=False,
      ).squeeze()
      if depth.shape != (192, 192):
        raise RuntimeError("UE depth dimensions")
      views.append(depth[row, col].astype(np.float32) / 100)
    if not batch:
      end = self.clock.now()
    if abs(end - start) > 1e-5:
      raise RuntimeError("UE clock moved during sensing")
    return np.stack(views)

  def presentation(self, robot):
    _, yaw = robot.location()
    offset = np.array([-3 * np.cos(yaw.item()), -3 * np.sin(yaw.item()), 1.35])
    location = self.nav.ue(robot.data.qpos[:3] + offset)
    if self.fast:
      replies = self.rig.client.request(
        [
          f"vset /camera/{self.chase}/location " + " ".join(map(str, location)),
          f"vset /camera/{self.chase}/rotation -23 {-np.rad2deg(yaw.item())} 0",
          f'vreflect {self.actor} CALL_JSON SetActorHiddenInGame {{"bNewHidden":false}}',
          f"vget /camera/{self.chase}/lit png",
          f'vreflect {self.actor} CALL_JSON SetActorHiddenInGame {{"bNewHidden":true}}',
        ],
        timeout=90,
      )
      if len(replies) != 5 or any(str(x).strip().lower() != "ok" for x in replies[:2]):
        raise RuntimeError("UE presentation batch failed")
      for i in (2, 4):
        json.loads(replies[i])
      return Image.open(BytesIO(replies[3])).convert("RGB")
    self.setcam(self.chase, "location", location)
    self.setcam(self.chase, "rotation", [-23, -np.rad2deg(yaw.item()), 0])
    self.rig.call(self.actor, "SetActorHiddenInGame", bNewHidden=False)
    try:
      data = self.rig.request(f"vget /camera/{self.chase}/lit png")
      return Image.open(BytesIO(data)).convert("RGB")
    finally:
      self.rig.call(self.actor, "SetActorHiddenInGame", bNewHidden=True)

  def check(self, samples, old):
    hit = human_hit(samples, old, self.people)
    if hit:
      return "pedestrian/" + hit[0] + "/" + self.body_names[hit[1]]
    body = static_hit(
      self.rig.client, self.actor, self.nav, samples, self.body_names, list(self.specs)
    )
    if body:
      return "scene/" + body

  def advance(self, robot, samples):
    old = self.people
    self.clock.advance(robot.dt)
    if (
      self.clock.last_world_ticks != 1
      or abs(
        self.clock._last_terminal_time - self.clock.origin - robot.steps * robot.dt
      )
      > 0.001
    ):
      raise RuntimeError("UE time drift")
    if robot.steps == 1 and self.fast:
      self.clock.enable_unpaced_fixed_tick()
    self.sync(robot)
    self.people = self.states(robot.steps)
    return self.check(samples, old)
