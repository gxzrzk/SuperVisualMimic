"""Offline contracts. No renderer or training required."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .collision import gaps, human_hit, static_hit
from .main import plane
from .navigation import ROOT, Surface, read_task
from .robot import Robot
from .visual import angles, sections


class Geometry(unittest.TestCase):
  def test_rotation(self):
    for a in [[10, 20, 30], [0, -90, 0], [91, 0, 0]]:
      r = Rotation.from_euler("ZYX", a, degrees=True).as_matrix()
      np.testing.assert_allclose(angles(r), [-a[1], -a[0], a[2]], atol=1e-8)

  def test_contact(self):
    caps = np.array([[0, 0, 1.0, 1.0, 0, 1.0, 0.1], [1.0, 0, 2.0, 1.0, 0, 2.0, 0.1]])
    np.testing.assert_allclose(
      gaps(caps, np.array([0.5, 0.3, 1]), 0.2, 0.4)[0], 0, atol=1e-8
    )
    self.assertGreater(gaps(caps, np.array([0.5, 0.3, 1]), 0.2, 0.4)[1], 0.4)
    crossing = {"p": (np.array([0.5, -1.0, 1.0]), 0.15, 0.5)}
    after = {"p": (np.array([0.5, 1.0, 1.0]), 0.15, 0.5)}
    self.assertEqual(human_hit([caps] * 5, crossing, after), ("p", 0))


class Integration(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.robot = Robot()
    cls.task = read_task(ROOT / "data", "Storagehouse", "static", 9)
    cls.task.pop("reference_path", None)
    cls.nav = Surface(cls.task, ROOT / "data")

  def test_stage2_start(self):
    robot = self.robot
    self.addCleanup(robot.reset, 0)
    robot.reset(self.nav.yaw, "stage2")
    xy, yaw = robot.location()
    np.testing.assert_allclose(xy.numpy(), 0, atol=1e-6)
    self.assertAlmostEqual(float(yaw.item()), self.nav.yaw, places=5)
    self.assertGreater(np.linalg.norm(robot.data.qvel[6:]), 0)
    self.assertFalse(robot.fallen())
    self.assertTrue(torch.isfinite(robot.history).all())

  def test_route(self):
    self.assertLess(np.linalg.norm(self.nav.path[-1] - self.nav.goal), 0.1)
    self.assertLess(np.linalg.norm(self.nav.path[0]), 0.1)
    self.assertLess(
      np.max(np.linalg.norm(np.diff(self.nav.path, axis=0), axis=1)), 0.08
    )
    np.testing.assert_allclose(
      self.nav.ue([*self.nav.goal, 0])[:2], self.task["robot"]["goal"][:2]
    )
    with self.assertRaises(ValueError):
      Surface(read_task(ROOT / "data", "Storagehouse", "static", 4), ROOT / "data")

  def test_crowd_pairing(self):
    from rac_harness.episode_setup import filter_pedestrians

    for level in ["dynamic_moderate", "dynamic_high"]:
      task = read_task(ROOT / "data", "Storagehouse", level, 9)
      for key in ("start", "start_yaw", "goal"):
        np.testing.assert_allclose(task["robot"][key], self.task["robot"][key])
      people, rejected = filter_pedestrians(task)
      self.assertTrue(people)
      self.assertFalse(rejected)
      self.assertEqual(len(people), task["dynamic_agent_count"])

  def test_geometry(self):
    robot = self.robot
    for body in robot.caps.bodies:
      meshes = list(sections(robot.model, body))
      self.assertTrue(meshes, robot.model.body(body).name)
      for v, f, n in meshes:
        self.assertTrue(np.isfinite(n).all())
        self.assertLess(f.max(), len(v))

  def test_depth_action(self):
    r = self.robot
    r.reset(self.nav.yaw)
    r.act(plane(r), self.nav.command(r))
    self.assertEqual(r.action.shape, (29,))
    self.assertEqual(r.depth.shape, (5, 3, 32, 48))
    self.assertEqual(r.history.shape, (1, 10, 93))
    self.assertLessEqual(r.depth.abs().max(), 0.5)
    self.assertEqual(r.advance().shape, (r.substeps + 1, len(r.caps.bodies), 7))

  def test_projection(self):
    # The camera follows the torso even during a combined roll/pitch/yaw.
    r = self.robot
    r.reset(0)
    import mujoco

    r.data.qpos[3:7] = np.roll(
      Rotation.from_euler("xyz", [0.15, 0.12, 0.4]).as_quat(), 1
    )
    mujoco.mj_forward(r.model, r.data)
    q = torch.tensor(r.data.qpos[None], dtype=torch.float32)
    origin, rot = r.cam.pose(q[:, :7], q[:, 7:])
    np.testing.assert_allclose(r.pose()[0], origin[0].numpy(), atol=1e-6)
    np.testing.assert_allclose(r.pose()[1], rot[0].numpy(), atol=1e-6)
    r.reset(0)

  def test_trace(self):
    samples = self.robot.capsules()[None]
    names = [self.robot.model.body(i).name for i in self.robot.caps.bodies]
    with patch(
      "vision_eval.collision._batch", return_value=[{"ReturnValue": True}] * len(names)
    ):
      self.assertEqual(static_hit(None, "g1", self.nav, samples, names, []), names[0])
    with patch("vision_eval.collision._batch", return_value=[{}] * len(names)):
      with self.assertRaises(RuntimeError):
        static_hit(None, "g1", self.nav, samples, names, [])

  def test_sensor_contract(self):
    from io import BytesIO
    from unittest.mock import Mock

    from .navigation import SIGN
    from .ue import UE

    robot = self.robot
    robot.reset(0.5)
    rig, clock, spawner = Mock(), Mock(), Mock()
    clock.now.return_value = 0.0
    clock.paused.return_value = True
    spawner.actors = []
    spawner.annotate_activity_states.return_value = []
    frames = []
    geometry = {}

    def request(command):
      verb, path, *values = command.split()
      key = path.split("/")[-1]
      if verb == "vset":
        geometry[key] = " ".join(values)
        return "ok"
      if key == "depth":
        out = BytesIO()
        frames.append(geometry["rotation"])
        np.save(out, np.full((192, 192), len(frames) * 100))
        return out.getvalue()
      if key == "fov":
        return "115"
      return geometry[key]

    rig.request.side_effect = request
    with (
      patch("vision_eval.ue.Display"),
      patch(
        "vision_eval.ue.setup.spawn_presentation_camera", side_effect=[(1, {}), (2, {})]
      ),
    ):
      world = UE(rig, clock, spawner, self.nav, robot)
      image = world.capture(robot)
      np.testing.assert_array_equal(image[:, 0, 0], [1, 2, 3, 4, 5])
      self.assertEqual(image.shape, (5, 32, 48))
      directions = []
      for orientation in frames:
        pitch, yaw, roll = map(float, orientation.split())
        directions.append(
          Rotation.from_euler("ZYX", [yaw, -pitch, -roll], degrees=True).as_matrix()[
            :, 0
          ]
          * SIGN
        )
      axes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]])
      np.testing.assert_allclose(directions, axes @ robot.pose()[1].T, atol=1e-6)
      # The batched path must preserve the same five poses and clock boundary.
      robot.steps = 1
      clock.now_command.return_value = "time"
      clock.parse_time_response.side_effect = float

      def batch(commands, timeout):
        self.assertEqual(commands[:2], ["time", "vget /action/game/is_paused"])
        self.assertEqual(commands[-1], "time")
        return ["0", "true", *[request(c) for c in commands[2:-1]], "0"]

      rig.client.request.side_effect = batch
      np.testing.assert_array_equal(world.capture(robot)[:, 0, 0], [6, 7, 8, 9, 10])
      self.assertEqual(frames[:5], frames[5:])
      clock.parse_time_response.side_effect = [0, 0.02]
      with self.assertRaisesRegex(RuntimeError, "clock moved"):
        world.capture(robot)
      robot.steps = 0
      clock.paused.return_value = False
      with self.assertRaises(RuntimeError):
        world.capture(robot)

  def test_city_door_manifest(self):
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from .ue import door_navmesh

    city = "ModularVictorianCity"
    root = ROOT / "data/dev_city"
    source = root / "navmesh" / city
    original = (source / "manifest.json").read_bytes()
    with TemporaryDirectory(dir=ROOT / ".tmp") as tmp:
      out = Path(tmp)
      resolved = door_navmesh(root, city, out)
      self.assertEqual(resolved.parent, out)
      self.assertEqual(
        json.loads((resolved / "manifest.json").read_text())["scene_policy"],
        "city_all_leaf_blueprints_removed_v1",
      )
      self.assertEqual((source / "manifest.json").read_bytes(), original)
      other = out / "navmesh" / city
      other.mkdir(parents=True)
      manifest = other / "manifest.json"
      manifest.write_bytes(original)
      (other / "surface.npz").write_bytes(b"unrecognized")
      with self.assertRaisesRegex(ValueError, "surface"):
        door_navmesh(out, city, out)
      manifest.write_text(json.dumps(dict(map_id=city)))
      with self.assertRaisesRegex(ValueError, "manifest"):
        door_navmesh(out, city, out)
      manifest.write_text(json.dumps(dict(map_id=city, scene_policy="other")))
      self.assertEqual(door_navmesh(out, city, out), other)

  def test_city(self):
    root = ROOT / "data/dev_city"
    nav = Surface(read_task(root, "ModularVictorianCity", "static", 5), root)
    self.assertLess(np.linalg.norm(nav.path[-1] - nav.goal), 0.2)


class MonitorTests(unittest.TestCase):
  def test_controls(self):
    from concurrent.futures import ThreadPoolExecutor

    from .monitor import Controls

    for action in ["stop", "resume"]:
      ui = Controls(ROOT, "scene")
      self.assertTrue(ui.command("pause"))
      with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(ui.boundary)
        try:
          with ui.cv:
            self.assertTrue(
              ui.cv.wait_for(lambda ui=ui: ui.state["phase"] == "paused", timeout=2)
            )
          self.assertFalse(future.done())
        finally:
          ui.command(action)
        self.assertEqual(future.result(timeout=2), action == "resume")

  def test_http(self):
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from .monitor import monitor

    with monitor(ROOT, "scene", 0) as ui:
      url = f"http://127.0.0.1:{ui.port}"
      with urlopen(url + "/state", timeout=2) as response:
        self.assertIn(b"loading", response.read())
      with self.assertRaises(HTTPError) as exc:
        urlopen(Request(url + "/pause", method="POST"), timeout=2)
      self.assertEqual(exc.exception.code, 403)
      request = Request(
        url + "/stop", method="POST", headers={"X-Vision-Run": ROOT.name}
      )
      with urlopen(request, timeout=2) as response:
        self.assertEqual(response.status, 200)
      self.assertFalse(ui.boundary())


class ReplayTests(unittest.TestCase):
  def test_finalize(self):
    import subprocess
    from io import BytesIO
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import imageio_ffmpeg
    from PIL import Image

    from .replay import Replay

    def jpeg(color):
      data = BytesIO()
      Image.new("RGB", (64, 48), color).save(data, format="JPEG")
      return data.getvalue()

    with TemporaryDirectory(dir=ROOT / ".tmp") as tmp:
      folder = Path(tmp)
      with self.assertRaisesRegex(RuntimeError, "simulation error"):
        with Replay(folder) as video:
          video.append(1, jpeg("black"))
          video.append(6, jpeg("gray"))
          video.append(6, jpeg("white"))
          raise RuntimeError("simulation error")
      self.assertEqual(list(folder.iterdir()), [folder / "replay.mp4"])
      self.assertEqual(imageio_ffmpeg.count_frames_and_secs(str(video.out)), (6, 0.12))
      raw = subprocess.check_output(
        [
          imageio_ffmpeg.get_ffmpeg_exe(),
          "-v",
          "error",
          "-i",
          str(video.out),
          "-f",
          "rawvideo",
          "-pix_fmt",
          "gray",
          "pipe:1",
        ]
      )
      frames = np.frombuffer(raw, dtype=np.uint8).reshape(6, 48, 64)
      self.assertLess(frames[4].max(), 10)
      self.assertGreater(frames[5].min(), 240)

  def test_empty_replay(self):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from .replay import Replay

    with TemporaryDirectory(dir=ROOT / ".tmp") as tmp:
      with Replay(Path(tmp)):
        pass
      self.assertFalse(list(Path(tmp).iterdir()))
