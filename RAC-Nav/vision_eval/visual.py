"""UE presentation using the robot's own body-local mesh vertices."""

import warnings

import numpy as np
from rac_harness.robot_visuals import add_mesh_section, vector
from rac_harness.scene_doors import _batch, _call
from scipy.spatial.transform import Rotation

from .navigation import SIGN


def angles(rot):
  # UE yaw is right-positive, pitch raises the nose, roll lowers the right side.
  with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
    yaw, pitch, roll = Rotation.from_matrix(rot * SIGN[:, None] * SIGN).as_euler(
      "ZYX", degrees=True
    )
  return [-float(pitch), float(yaw), -float(roll)]


def sections(model, body):
  """Vertex clustering keeps the UE reflection payload bounded per moving link."""
  for g in np.flatnonzero(
    (model.geom_bodyid == body) & (model.geom_dataid >= 0) & (model.geom_type == 7)
  ):
    mesh = model.geom_dataid[g]
    i = model.mesh_vertadr[mesh]
    v = model.mesh_vert[i : i + model.mesh_vertnum[mesh]]
    j = model.mesh_faceadr[mesh]
    f = model.mesh_face[j : j + model.mesh_facenum[mesh]]
    v = (
      v @ Rotation.from_quat(np.roll(model.geom_quat[g], -1)).as_matrix().T
      + model.geom_pos[g]
    )
    for resolution in [32, 24, 16, 12, 10, 8, 6]:
      _, idx, inv = np.unique(
        np.rint(v * resolution / np.ptp(v, axis=0).max()),
        axis=0,
        return_index=True,
        return_inverse=True,
      )
      faces = inv.reshape(-1)[f]
      faces = faces[(np.diff(np.sort(faces), axis=1) != 0).all(1)]
      if len(faces) <= 500:
        break
    if not len(faces):
      continue
    pts = v[idx] * 100 * SIGN
    a, b, c = pts[faces].transpose(1, 0, 2)
    normals = np.zeros_like(pts)
    for column in faces.T:
      np.add.at(normals, column, np.cross(c - a, b - a))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    yield pts, faces, normals


class Display:
  def __init__(self, rig, actor, robot):
    self.rig, self.actor = rig, actor
    self.parts = []
    self.created = []
    basic = "/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial"
    for body in robot.caps.bodies:
      count = len(self.parts)
      for pts, faces, normals in sections(robot.model, body):
        color = [0.68, 0.74, 0.81, 1.0] if body % 3 else [0.08, 0.14, 0.2, 1.0]
        for component in add_mesh_section(
          rig, actor, self.created, pts, faces, normals, color, basic
        ):
          self.parts.append((body, component["name"]))
      if len(self.parts) == count:
        raise RuntimeError(f"missing geometry for {body}")

  def sync(self, robot, nav):
    commands = [
      _call(
        self.actor,
        "K2_SetActorLocation",
        dict(
          NewLocation=vector(nav.ue(robot.data.qpos[:3])), bSweep=False, bTeleport=True
        ),
      )
    ]
    for body, name in self.parts:
      xyz = nav.ue(robot.data.xpos[body])
      rotation = angles(robot.data.xmat[body].reshape(3, 3))
      commands.append(
        _call(
          name,
          "K2_SetWorldLocationAndRotation",
          dict(
            NewLocation=vector(xyz),
            NewRotation=dict(zip(["Pitch", "Yaw", "Roll"], rotation, strict=True)),
            bSweep=False,
            bTeleport=True,
          ),
        )
      )
    _batch(self.rig.client, commands)
    if robot.steps % 50 == 0:
      commands = [_call(name, "K2_GetComponentToWorld", {}) for _, name in self.parts]
      for (body, name), reply in zip(
        self.parts, _batch(self.rig.client, commands), strict=True
      ):
        transform = reply["ReturnValue"]
        actual = np.array([transform[k] for k in "XYZ"])
        expected = nav.ue(robot.data.xpos[body])
        if not np.allclose(actual, expected, atol=0.2, rtol=0):
          raise RuntimeError(f"UE link position mismatch on {name}")
        actual_rot = Rotation.from_euler(
          "ZYX",
          [transform["Yaw"], -transform["Pitch"], -transform["Roll"]],
          degrees=True,
        ).as_matrix()
        expected_rot = robot.data.xmat[body].reshape(3, 3) * SIGN[:, None] * SIGN
        if not np.allclose(actual_rot, expected_rot, atol=0.003):
          raise RuntimeError(f"UE link orientation mismatch on {name}")
