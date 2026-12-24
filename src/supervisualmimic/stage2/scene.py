"""Rigid, translated G1s. Only the controlled robot sees their contact bit."""

import re

import mujoco as mj
import numpy as np

from supervisualmimic.terrain.classroom import add_classroom
from supervisualmimic.terrain.obstacles import parkour_g1_robot_cfg

from .patrol import CENTER_Z, HALF, HULLS

BIT = 1 << 12
VIEWER_SPEED = 1.2  # m/s in browser playback and recordings only
VIEWER_HULLS = HULLS
COLORS = (
  (0.98, 0.27, 0.08, 1),
  (0.1, 0.48, 0.97, 1),
  (0.70, 0.30, 0.95, 1),
  (0.48, 0.84, 0.12, 1),
)


def add_scene(spec, prefix="robot/", *, hulls=HULLS):
  for g in spec.geoms:
    if g.parent.name.startswith(prefix) and (g.contype or g.conaffinity):
      g.conaffinity |= BIT
  add_classroom(spec.worldbody)
  cfg = parkour_g1_robot_cfg()
  source = cfg.spec_fn()
  model = source.compile()
  data = mj.MjData(model)
  for i in range(1, model.njnt):
    for pattern, angle in cfg.init_state.joint_pos.items():
      if re.fullmatch(pattern, model.joint(i).name):
        data.qpos[model.jnt_qposadr[i]] = angle
  mj.mj_forward(model, data)
  # Use the actual standing mesh soles. The feet have no sphere geoms.
  floor = np.inf
  for i, mesh in enumerate(model.geom_dataid):
    if model.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
      continue
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
    z = vertices @ data.geom_xmat[i].reshape(3, 3)[2] + data.geom_xpos[i, 2]
    floor = min(floor, z.min())
  for j, name in enumerate(hulls):
    body = spec.worldbody.add_body(
      name=name.removesuffix("_hull"), mocap=True, pos=(0, 0, CENTER_Z)
    )
    body.add_geom(
      name=name,
      type=mj.mjtGeom.mjGEOM_BOX,
      size=HALF,
      group=3,
      contype=BIT,
      conaffinity=0,
      rgba=(0, 0, 0, 0),
    )
    for g in source.geoms:
      if g.group != 2 or not g.meshname:
        continue
      b = data.body(g.parent.name)
      pos, quat = np.empty(3), np.empty(4)
      mj.mju_mulPose(pos, quat, b.xpos, b.xquat, g.pos, g.quat)
      pos[2] -= floor + HALF[2]
      color = COLORS[j] if "contour" not in g.meshname else (0.14, 0.16, 0.2, 1)
      body.add_geom(
        type=mj.mjtGeom.mjGEOM_MESH,
        meshname=prefix + g.meshname,
        pos=pos,
        quat=quat,
        group=2,
        contype=0,
        conaffinity=0,
        rgba=color,
      )


def place(data, boxes):
  data.mocap_pos[:] = boxes[:, :3]
  data.mocap_quat[:] = boxes[:, 3:7]
