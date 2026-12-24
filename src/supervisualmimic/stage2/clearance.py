"""Pose-dependent clearance between G1 collision probes and yawed patrol boxes."""

import math

import torch
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import quat_apply

from supervisualmimic.teacher.database import rotate
from supervisualmimic.terrain.features import _probe_points
from supervisualmimic.terrain.obstacles import parkour_g1_robot_cfg

from .patrol import CENTER_Z, HALF

BUFFER = 0.05
# Saturate before the broad-phase cutoff so entry into the narrow phase
# cannot create a spurious jump in the barrier residual.
REACH = 0.25


def box_risk(points, radii):
  """Signed surface gap and approximate projected overlap, in the patrol frame."""
  x, y, z = points.unbind(-1)
  dx = x.abs() - HALF[0]
  dy = y.abs() - HALF[1]
  dz = (z - CENTER_Z).abs() - HALF[2]
  outside = (dx.relu().square() + dy.relu().square() + dz.relu().square()).sqrt()
  inside = torch.maximum(torch.maximum(dx, dy), dz).clamp_max(0)
  gap = (outside + inside - radii).amin(-1)

  # Envelope of the probes at relevant heights. A bounding rectangle can
  # overlap at a corner even with a clear body, so gate it on actual intrusion.
  miss_z = dz > radii

  def fraction(coord, half):
    lo = (coord - radii).masked_fill(miss_z, torch.inf).amin(-1)
    hi = (coord + radii).masked_fill(miss_z, -torch.inf).amax(-1)
    width = (hi.clamp_max(half) - lo.clamp_min(-half)).relu()
    return width / (hi - lo).clamp_min(1e-6)

  overlap = fraction(x, HALF[0]) * fraction(y, HALF[1])
  return gap, overlap * (gap < 0)


class BodyClearance:
  def __init__(self, db):
    model = parkour_g1_robot_cfg().spec_fn().compile()
    rows, local, radius = _probe_points(
      model, list(range(1, model.nbody)), capsule_midpoints=True
    )
    used = sorted(set(rows))
    self.fk = ForwardKinematics(
      model,
      torch.arange(1, model.nbody),
      torch.arange(7, model.nq),
      torch.tensor(used),
      device=str(db.device),
    )
    self.rows = torch.tensor([used.index(r) for r in rows], device=db.device)
    self.local = db.pose.new_tensor(local)
    self.radii = db.pose.new_tensor(radius)
    self.offsets = torch.cat([self.probes(p) for p in db.pose.split(1024)])
    self.extent = (self.offsets[..., :2].norm(dim=-1) + self.radii).amax(1)

  def probes(self, pose):
    # Offsets relative to root XY, absolute Z. Include the actual incoming
    # pose when evaluating the transition, even if tracking has drifted.
    zeros = torch.zeros_like(pose[:, :3])
    pos, quat, _, _ = self.fk(
      pose[:, :3],
      pose[:, 3:7],
      pose[:, 7:],
      zeros,
      zeros,
      torch.zeros_like(pose[:, 7:]),
    )
    pos = pos[:, self.rows]
    pos[..., :2] -= pose[:, None, :2]
    return pos + quat_apply(quat[:, self.rows], self.local.expand_as(pos))

  def evaluate(self, root, frames, theta, previous, blend, patrol, yaw, gamma):
    """Evaluate only nearby (row, candidate, time, patrol) tuples."""
    delta = root[..., None, :] - patrol[:, None]
    extent = self.extent[frames]
    early = len(blend)
    old_extent = (previous[..., :2].norm(dim=-1) + self.radii).amax(-1)
    extent[..., :early] = torch.maximum(extent[..., :early], old_extent[:, None])
    bound = extent + math.hypot(*HALF[:2]) + REACH + BUFFER
    near = delta.square().sum(-1) < bound[..., None].square()
    h = root.new_full(near.shape, REACH)
    overlap = torch.zeros_like(h)
    # Bound temporary allocations even if many environments start together.
    for pairs in near.nonzero().split(32768):
      if not len(pairs):
        continue
      b, k, t, j = pairs.unbind(1)
      offsets = self.offsets[frames[b, k, t]]
      offsets[..., :2] = rotate(offsets[..., :2], theta[b, k, None])
      # Blend only the early samples. Clamp the index for the unused tail.
      u = t.clamp_max(early - 1)
      weight = torch.where(t < early, blend[u], 1.0)
      points = torch.lerp(previous[b, u], offsets, weight[:, None, None])
      points[..., :2] = rotate(
        points[..., :2] + delta[b, k, t, j, None], -yaw[b, t, j, None]
      )
      gap, area = box_risk(points, self.radii)
      h[b, k, t, j] = (gap - BUFFER).clamp_max(REACH)
      overlap[b, k, t, j] = area
    residual = h[..., 1:, :] - (1 - gamma) * h[..., :-1, :]
    # First physical intersection, in samples. The sentinel is beyond the horizon.
    samples = torch.arange(h.shape[-2], device=h.device)
    first_hit = torch.where(h.amin(-1) < -BUFFER, samples, len(samples)).amin(-1)
    return residual.amin((-2, -1)), h.amin((-2, -1)), overlap.amax((-2, -1)), first_hit
