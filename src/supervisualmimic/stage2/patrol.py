"""Independent LP-NavOA loops. Phase is distance along a closed curve in metres."""

import numpy as np
import torch

from supervisualmimic.teacher.database import DT
from supervisualmimic.terrain.command import heading_of

PATROL_DIM = 8
POSITION_SCALE_M = 3.0
VELOCITY_SCALE_MPS = 3.0
SPEED = 1.5
STRIDE = SPEED * DT
HALF = (0.25, 0.28, 0.69)
HULLS = ("patrol_1_hull", "patrol_2_hull")


def loop(x, y):
  return (
    (-x, -y),
    (4.16, -y),
    (4.16, y),
    (-4.16, y),
    (-4.16, -y),
    (-x, -y),
    (-x, 4.37),
    (x, 4.37),
    (x, -4.37),
    (-x, -4.37),
  )


ROUTES = (loop(2.04, 1.28), loop(1.16, 1.92))


def sample_loop(vertices, count=32768):
  # Same 30 cm quadratic corners as the source. Resample by arc length
  # once, interpolating unit tangents instead of angles at the pi wrap.
  v = np.asarray(vertices)
  outgoing = np.sign(np.roll(v, -1, axis=0) - v)
  incoming = np.roll(outgoing, 1, axis=0)
  t = np.linspace(0, 1, 101)[None, :, None]
  a, b = incoming[:, None], outgoing[:, None]
  p = v[:, None] + 0.30 * (t**2 * b - (1 - t) ** 2 * a)
  direction = (1 - t) * a + t * b
  direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
  curve = np.concatenate((p, direction), -1).reshape(-1, 4)
  curve = np.vstack((curve, curve[:1]))
  s = np.r_[0, np.linalg.norm(np.diff(curve[:, :2], axis=0), axis=-1).cumsum()]
  grid = np.linspace(0, s[-1], count + 1)
  return s[-1], np.stack([np.interp(grid, s, c) for c in curve.T], -1)


class Routes:
  def __init__(self, device):
    lengths, tables = zip(*(sample_loop(r) for r in ROUTES), strict=True)
    self.length = torch.tensor(lengths, device=device, dtype=torch.float32)
    self.table = torch.tensor(np.stack(tables), device=device, dtype=torch.float32)

  def pose(self, route, phase):
    n = self.table.size(1) - 1
    u = (phase / self.length[route]).remainder(1) * n
    i = u.long().clamp_max(n - 1)
    p = torch.lerp(self.table[route, i], self.table[route, i + 1], (u - i)[..., None])
    return p[..., :2], torch.atan2(p[..., 3], p[..., 2])

  def observation(self, route, phase, root, velocity_xy):
    """Current [dx, dy, dvx, dvy] per ID in the robot's yaw frame, unclipped."""
    xy, yaw = self.pose(route, phase)
    velocity = SPEED * torch.stack((yaw.cos(), yaw.sin()), -1)
    delta = (xy - root[:, None, :2]) / POSITION_SCALE_M
    relative = (velocity - velocity_xy[:, None, :2]) / VELOCITY_SCALE_MPS
    heading = heading_of(root[:, 3:7])
    c, s = heading.cos()[:, None], heading.sin()[:, None]

    def local(v):
      x, y = v.unbind(-1)
      return c * x + s * y, c * y - s * x

    return torch.stack((*local(delta), *local(relative)), -1).flatten(1)

  def boxes(self, route, phase):
    xy, yaw = self.pose(route, phase)
    z = torch.zeros_like(yaw)
    return torch.cat(
      (
        xy,
        torch.stack(
          (
            z + HALF[2],
            (yaw / 2).cos(),
            z,
            z,
            (yaw / 2).sin(),
            *(z + 2 * h for h in HALF),
          ),
          -1,
        ),
      ),
      -1,
    )


class Patrol:
  def __init__(self, n, device, seed):
    self.routes = Routes(device)
    self.generator = torch.Generator(device=device).manual_seed(seed + 1001)
    self.route = torch.zeros(n, 2, device=device, dtype=torch.long)
    self.origin = torch.zeros(n, 2, device=device)
    self.age = torch.zeros(n, device=device, dtype=torch.long)

  @property
  def phase(self):
    return self.origin + self.age[:, None] * STRIDE

  def reset(self, ids, robot):
    device = ids.device
    route = torch.randint(2, (len(ids), 2), device=device, generator=self.generator)
    phase = (
      torch.rand(route.shape, device=device, generator=self.generator)
      * self.routes.length[route]
    )
    # A nearby start is moved along its own lane only. Never compare patrols.
    for _ in range(2):
      near = (self.routes.pose(route, phase)[0] - robot[:, None]).norm(dim=-1) < 1.2
      phase = phase + near * 3.5
    self.route[ids], self.origin[ids], self.age[ids] = route, phase, 0

  def boxes(self, offset=0.0):
    return self.routes.boxes(self.route, self.phase + STRIDE * offset)
