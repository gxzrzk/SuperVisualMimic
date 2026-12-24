"""Indoor patrols starting on distinct sides of the room. Phase is distance along an itinerary in metres."""

import numpy as np
import torch

from supervisualmimic.teacher.database import DT
from supervisualmimic.terrain.command import heading_of

POSITION_SCALE_M = 3.0
VELOCITY_SCALE_MPS = 3.0
SPEED = 1.5
STRIDE = SPEED * DT
HALF = (0.25, 0.28, 0.69)
CENTER_Z = HALF[2] + 0.20  # Both soles and hull bottom clear the floor by 20 cm.
HULLS = tuple(f"patrol_{i}_hull" for i in range(1, 5))
# Negative route codes travel with each replay row, even after shuffling.
INACTIVE_ROUTE = -1
PARK_XY = 50.0


# Store a whole episode in one replay int64 per patrol. Each base-14 digit
# selects one of seven other endpoints and breaks shortest-path ties.
NETWORKS = ((2.04, 1.28), (1.16, 1.92))
# Zero-based endpoint pairs in network_nodes, ordered east, south, north, west.
EDGE_ENDPOINTS = ((0, 3), (1, 6), (2, 5), (4, 7))
TRIPS = 14
ROUTE_COUNT = 2 * 8 * 14**TRIPS


def patrol_box_velocity(boxes):
  """Use the outgoing segment heading, including at instantaneous turns."""
  w, z = boxes[..., 3], boxes[..., 6]
  return SPEED * torch.stack(
    (w.square() - z.square(), 2 * w * z, torch.zeros_like(w)), -1
  )


def network_nodes(x, y):
  # Endpoints 1..8 and internal junctions 9..12 in the approved preview.
  a, b = 4.16, 4.37
  return (
    (a, -y),
    (x, -b),
    (x, b),
    (a, y),
    (-a, y),
    (-x, b),
    (-x, -b),
    (-a, -y),
    (x, -y),
    (x, y),
    (-x, y),
    (-x, -y),
  )


def path_nodes(start, choice):
  """Zero-based indices. Opposite junctions have two equal-length paths."""
  end = (start + 1 + choice // 2) % 8
  src, dst = start // 2, end // 2
  delta = (dst - src) % 4
  path = [start, 8 + src]
  if delta == 2:
    path.append(8 + (src + (1 if choice % 2 == 0 else -1)) % 4)
  if delta:
    path.append(8 + dst)
  return [*path, end]


class Routes:
  def __init__(self, device, *, speed=SPEED):
    self.speed = speed
    # Precompute the four or fewer straight segments of every possible trip.
    paths = [path_nodes(i, j) for i in range(8) for j in range(14)]
    indices = [path + [path[-1]] * (5 - len(path)) for path in paths]
    nodes = np.array([network_nodes(*xy) for xy in NETWORKS])
    points = nodes[:, indices].reshape(-1, 5, 2)
    delta = np.diff(points, axis=1)
    distance = np.abs(delta).sum(-1)
    ends = distance.cumsum(1)
    starts = ends - distance
    # The last real segment also owns its endpoint at the mirror boundary.
    ends[ends >= ends[:, -1:]] = np.inf
    self.length = torch.tensor(distance.sum(1), device=device, dtype=torch.float32)
    self.ends = torch.tensor(ends[:, :3], device=device, dtype=torch.float32)
    self.segments = torch.tensor(
      np.concatenate((points[:, :-1], np.sign(delta), starts[..., None]), axis=-1),
      device=device,
      dtype=torch.float32,
    )
    self.divisors = torch.tensor([16 * 14**i for i in range(TRIPS)], device=device)

  def trips(self, route):
    # The low bit is A/B, the next three bits encode the initial endpoint.
    choice = (route[..., None] // self.divisors) % 14
    offset = choice // 2 + 1
    start = ((route[..., None] // 2) + offset.cumsum(-1) - offset) % 8
    return ((route[..., None] % 2) * 8 + start) * 14 + choice

  def pose(self, route, phase):
    # Decode once per patrol, broadcasting over all requested history/future
    # timestamps. Endpoints reverse immediately, without interpolating yaw.
    trips = self.trips(route)
    ends = self.length[trips].cumsum(-1)
    # Even the shortest itinerary exceeds the episode plus spawn offset and
    # forecast. Mirror at the far end for longer standalone playback.
    total = ends[..., -1]
    u = phase.remainder(2 * total)
    reverse = u >= total
    u = torch.where(reverse, 2 * total - u, u)
    i = (u[..., None] >= ends).sum(-1, keepdim=True).clamp_max(TRIPS - 1)
    trip = trips.expand(*u.shape, TRIPS).gather(-1, i).squeeze(-1)
    before = torch.nn.functional.pad(ends[..., :-1], (1, 0))
    local = u - before.expand(*u.shape, TRIPS).gather(-1, i).squeeze(-1)
    segment = (local[..., None] >= self.ends[trip]).sum(-1)
    start, direction, offset = self.segments[trip, segment].split((2, 2, 1), -1)
    xy = start + (local[..., None] - offset) * direction
    direction = torch.where(reverse[..., None], -direction, direction)
    # Park unused mocap bodies beyond the room, depth range and safety queries.
    # Resolve here so live physics, forecasts and lagged replay see the same scene.
    xy = xy.masked_fill((route == INACTIVE_ROUTE)[..., None], PARK_XY)
    return xy, torch.atan2(direction[..., 1], direction[..., 0])

  def observation(self, route, phase, root, velocity_xy):
    """Current [dx, dy, dvx, dvy] per ID in the robot's yaw frame, unclipped."""
    xy, yaw = self.pose(route, phase)
    velocity = self.speed * torch.stack((yaw.cos(), yaw.sin()), -1)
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
            z + CENTER_Z,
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
  def __init__(self, n, device, seed, *, count=None, speed=SPEED):
    self.mixed = count is None
    if self.mixed:
      count = len(HULLS)
    if not 1 <= count <= len(EDGE_ENDPOINTS):
      raise ValueError("Distinct patrol starts require one to four patrols")
    self.routes = Routes(device, speed=speed)
    # The low four route bits encode endpoint and network. Each side has
    # four candidates, including both networks at each endpoint index.
    codes = [[2 * i + net for i in pair for net in range(2)] for pair in EDGE_ENDPOINTS]
    self.spawn_codes = torch.tensor(codes, device=device)
    nodes = torch.tensor([network_nodes(*xy) for xy in NETWORKS], device=device)
    self.spawn_xy = nodes[self.spawn_codes % 2, self.spawn_codes // 2]
    self.stride = speed * DT
    self.generator = torch.Generator(device=device).manual_seed(seed + 1001)
    self.route = torch.zeros(n, count, device=device, dtype=torch.long)
    self.origin = torch.zeros(n, count, device=device)
    self.age = torch.zeros(n, device=device, dtype=torch.long)

  @property
  def phase(self):
    return self.origin + self.age[:, None] * self.stride

  def reset(self, ids, robot):
    device = ids.device
    count = self.route.shape[1]
    sides = torch.rand(
      len(ids), len(EDGE_ENDPOINTS), device=device, generator=self.generator
    ).argsort(dim=1)[:, :count]
    # Each side has safe alternatives even if the main robot is at an endpoint.
    distance = (self.spawn_xy[sides] - robot[:, None, None, :]).norm(dim=-1)
    scores = torch.rand(distance.shape, device=device, generator=self.generator)
    choice = scores.masked_fill(distance < 1.2, -1).argmax(dim=-1)
    start = self.spawn_codes[sides, choice]
    # Only the spawn is coordinated. Each destination is uniform among the other seven.
    itinerary = torch.randint(
      ROUTE_COUNT // 16, start.shape, device=device, generator=self.generator
    )
    route = 16 * itinerary + start
    if self.mixed:
      # Slots 1, 4 and 8 give round-half-up(0.30 * n) two-patrol worlds
      # for any prefix of n environments, independent of reset order.
      slot = ids % 10
      two = (slot == 1) | (slot == 4) | (slot == 8)
      route[:, 2:].masked_fill_(two[:, None], INACTIVE_ROUTE)
    self.route[ids] = route
    self.origin[ids] = 0
    self.age[ids] = 0

  def boxes(self, offset=0.0):
    return self.routes.boxes(self.route, self.phase + self.stride * offset)
