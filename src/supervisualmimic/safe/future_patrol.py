"""Differentiable constant-velocity forecasts against scripted patrol routes."""

import torch

from . import config


def future_gaps(xy, velocity, boxes, times):
  """Smooth and exact planar circle/box gaps, shaped (batch, time, patrol)."""
  future = xy[:, None] + velocity[:, None] * times[:, None]
  dx, dy = (future[:, :, None] - boxes[..., :2]).unbind(-1)
  w, z = boxes[..., 3], boxes[..., 6]
  c, s = w.square() - z.square(), 2 * w * z
  local = torch.stack((c * dx + s * dy, c * dy - s * dx), -1)
  q = local.abs() - boxes[..., 7:9] * 0.5
  outside = q.clamp_min(0).norm(dim=-1) - config.vision_future_patrol_robot_radius
  exact = outside.detach() + q.detach().amax(-1).clamp_max(0)
  # Inside the rectangle, a hard nearest face can hide lateral gradients
  # between consecutive forecast samples. Blend both depths, continuously
  # matching the boundary and retaining the true gap for diagnostics.
  a, b = (-q).clamp_min(0).unbind(-1)
  smooth = outside - a * b / (a.square() + b.square() + 1e-12).sqrt()
  return smooth, exact


def future_patrol_cost(xy, velocity, boxes, active, times, weights):
  gap, exact = future_gaps(xy, velocity, boxes.detach(), times)
  depth = (
    config.vision_future_patrol_margin - gap
  ) / config.vision_future_patrol_distance_scale
  # Match x² and its derivative at 0.8, then approach 1 without a flat cap.
  tail = (depth - 0.8).clamp_min(0)
  risk = (
    torch.where(
      depth <= 0.8, depth.clamp_min(0).square(), 1 - 0.36 / (1 + (1.6 / 0.36) * tail)
    )
    * weights[:, None]
  )
  risk = risk.masked_fill(~active[:, None], 0)
  # Power mean is monotonic in every sample and exactly zero on safe paths.
  cost = risk.norm(p=6, dim=1).sum(-1) / times.numel() ** (1 / 6)
  return cost, exact, risk.detach()


class PatrolForecast:
  def __init__(self, horizon, dt, device):
    self.steps = torch.tensor(config.vision_future_patrol_steps, device=device)
    self.times = self.steps * dt
    self.weights = torch.tensor(config.vision_future_patrol_time_weights, device=device)
    self.ticks = torch.arange(
      horizon + max(config.vision_future_patrol_steps) + 1, device=device
    )

  @torch.no_grad()
  def reset(self, routes, route, origin, age, stride):
    self.active = route >= 0
    phase = origin[:, None] + stride * (age[:, None] + self.ticks)[..., None]
    self.boxes = routes.boxes(route[:, None], phase)

  def at(self, step):
    return self.boxes.index_select(1, self.steps + step)


class ForecastStats:
  """Survival-weighted Vision sums, kept on device across graph replays."""

  def __init__(self, device):
    self.totals = torch.zeros(9, device=device)

  @torch.no_grad()
  def add(
    self, alive, boxes, active, times, velocity, gap, risk, cost, patrol_cbf, tracking
  ):
    peak, index = risk.flatten(1).max(1)
    risky = alive * (peak > 0)
    j = index % boxes.shape[2]
    k = index // boxes.shape[2]
    box = boxes[torch.arange(len(j), device=j.device), k, j]
    w, z = box[:, 3], box[:, 6]
    lateral = (
      (w.square() - z.square()) * velocity[:, 1] - 2 * w * z * velocity[:, 0]
    ).abs()
    closest = gap.masked_fill(~active[:, None], torch.inf).amin((1, 2))
    closest = torch.where(active.any(1), closest, 0.0)
    self.totals.add_(
      torch.stack(
        [
          alive.sum(),
          risky.sum(),
          (alive * cost).sum(),
          (alive * closest).sum(),
          (risky * times[k]).sum(),
          (alive * patrol_cbf).sum(),
          (alive * tracking).sum(),
          (risky * (velocity.norm(dim=-1) < 0.15)).sum(),
          (risky * lateral).sum(),
        ]
      )
    )

  def pop(self):
    n, risk, cost, gap, peak, cbf, track, stop, lateral = self.totals.clone().unbind()
    self.totals.zero_()
    n = n.clamp_min(1)
    return {
      "Safety/future_patrol_cost": cost / n,
      "Safety/future_risk_rate": risk / n,
      "Safety/future_min_gap": gap / n,
      "Safety/future_peak_time": peak / risk.clamp_min(1e-6),
      "Safety/patrol_cbf_cost": cbf / n,
      "Safety/future_cost_ratio": cost / track.abs().clamp_min(1e-6),
      "Vision/risky_stop_rate": stop / risk.clamp_min(1e-6),
      "Vision/risk_lateral_speed": lateral / risk.clamp_min(1e-6),
    }
