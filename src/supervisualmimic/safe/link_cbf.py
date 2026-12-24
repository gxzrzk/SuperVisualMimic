"""Link violation cost adapted from ultimate/LP-NavOA-code wall_cbf.py."""

import torch

from supervisualmimic.terrain.boxes import box_signed_distance

from . import config


def _violation(distance, radius, normal, relative_velocity):
  h = distance - radius - config.vision_cbf_margin
  vn = (normal * relative_velocity).sum(-1)
  violation = (-(vn + config.vision_cbf_alpha * h)).clamp(
    0, config.vision_cbf_violation_clip
  )
  return torch.where(distance < config.vision_cbf_query_range, violation.square(), 0.0)


def _top_pairs(scores, k):
  """Each link can contribute at most once within this obstacle class."""
  peak, obstacle = scores.max(dim=-1)
  body = peak.topk(min(k, peak.shape[1]), dim=1, sorted=False).indices
  return body, obstacle.gather(1, body)


def link_cbf_cost(
  points,
  velocity,
  radii,
  boxes,
  distance,
  static_count,
  patrol_velocity,
  *,
  normals=None,
  return_patrol=False,
):
  """Sum the strongest per-link violations separately for furniture and patrols.

  Rank without autograd using the collision pass. Recompute geometry only for
  the chosen pairs so gradients include changes in the contact normal.
  """
  with torch.no_grad():
    if normals is None:
      _, normals = box_signed_distance(points[:, :, None], boxes[:, None])
    static = _violation(
      distance[:, :, :static_count],
      radii[:, None],
      normals[:, :, :static_count],
      velocity[:, :, None],
    )
    patrol = _violation(
      distance[:, :, static_count:],
      radii[:, None],
      normals[:, :, static_count:],
      velocity[:, :, None] - patrol_velocity[:, None],
    )
    sb, so = _top_pairs(static, config.vision_cbf_static_topk)
    pb, po = _top_pairs(patrol, config.vision_cbf_patrol_topk)
    body = torch.cat((sb, pb), dim=1)
    obstacle = torch.cat((so, po + static_count), dim=1)
    rows = torch.arange(len(points), device=points.device)[:, None]
    selected = boxes[rows, obstacle]
    moving = patrol_velocity[rows, po]
    obstacle_velocity = torch.cat(
      (torch.zeros_like(selected[:, : sb.shape[1], :3]), moving), dim=1
    )

  d, normal = box_signed_distance(points[rows, body], selected)
  cost = _violation(d, radii[body], normal, velocity[rows, body] - obstacle_velocity)
  static_cost, patrol_cost = cost.split((sb.shape[1], pb.shape[1]), dim=1)
  patrol_cost = config.vision_cbf_patrol_weight * patrol_cost.sum(1)
  total = config.vision_cbf_static_weight * static_cost.sum(1) + patrol_cost
  return (total, patrol_cost) if return_patrol else total
