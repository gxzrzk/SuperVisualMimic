"""World sphere sweeps along G1 capsule axes and exact capsule pair distances."""

import numpy as np
from rac_harness.robot_visuals import vector
from rac_harness.scene_doors import _batch, _call


def gaps(caps, center, radius, half):
  """Distance from arbitrary segments to a vertical cylinder spine with round ends."""
  a, b = caps[:, :3] - center, caps[:, 3:6] - center
  d = b - a
  h = half - radius

  def projection(u, v):
    return np.clip(-(u * v).sum(1) / np.maximum((v * v).sum(1), 1e-18), 0, 1)

  candidates = [projection(a[:, :2], d[:, :2])]
  for z in [-h, h]:
    candidates.append(projection(a - [0, 0, z], d))
  p = a[:, None] + d[:, None] * np.stack(candidates, axis=1)[..., None]
  p[:, :, 2] -= p[:, :, 2].clip(-h, h)
  return np.linalg.norm(p, axis=2).min(1) - caps[:, 6] - radius


def human_hit(samples, before, after):
  for name, (location, radius, half) in after.items():
    old = before.get(name, (location,))[0]
    for caps, t in zip(samples, np.linspace(0, 1, len(samples)), strict=True):
      gap = gaps(caps, old + t * (location - old), radius, half)
      if gap.min() <= 0:
        return name, int(gap.argmin())
  return None


def static_hit(client, actor, nav, samples, names, ignore):
  """Trace a sphere from cap to cap. Only exempt the sole's floor patch."""
  cmds = []
  labels = []
  # Sample substeps adaptively, bounding displacement by half a capsule radius.
  previous = None
  for j, caps in enumerate(samples):
    for i, (cap, name) in enumerate(zip(caps, names, strict=True)):
      if (
        previous is not None
        and j < len(samples) - 1
        and np.linalg.norm((cap - previous[i])[:6]) < cap[6] * 0.5
      ):
        continue
      if previous is not None:
        previous[i] = cap
      a, b, r = nav.ue(cap[:3]), nav.ue(cap[3:6]), float(cap[6] * 100)
      if "ankle" in name or "foot" in name:
        floor = nav.origin[2] + r + 0.1
        a[2], b[2] = max(a[2], floor), max(b[2], floor)
      args = dict(
        WorldContextObject=actor,
        Start=vector(a),
        End=vector(b),
        Radius=r,
        ProfileName="Pawn",
        bTraceComplex=False,
        ActorsToIgnore=[actor, *ignore],
        bIgnoreSelf=True,
        DrawDebugType="None",
        DrawTime=0,
        TraceColor=dict(R=0, G=0, B=0, A=0),
        TraceHitColor=dict(R=0, G=0, B=0, A=0),
      )
      cmds.append(
        _call("class:KismetSystemLibrary", "SphereTraceSingleByProfile", args)
      )
      labels.append(name)
    if previous is None:
      previous = caps.copy()
  for name, hit in zip(labels, _batch(client, cmds), strict=True):
    if type(hit.get("ReturnValue")) is not bool:
      raise RuntimeError("invalid UE collision response")
    if hit["ReturnValue"]:
      return name
  return None
