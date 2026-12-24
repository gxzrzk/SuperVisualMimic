"""Build an independent Stage 2 library from training splits only."""

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from supervisualmimic.teacher.database import DT, HORIZON, _load
from supervisualmimic.terrain.obstacles import parkour_g1_robot_cfg

FIELDS = (
  "root_pos_w",
  "root_quat_w",
  "root_lin_vel_w",
  "root_ang_vel_w",
  "joint_pos",
  "joint_vel",
)


def candidates(pool, path, x):
  """Rank contiguous windows in the initial pelvis frame, without retiming."""
  w, i, j, k = x["root_quat_w"].T
  yaw = np.unwrap(np.arctan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k)))
  pos = x["root_pos_w"]
  xy = pos[:, 0] + 1j * pos[:, 1]
  n = len(pos)

  def add(label, start, end, score):
    pool[label].append((float(score), path, int(start), int(end)))

  if np.ptp(pos[:90], axis=0).max() < 0.001 and abs(x["joint_vel"][:90]).max() < 0.05:
    add("idle", 0, 90, 0)
  # Find actual transitions rather than assuming nominal stand durations.
  moving = np.flatnonzero(abs(xy[10:] - xy[:-10]) > 0.05)
  if not len(moving):
    return
  start = int(moving[0]) - 18
  if start >= 0 and start + 110 <= n:
    d = (xy[start + 109] - xy[start]) * np.exp(-1j * yaw[start])
    if (
      d.real > 0.55 and abs(d.imag) < 0.14 and abs(yaw[start + 109] - yaw[start]) < 0.25
    ):
      add("start", start, start + 110, abs(d.imag) + abs(d.real - 1.1))
  end = int(moving[-1]) + 11
  if end >= 75 and end + 35 <= n and abs(xy[end:] - xy[end]).max() < 0.035:
    d = (xy[end] - xy[end - 75]) * np.exp(-1j * yaw[end - 75])
    if d.real > 0.45 and abs(d.imag) < 0.2 and abs(yaw[end] - yaw[end - 75]) < 0.32:
      add("stop", end - 75, n, abs(d.imag) + abs(d.real - 0.85))

  for length in (76, 100):
    a = np.arange(0, n - length + 1, 4)
    b = a + length - 1
    d = (xy[b] - xy[a]) * np.exp(-1j * yaw[a])
    t = np.rad2deg(yaw[b] - yaw[a])

    def best(label, mask, cost, a=a, b=b):
      if mask.any():
        idx = np.argmin(np.where(mask, cost, np.inf))
        add(label, a[idx], b[idx] + 1, cost[idx])

    if length == 76:
      best(
        "backward", (d.real < -0.2) & (abs(d.imag) < 0.13) & (abs(t) < 20), abs(d + 0.4)
      )
    for sign, side in ((1, "left"), (-1, "right")):
      lateral = d.imag * sign
      if length == 76:
        best(
          "pivot_" + side,
          (t * sign > 25) & (t * sign < 53) & (abs(d) < 0.18),
          abs(d) + abs(t * sign - 37) / 100,
        )
        best(
          "side_" + side,
          (lateral > 0.14) & (lateral < 0.45) & (abs(d.real) < 0.1) & (abs(t) < 15),
          abs(d.real) + abs(lateral - 0.25),
        )
      else:
        best(
          "diagonal_" + side,
          (lateral > 0.35) & (d.real > 0.5) & (d.real < 1.65) & (abs(t) < 25),
          abs(d.real - 1.1) + abs(lateral - 0.55) + abs(t) / 80,
        )
        best(
          "arc_" + side,
          (t * sign > 40)
          & (t * sign < 90)
          & (d.real > 0.5)
          & (lateral > 0.25)
          & (abs(d) < 1.9),
          abs(abs(d) - 1.35) + abs(t * sign - 55) / 90,
        )


def build(data, output):
  base = data / "dodge_new"
  pool = defaultdict(list)
  seen = set()
  scanned = 0
  for dataset in ("parkour16", "php5"):
    files = sorted((data / dataset / "train").glob("locomotion__*.npz"))
    if not files:
      raise FileNotFoundError(dataset)
    for path in files:
      scanned += 1
      with np.load(path) as src:
        x = {key: src[key] for key in FIELDS}
        if src["fps"].item() != 50 or not all(np.isfinite(v).all() for v in x.values()):
          raise ValueError(f"Invalid motion in {path}")
      key = hashlib.sha256(b"".join(x[f].tobytes() for f in FIELDS)).digest()
      if key in seen:
        continue
      seen.add(key)
      candidates(pool, path, x)

  model = parkour_g1_robot_cfg().spec_fn().compile()
  joints = [model.joint(i).name for i in range(1, model.njnt)]
  ankles = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
  shutil.copytree(base / "train", output / "train")
  clips = json.loads((base / "manifest.json").read_text())["clips"]
  with np.load(base / clips[0]["file"]) as template:
    terrain = template["terrain_boxes"]
  counts = Counter()
  selected = []
  cache = {}
  prefixes = {"pivot": "turn__idle", "arc": "turn__arc", "side": "sidestep__small"}
  for label, options in sorted(pool.items()):
    kind = label.split("_")[0]
    for _, path, a, b in sorted(options):
      if path not in cache:
        cache[path] = _load(path, joints, model, ankles, smooth_legs=True)
      # A pivot out of stand can begin near the end of the selected window.
      # Preserve real follow-through so the turn can be played, not just previewed.
      core_end = b
      if kind == "pivot" and cache[path][3][a : a + 25].all():
        b = min(b + HORIZON, len(cache[path][0]))
      pose, dq, feet, support = (v[a:b] for v in cache[path])
      if (
        kind == "pivot"
        and np.linalg.norm(pose[:, :2] - pose[0, :2], axis=1).max() > 0.35
      ):
        continue
      # Reject discontinuities, flight and excessive low-foot motion.
      speed = np.linalg.norm(np.gradient(feet, DT, axis=0), axis=-1)
      # The standing ankle is at 39 mm. Exclude toe-off from the slip proxy.
      grounded = feet[:, :, 2] < 0.046
      unsupported = ~support.any(1)
      if (
        len(pose) <= HORIZON
        or abs(dq).max() > 12
        or abs(np.diff(pose[:, 7:], axis=0)).max() > 0.25
        or np.convolve(unsupported.astype(int), np.ones(5), "valid").max() >= 5
        or not grounded.any()
        or np.quantile(speed[grounded], 0.9) > 0.39
      ):
        continue
      if kind == "idle" and not support.all():
        continue
      if kind == "start" and not support[:10].all():
        continue
      if kind == "stop" and not support[-25:].all():
        continue
      if kind in ("pivot", "side", "diagonal", "arc") and not (
        support[0].any() and support[-1].any()
      ):
        continue
      # Suppress near-identical subsequences even across different files.
      sample = pose[np.linspace(0, core_end - a - 1, 40, dtype=int), 7:]
      if any(np.mean((sample - other) ** 2) < 0.035**2 for other in selected):
        continue
      selected.append(sample)
      counts[label] += 1
      prefix = prefixes.get(kind, "walk__" + kind)
      name = prefix + label[len(kind) :] + f"_v2_{counts[label]:02d}.npz"
      dest = output / "train" / ("leap" if kind == "side" else "walk") / name
      with np.load(path) as src:
        np.savez_compressed(
          dest,
          fps=src["fps"],
          joint_names=src["joint_names"],
          terrain_boxes=terrain,
          **{f: src[f][a:b] for f in FIELDS},
        )
      clips.append(
        dict(
          file=str(dest.relative_to(output)),
          sources=[str(path)],
          frames=b - a,
          source_range=[a, b],
          core_frames=core_end - a,
          category=label,
          double_support_frames=int(support.all(1).sum()),
          low_ankle_speed_p90=float(np.quantile(speed[grounded], 0.9)),
        )
      )
      if counts[label] >= (1 if kind == "idle" else 3):
        break
  if not all(counts[k] for k in ("idle", "start", "stop")):
    raise ValueError(f"Missing essential transitions: {counts}")
  summary = dict(
    scanned=scanned,
    unique=len(seen),
    added=dict(counts),
    clips=len(clips),
    frames=sum(c["frames"] for c in clips),
  )
  manifest = dict(
    base=str(base),
    fps=50,
    summary=summary,
    source_range="zero-based, end exclusive",
    clips=clips,
  )
  (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
  print(summary)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--data", type=Path, default=Path("data"))
  parser.add_argument("--output", type=Path, default=Path("data/dodge_v2"))
  args = parser.parse_args()
  if args.output.exists():
    parser.error("Choose a new output directory")
  with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
    stage = Path(tmp) / "library"
    build(args.data, stage)
    stage.rename(args.output)
