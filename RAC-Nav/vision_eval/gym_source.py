"""Install only the pinned simulator Python source, skipping demos and media."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent
GYM = ROOT / "runtime/unrealzoo-gym"
PIN = "47338582754b51b605cd2aa1cd5171d2316b5d2c"


def get(url):
  return subprocess.check_output(
    ["curl", "-fsSL", "--retry", "3", "--max-time", "60", url]
  )


def fetch(entry):
  name = entry["path"]
  target = GYM / name
  if not target.resolve().is_relative_to(GYM):
    raise ValueError(name)
  target.parent.mkdir(parents=True, exist_ok=True)
  payload = get(
    "https://raw.githubusercontent.com/UnrealZoo/unrealzoo-gym/"
    + PIN
    + "/"
    + quote(name)
  )
  if (
    hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
    != entry["sha"]
  ):
    raise ValueError(name)
  target.write_bytes(payload)


if __name__ == "__main__":
  tree = json.loads(
    get(
      "https://api.github.com/repos/UnrealZoo/unrealzoo-gym/git/trees/"
      + PIN
      + "?recursive=1"
    )
  )
  entries = [
    e
    for e in tree["tree"]
    if e["type"] == "blob"
    and (e["path"].startswith("gym_unrealcv/") or e["path"] == "LICENSE")
  ]
  with ThreadPoolExecutor(8) as pool:
    list(pool.map(fetch, entries))
  subprocess.run(
    [
      "patch",
      "--batch",
      "-p1",
      "-i",
      str(ROOT.parent / "third_party/unrealzoo-runtime.patch"),
    ],
    check=True,
    cwd=GYM,
  )
  # NumPy 2.4 rejects converting a one-element vector with float().
  track = GYM / "gym_unrealcv/envs/track.py"
  track.write_text(
    track.read_text().replace("np.random.sample(1)\n", "np.random.sample()\n")
  )
