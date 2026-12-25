"""Download selected public episodes and surfaces, verifying official file hashes."""

import concurrent.futures
import hashlib
import re
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BASE = "https://huggingface.co/datasets/SII-ESILab/RAC-NavBench/resolve/main/"
UE = "https://www.modelscope.cn/datasets/UnrealZoo/UnrealZoo-UE5/resolve/master/UnrealZoo_UE5_7_v3.1.1/UnrealZoo_UE5_7_Linux_v3.1.1.zip"


def valid(p, digest):
  if not p.is_file():
    return False
  with p.open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest() == digest


def ranges(url, tmp, total):
  # Append only contiguous, validated byte ranges. Interrupted downloads resume.
  unit = 4 * 1024**2 if total > 10**9 else 1024**2

  def part(start):
    end = min(start + unit, total) - 1
    piece = tmp.with_suffix(".piece" + str(start))
    header = piece.with_suffix(".header" + str(start))
    ready = piece.with_suffix(".ready" + str(start))
    if ready.exists() and ready.stat().st_size == end - start + 1:
      return ready
    for attempt in range(6):
      result = subprocess.run(
        [
          "curl",
          "-fsSL",
          "--max-time",
          "240",
          "-r",
          f"{start}-{end}",
          "-D",
          str(header),
          "-o",
          str(piece),
          url,
        ]
      )
      if (
        result.returncode == 0
        and piece.stat().st_size == end - start + 1
        and re.search(
          f"content-range: bytes {start}-{end}/{total}",
          header.read_text(errors="replace"),
          re.I,
        )
      ):
        header.unlink()
        return piece.replace(ready)
      time.sleep(2**attempt)
    raise RuntimeError(f"bad range {start} for {url}")

  # Keep a bounded rolling window so a slow range doesn't idle other connections.
  workers = 8 if total > 10**9 else 6
  with tmp.open("ab") as stream, concurrent.futures.ThreadPoolExecutor(workers) as pool:
    initial = stream.tell()
    started = time.monotonic()
    pending = deque()
    starts = iter(range(initial, total, unit))
    for _ in range(3 * workers):
      offset = next(starts, None)
      if offset is None:
        break
      pending.append(pool.submit(part, offset))
    while pending:
      piece = pending.popleft().result()
      stream.write(piece.read_bytes())
      stream.flush()
      piece.unlink()
      offset = next(starts, None)
      if offset is not None:
        pending.append(pool.submit(part, offset))
      speed = (stream.tell() - initial) / (time.monotonic() - started)
      print(
        time.strftime("%F %T"),
        tmp.name,
        stream.tell(),
        total,
        f"{speed / 1e6:.3f} MB/s",
        flush=True,
      )


def download(url, p, digest):
  if valid(p, digest):
    return
  p.parent.mkdir(parents=True, exist_ok=True)
  tmp = p.with_suffix(p.suffix + ".part")
  sizes = {
    "Storagehouse_dynamic_high.jsonl": 17290751,
    "Storagehouse_dynamic_moderate.jsonl": 10514989,
    "UnrealZoo_UE5_7_Linux_v3.1.1.zip": 71998086438,
  }
  if "ModularVictorianCity" in str(p):
    sizes["surface.npz"] = 57383624
  total = sizes.get(p.name)
  if total:
    ranges(url, tmp, total)
  else:
    subprocess.run(
      ["curl", "-fsSL", "--retry", "4", "--retry-all-errors", "-o", str(tmp), url],
      check=True,
    )
  if not valid(tmp, digest):
    raise ValueError(f"checksum mismatch {tmp}")
  tmp.replace(p)
  print(p, flush=True)


if __name__ == "__main__":
  if "--ue" in sys.argv:
    download(
      UE,
      ROOT / "runtime" / UE.split("/")[-1],
      "616ab4b6a967a9cdee0d1c3e44dcc5a54d8b93433ff292d446a001d704c7ee2a",
    )
  else:
    DATA.mkdir(exist_ok=True)
    sums = subprocess.check_output(
      ["curl", "-fsSL", "--retry", "3", BASE + "SHA256SUMS.txt"]
    ).decode()
    (DATA / "checksums").write_text(sums)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
      jobs = []
      for line in sums.splitlines():
        digest, name = line.split(maxsplit=1)
        if name.startswith(
          (
            "manifest.json",
            "configs/scene_",
            "dev_city/manifest.json",
            "episodes/Storagehouse_",
            "navmesh/Storagehouse/",
            "dev_city/episodes/",
            "dev_city/navmesh/",
          )
        ) and (DATA / name).resolve().is_relative_to(DATA):
          jobs.append(pool.submit(download, BASE + name, DATA / name, digest))
      for j in jobs:
        j.result()
