"""Stream dashboard JPEGs into a 50 Hz replay, including legacy frame exports."""

import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg

from .navigation import ROOT


def encoder(temp):
  cmd = [
    imageio_ffmpeg.get_ffmpeg_exe(),
    "-nostdin",
    "-v",
    "error",
    "-y",
    "-f",
    "image2pipe",
    "-framerate",
    "50",
    "-c:v",
    "mjpeg",
    "-i",
    "pipe:0",
    "-c:v",
    "libx264",
    "-threads",
    "3",
    "-pix_fmt",
    "yuv420p",
    "-crf",
    "17",
    "-movflags",
    "+faststart",
    str(temp),
  ]
  # Let the parent flush the final frame on Ctrl+C.
  return subprocess.Popen(cmd, stdin=subprocess.PIPE, start_new_session=True)


class Replay:
  """Hold one pending frame so a stop can relabel the last step without adding time."""

  def __init__(self, folder):
    self.out = folder / "replay.mp4"
    self.temp = folder / "replay.partial.mp4"
    self.process = None
    self.step = 0
    self.pending = None

  def __enter__(self):
    return self

  def append(self, step, jpeg):
    if step < max(1, self.step):
      raise ValueError("invalid replay step")
    if self.process is None:
      if step != 1:
        raise ValueError("missing first frame")
      self.process = encoder(self.temp)
    else:
      for _ in range(step - self.step):
        self.process.stdin.write(self.pending)
    self.step, self.pending = step, jpeg

  def __exit__(self, exc_type, exc, traceback):
    if self.process is None:
      return
    try:
      with self.process as proc:
        with proc.stdin as stream:
          stream.write(self.pending)
      if proc.returncode:
        raise RuntimeError(f"ffmpeg exited with {proc.returncode}")
      self.temp.replace(self.out)
    except Exception as error:
      if exc is None:
        raise
      exc.add_note(f"Video finalization failed: {error}")


def encode(folder):
  folder = folder.resolve()
  if not folder.is_relative_to(ROOT / "outputs"):
    raise ValueError("Select a run inside vision_eval/outputs")
  frames = sorted(folder.glob("[0-9][0-9][0-9][0-9][0-9][0-9].jpg"))
  if (folder / "replay.mp4").is_file():
    return folder / "replay.mp4"
  if not frames:
    raise ValueError("No recorded JPEG frames")
  result = json.loads((folder / "result.json").read_text())
  if result.get("steps") != int(frames[-1].stem) + 1:
    raise ValueError("Missing final frame")
  with Replay(folder) as replay:
    for frame in frames:
      replay.append(int(frame.stem) + 1, frame.read_bytes())
  return replay.out


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run", type=Path)
  print(encode(parser.parse_args().run))
