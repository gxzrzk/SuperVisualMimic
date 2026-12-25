"""Loopback-only controls. Only the simulation thread can touch UE or MuJoCo."""

import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Condition, Thread


class Controls:
  def __init__(self, out, scene):
    self.out = out
    self.cv = Condition()
    self.state = dict(scene=scene, run=out.name, step=0, frame=0, phase="loading")

  def snapshot(self):
    with self.cv:
      return self.state.copy()

  def command(self, action):
    with self.cv:
      phase = self.state["phase"]
      if phase in ("finished", "stopping"):
        return False
      if action == "stop":
        self.state["phase"] = "stopping"
      elif action == "pause" and phase in ("running", "loading"):
        self.state["phase"] = "pausing"
      elif action == "resume" and phase in ("pausing", "paused"):
        self.state["phase"] = "running" if self.state["step"] else "loading"
      else:
        return False
      self.cv.notify_all()
      return True

  def boundary(self):
    with self.cv:
      if self.state["phase"] == "pausing":
        self.state["phase"] = "paused"
        self.cv.notify_all()
      self.cv.wait_for(lambda: self.state["phase"] != "paused")
      if self.state["phase"] == "stopping":
        return False
      self.state["phase"] = "running"
      return True

  def update(self, **values):
    with self.cv:
      self.state.update(values)


class Handler(BaseHTTPRequestHandler):
  def log_message(self, *args):
    pass

  def reply(self, data, mime="application/json"):
    self.send_response(200)
    self.send_header("Content-Type", mime)
    self.send_header("Cache-Control", "no-store")
    self.send_header("Content-Length", str(len(data)))
    self.send_header("X-Frame-Options", "DENY")
    self.end_headers()
    try:
      self.wfile.write(data)
    except ConnectionError:
      pass

  def do_GET(self):
    ui = self.server.ui
    path = self.path.split("?")[0]
    if path == "/":
      self.reply(
        Path(__file__).with_name("monitor.html").read_bytes(),
        "text/html; charset=utf-8",
      )
    elif path == "/state":
      self.reply(json.dumps(ui.snapshot()).encode())
    elif path == "/latest.jpg" and (ui.out / "latest.jpg").is_file():
      self.reply((ui.out / "latest.jpg").read_bytes(), "image/jpeg")
    else:
      self.send_error(404)

  def do_POST(self):
    ui = self.server.ui
    # Require a run-specific custom header. No cross-origin preflight is allowed.
    if self.headers.get("X-Vision-Run") != ui.out.name or self.headers.get(
      "Host", ""
    ).split(":")[0] not in ("127.0.0.1", "localhost"):
      self.send_error(403)
    elif self.path not in ("/pause", "/resume", "/stop"):
      self.send_error(404)
    elif not ui.command(self.path[1:]):
      self.send_error(409)
    else:
      self.reply(b"{}")


@contextmanager
def monitor(out, scene, port):
  ui = Controls(out, scene)
  if port is None:
    yield ui
    return
  with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
    server.ui = ui
    ui.port = server.server_port
    thread = Thread(target=server.serve_forever, args=(0.1,), daemon=True)
    thread.start()
    print(f"Monitor http://127.0.0.1:{server.server_port}/", flush=True)
    try:
      yield ui
    finally:
      server.shutdown()
      thread.join()
