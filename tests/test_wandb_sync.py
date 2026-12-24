from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from supervisualmimic.stage1 import sync, train


@dataclass
class Config:
  wandb_project: str = "project"
  run_name: str = "run"


@pytest.mark.parametrize(
  "mode,available,live",
  [
    ("online", True, False),
    ("online", False, True),
    ("offline", False, False),
    ("disabled", False, False),
  ],
)
def test_live_sync_only_for_online_fallback(
  tmp_path, monkeypatch, mode, available, live
):
  args = SimpleNamespace(stage2=True, seed=1, num_envs=4, group="test", wandb=mode)
  api = Mock()
  api.return_value.viewer = available
  init = Mock(
    return_value=SimpleNamespace(
      id="test", dir=tmp_path / "files", offline=not available
    )
  )
  monkeypatch.setattr(train, "wandb", SimpleNamespace(Api=api, init=init))
  popen = Mock()
  monkeypatch.setattr(sync.subprocess, "Popen", popen)
  uploader = train.start_logging(tmp_path, Config(), args)
  assert api.called == (mode == "online")
  assert init.call_args.kwargs["mode"] == ("offline" if live else mode)
  assert (uploader is not None) == live
  assert popen.called == live


def test_one_live_uploader_retry_and_finish(tmp_path, monkeypatch):
  popen = Mock()
  popen.return_value.poll.return_value = None
  popen.return_value.wait.return_value = 0
  monkeypatch.setattr(sync.subprocess, "Popen", popen)
  clock = Mock(return_value=0)
  monkeypatch.setattr(sync, "time", SimpleNamespace(monotonic=clock))
  uploader = sync.LiveSync(tmp_path, tmp_path / "offline")
  uploader.poll()
  assert popen.call_args.args[0][1:] == [
    "beta",
    "sync",
    "--live",
    str(tmp_path / "offline"),
  ]
  popen.return_value.poll.return_value = 1
  uploader.poll()
  assert popen.call_count == 1
  clock.return_value = 61
  uploader.poll()
  popen.return_value.poll.return_value = None
  clock.return_value = 130
  uploader.poll()
  assert popen.call_count == 2
  uploader.finish()
  popen.return_value.wait.assert_called_once()


def test_final_fallback(tmp_path, monkeypatch):
  final = Mock()
  monkeypatch.setattr(sync, "sync", final)
  uploader = sync.LiveSync(tmp_path, tmp_path / "offline")
  uploader.process = Mock()
  uploader.process.wait.return_value = 1
  uploader.finish()
  final.assert_called_once_with(tmp_path)
