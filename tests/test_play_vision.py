import numpy as np
import pytest
import torch

from supervisualmimic import paths
from supervisualmimic.stage1.play_vision import depth_strip
from supervisualmimic.stage1.playback import Playback, checkpoints, load_policy


def test_scan_only_completed_models(tmp_path):
  class MockPolicy(torch.nn.Module):
    def forward(self, goal, history):
      return goal[:, :29] + history[:, -1, :29]

  model = torch.jit.trace(MockPolicy(), (torch.zeros(1, 23042), torch.zeros(1, 10, 93)))
  for run, k in [
    ("a", "2000"),
    ("b", "9000"),
    ("b", "10000"),
    ("b", "11000"),
    ("b", "12000"),
  ]:
    d = tmp_path / run / "snapshots" / k
    d.mkdir(parents=True)
    if k != "11000":
      (d / "info.json").write_text("{}")
    if k == "12000":
      (d / "vision.pt").write_bytes(b"partial")
    else:
      model.save(str(d / "vision.pt"))
  runs = checkpoints(tmp_path)
  assert list(runs) == ["b", "a"]
  assert list(runs["b"]) == ["10000", "9000"]
  assert (
    load_policy(runs["b"]["10000"])(torch.ones(1, 23042), torch.zeros(1, 10, 93)).sum()
    == 29
  )


@pytest.mark.skipif(
  not list((paths.data_dir() / "dodge_new/train/walk").glob("*.npz")),
  reason="requires walk clips",
)
def test_pause_repeat_goal_and_unlimited_playback():
  p = Playback()
  initial = p.data.qpos.copy()
  goal = p.nav.state.final_goal.clone()
  calls = []

  def policy(obs, hist):
    calls.append(obs.clone())
    assert hist.shape == (1, 10, 93) and obs.shape == (1, 23042)
    torch.testing.assert_close(obs[:, -2:], p.nav.state.command)
    torch.testing.assert_close(obs[:, :-2], p.depth.reshape(1, -1))
    return torch.zeros(1, 29)

  p.paused = True
  p.step(policy)
  assert not calls and p.steps == 0
  p.paused = False
  p.step(policy)
  assert p.steps == 1 and p.data.time == pytest.approx(0.02)
  assert depth_strip(p.depth, 2).shape == (32, 240, 3)
  p.switch_goal()
  assert not torch.equal(p.nav.state.final_goal, goal)
  p.reset(repeat=True)
  np.testing.assert_array_equal(p.data.qpos, initial)
  assert p.depth is None and not p.images
  torch.testing.assert_close(p.nav.state.final_goal, goal)
  torch.testing.assert_close(p.history, p.proprio().repeat(1, 10, 1))
  p.step(policy)
  torch.testing.assert_close(calls[0], calls[1])
  p.nav.state.steps.fill_(749)
  p.step(policy)
  assert p.steps == 2 and p.nav.state.steps.item() == 750
  assert not p.nav.state.timed_out.item() and p.nav.state.command.any()
  assert not np.array_equal(p.data.qpos, initial)
  p.data.qpos[0] = 5.1
  p.step(policy)
  assert p.stats["越界"] == 1 and p.steps == 0
