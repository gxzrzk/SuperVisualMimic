"""Check cached timestamps, camera noise, chunk boundaries and rollout resets."""

from types import SimpleNamespace

import pytest
import torch

from supervisualmimic.stage2.depth_history import CollectionDepthHistory, DepthHistory
from supervisualmimic.tasks.sensing import SensorFeed


@pytest.fixture
def camera():
  class Camera:
    table = torch.empty(0)
    cfg = SimpleNamespace(views=(0, 1))
    num_pixels = 6
    rendered = 0

    def _body_poses(self, aux, joints):
      return aux + joints

    def raw_depth(self, aux, joints, ids, noise, boxes, *, noisy_rows, body_poses):
      self.rendered += len(aux)
      assert not noise[noisy_rows:].any()
      return torch.cat((body_poses(aux, joints) + noise, boxes), 1)

    def process_depth(self, image, noise, noisy_rows):
      image[:noisy_rows, 0] += torch.rand(noisy_rows)
      return image

  return Camera()


@pytest.mark.parametrize("size", [8, 520])
def test_depth_history_matches_direct_reads(size, monkeypatch, camera):
  spec = SimpleNamespace(camera=camera, sense_lag=(3, 4), sense_offsets=(0, 5, 10))
  monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
  history = DepthHistory(spec, size, "cpu")
  feed = SensorFeed(spec.sense_lag, 1, spec.sense_offsets)
  terrain = torch.zeros(2 * size, dtype=torch.long)
  for base in [0, 200]:
    times = torch.arange(-14, 1).float()[None, :, None].expand(2 * size, -1, -1) + base
    feed.begin(times, 2 * times)
    for step in range(49):
      now = base + step
      if step:
        current = torch.full((2 * size, 1), float(now))
        feed.advance(current, 2 * current)
      rng = torch.get_rng_state()

      def boxes(lags, now=now):
        return (now - lags).float().unsqueeze(-1)

      actual = history.read(step, feed, terrain, boxes)
      torch.set_rng_state(rng)
      aux, joints, noise = feed.read()
      expected = (aux + joints)[size:, :, 0]
      expected[: size // 2] += noise[size : size + size // 2]
      for frame in range(3):
        expected[: size // 2, frame] += torch.rand(size // 2)
      expected = torch.cat([expected, boxes(feed.last_lags)[size:, :, 0]], 1)
      torch.testing.assert_close(actual, expected, rtol=0, atol=0)
  assert camera.rendered == 2 * size * (12 + 48)


@pytest.mark.parametrize("size", [8, 520])
def test_collection_history_handles_partial_resets_and_wrap(size, camera):
  spec = SimpleNamespace(camera=camera, sense_lag=(3, 4), sense_offsets=(0, 5, 10))
  history = CollectionDepthHistory(spec, size, "cpu")
  feed = SensorFeed(spec.sense_lag, 1, spec.sense_offsets)
  terrain = torch.zeros(2 * size, dtype=torch.long)
  rows = torch.arange(2 * size)
  for base in (0, 1000):
    history.clear()
    feed.clear()
    for step in range(37):
      restarted = None if not step else (rows + step) % 23 == 0
      current = torch.full((2 * size, 1), float(base + step))
      feed.advance(current, 2 * current, restarted)
      rng = torch.get_rng_state()
      actual = history.read(feed, terrain, current + 10, restarted)
      torch.set_rng_state(rng)
      aux, joints, noise = feed.read()
      expected = (aux + joints)[size:, :, 0]
      expected[: size // 2] += noise[size : size + size // 2]
      for frame in range(3):
        expected[: size // 2, frame] += torch.rand(size // 2)
      expected = torch.cat([expected, aux[size:, :, 0] + 10], 1)
      torch.testing.assert_close(actual, expected, rtol=0, atol=0)
  assert camera.rendered == 2 * size * 37
