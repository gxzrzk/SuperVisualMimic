"""Raw depth rings for Stage 2 simulator collection and policy imagination."""

import torch


class _DepthRing:
  def __init__(self, spec, size, device, low):
    self.camera = camera = spec.camera
    self.fk = camera._body_poses
    self.frames = len(spec.sense_offsets)
    self.views = len(camera.cfg.views)
    self.capacity = spec.sense_lag[1] + spec.sense_offsets[-1] - low + 1
    self.rows = torch.arange(size, device=device)
    self.ring = camera.table.new_empty(
      self.capacity, size, camera.num_pixels // self.frames
    )

  def _mount_noise(self, noise):
    # Only the first half of the Vision rows use camera perturbations.
    n = len(self.rows)
    offsets = noise[n:].clone()
    offsets[n // 2 :] = 0
    return offsets

  def _render(
    self, feed, terrain_ids, boxes, mount_noise, first_lag, write_slot, slots
  ):
    n = len(self.rows)
    images = []
    # Match the uncached camera's chunk order so noise draws stay aligned.
    for start in range(0, n, 512):
      end = min(n, start + 512)
      rows = slice(n + start, n + end)
      noisy = max(0, min(end, n // 2) - start)
      offsets = mount_noise[start:end]
      for j in range(boxes.shape[1]):
        lag = first_lag + j
        aux, joints = feed.state_at_lag(lag)
        raw = self.camera.raw_depth(
          aux[rows],
          joints[rows],
          terrain_ids[rows],
          offsets,
          boxes[rows, j],
          noisy_rows=noisy,
          body_poses=self.fk,
        )
        self.ring[(write_slot - j) % self.capacity, start:end].copy_(raw)
      frames = []
      for j in range(self.frames):
        depth = self.ring[slots[start:end, j], self.rows[start:end]]
        image = self.camera.process_depth(depth, offsets, noisy)
        frames.append(image.view(end - start, self.views, -1))
      images.append(torch.stack(frames, dim=2).flatten(1))
    return torch.cat(images)


class CollectionDepthHistory(_DepthRing):
  """Render the current scene once and pad each reset row with its first frame."""

  def __init__(self, spec, size, device):
    super().__init__(spec, size, device, low=0)
    self.age = torch.zeros_like(self.rows)
    self.clear()

  def clear(self):
    self.age.zero_()
    self.cursor = 0

  @torch.no_grad()
  def read(self, feed, terrain_ids, boxes, restarted):
    sampled, noise = feed.sample_lags()
    n = len(self.rows)
    if restarted is not None:
      self.age.masked_fill_(restarted[n:], 0)
    # Never index a slot from the preceding episode, even when lag changes.
    lag = sampled[n:].reshape(n, self.frames).minimum(self.age[:, None])
    slots = (self.cursor - lag) % self.capacity
    pixels = self._render(
      feed, terrain_ids, boxes[:, None], self._mount_noise(noise), 0, self.cursor, slots
    )
    self.age.add_(1).clamp_max_(self.capacity - 1)
    self.cursor = (self.cursor + 1) % self.capacity
    return pixels


class DepthHistory(_DepthRing):
  """Delayed frames local to a single imagination rollout."""

  def __init__(self, spec, size, device):
    self.low = spec.sense_lag[0]
    super().__init__(spec, size, device, self.low)
    self.fk = torch.compile(self.fk, fullgraph=True, dynamic=False)
    self.lags = torch.arange(self.low, self.low + self.capacity, device=device)

  @torch.no_grad()
  def read(self, step, feed, terrain_ids, scene_at_lags):
    # At reset fill every timestamp a delayed read might select. Thereafter
    # only the newest possible timestamp is missing, even when the lag changes.
    sampled, noise = feed.sample_lags()
    n = len(self.rows)
    lags = self.lags if step == 0 else self.lags[:1]
    boxes = scene_at_lags(lags.expand(2 * n, -1))
    if step == 0:
      self.mount_noise = self._mount_noise(noise)
    slots = (step + feed.max_lag - sampled[n:].reshape(n, self.frames)) % self.capacity
    return self._render(
      feed,
      terrain_ids,
      boxes,
      self.mount_noise,
      self.low,
      step + feed.max_lag - self.low,
      slots,
    )
