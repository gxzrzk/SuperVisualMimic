"""Joint classroom actor and task-stratified policy replay."""

import torch

from supervisualmimic.replay_buffer import ReplayBuffer
from supervisualmimic.representations import NUM_GOAL_FRAMES

from .reference import FRAME_DIM, motion_goal


class VisionPolicy(torch.nn.Module):
  """Standalone deployment module sharing the current joint actor's weights."""

  def __init__(self, actor):
    super().__init__()
    self.obs_normalizer = actor.obs_normalizer
    self.encoder = actor.encoders["vision"]
    self.decoder = actor.decoder

  def forward(self, goal_vision, history):
    h = self.obs_normalizer(history)
    z = self.encoder(goal_vision, h).tanh()
    return self.decoder(torch.cat((z, h.flatten(1)), 1))


def goals(
  specs,
  feed,
  terrain_ids,
  commands,
  aux,
  window,
  scene_at_lags=None,
  *,
  split_noise=False,
  depth_history=None,
  step=0,
):
  # Motion targets on Vision rows are private labels for the BC anchor.
  # Only Vision rows need rendering. Bound temporary ray-intersection storage.
  n = len(aux) // 2
  if depth_history is not None:
    pixels = depth_history.read(step, feed, terrain_ids, scene_at_lags)
    vision = torch.cat((pixels, commands[n:]), -1)
  else:
    seen_aux, seen_joints, noise = feed.read()
    inputs = (commands, seen_aux, seen_joints, terrain_ids, noise)
    if scene_at_lags is not None:
      inputs += (scene_at_lags(feed.last_lags),)
    sense = specs[-1].sense_goal
    with torch.no_grad():
      boundary = n + n // 2 if split_noise else len(aux)
      images = []
      # Keep one ray cast per chunk even when it spans both noise groups.
      # Separate passes per noise group duplicated geometry nodes in the policy graph.
      for i in range(n, len(aux), 512):
        end = min(i + 512, len(aux))
        chunk = [x[i:end] for x in inputs]
        if end <= boundary:
          images.append(sense(*chunk))
        else:
          images.append(sense(*chunk, noisy_rows=max(0, boundary - i)))
      vision = torch.cat(images)
  return pack_goals(vision, window, aux)


def pack_goals(vision, window, aux):
  """Vision rows occupy the second half. Motion references supervise both halves."""
  return {
    "vision": torch.cat((torch.zeros_like(vision), vision)),
    "motion": motion_goal(window, aux),
  }


class JointReplay(ReplayBuffer):
  """Keep the teacher's blended targets for every robot."""

  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    self.windows = torch.empty(
      self.num_envs,
      self.buffer_size,
      NUM_GOAL_FRAMES + 1,
      FRAME_DIM,
      dtype=torch.float16,
      device=self.device,
    )

  def store_reference(self, window):
    self.windows[:, self._step].copy_(window)

  def _start_indices(self, groups, batch_size, horizon, motion_only):
    width = self.num_envs // groups
    rows = torch.randint(width, (groups, batch_size // groups), device=self.device)
    rows = (rows + torch.arange(groups, device=self.device)[:, None] * width).flatten()
    age = torch.randint(
      self.num_transitions - horizon, (batch_size,), device=self.device
    )
    return rows, age

  failures = None
  sequence_fields = ()

  def starts(
    self, history, batch_size, horizon, *, motion_only=False, split_noise=False
  ):
    # Dynamics can sample either task freely. Policy slots must preserve task order.
    groups = (1 if motion_only else 2) * (2 if split_noise else 1)
    if self.num_envs % groups or batch_size % groups or self.num_transitions <= horizon:
      raise ValueError("Need equal group sizes and horizon+1 recorded steps")
    rows, age = self._start_indices(groups, batch_size, horizon, motion_only)

    def gather(rows, age):
      return self._gather(history, batch_size, horizon, rows, age)

    if self.failures is not None:
      return self.failures.starts(rows, age, history, gather)
    return gather(rows, age)

  def _gather(self, history, batch_size, horizon, rows, age):
    past, pad = self.sample_causal(history, batch_size, env_idx=rows, current_age=age)
    batch = past[:, -1]
    batch["sensor_window"] = past["actor_obs"]
    batch["state_window"] = past["state"]
    batch["pad_mask"] = pad
    base = self._step if self.num_transitions == self.buffer_size else 0
    offsets = torch.arange(horizon + 1, device=self.device)
    slots = (age[:, None] + base + offsets) % self.buffer_size
    idx = (rows[:, None], slots)
    end = self._storage["terminated"][idx] | self._storage["truncated"][idx]
    # Never borrow the next episode's target even for a masked step.
    last = torch.where(end, offsets, horizon).amin(1)
    slots = slots.gather(1, offsets.minimum(last[:, None]))
    batch["reference"] = self.windows[rows[:, None], slots]
    batch["commands"] = self._storage["teacher_command"][rows[:, None], slots]
    for key in self.sequence_fields:
      if key in self._storage:
        batch[key] = self._storage[key][rows[:, None], slots]
    batch["last"] = last
    return batch
