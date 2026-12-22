"""Train Motion or both tracking branches on the moving classroom."""

import json
from pathlib import Path

import torch

from supervisualmimic.runners.runner import RUN_FILE
from supervisualmimic.stage1.joint import JointReplay
from supervisualmimic.stage1.runner import FieldSpec, JointWorld
from supervisualmimic.stage1.train import Trainer, main

from .environment import configure, noise_rows
from .patrol import STRIDE
from .teacher import State


def history_boxes(routes, route, origin, age, lags):
  # Each depth frame uses its own sensor timestamp and episode reset padding.
  return routes.boxes(
    route[:, None],
    origin[:, None] + STRIDE * (age[:, None] - lags).clamp_min(0)[..., None],
  )


class PatrolReplay(JointReplay):
  """Stratify only Vision policy starts, independently within each noise group."""

  def _start_indices(self, groups, batch_size, horizon, motion_only):
    rows, age = super()._start_indices(groups, batch_size, horizon, motion_only)
    if motion_only:
      return rows, age

    n = batch_size // groups
    width = self.num_envs // groups
    available = self.num_transitions - horizon
    base = self._step if self.num_transitions == self.buffer_size else 0
    slots = (base + torch.arange(available, device=self.device)) % self.buffer_size
    labels = self._storage["teacher_kind"][self.num_envs // 2 :, slots]
    labels = labels.reshape(groups // 2, width * available)

    # Split odd quotas across noise groups. Of the avoidance starts, 40% are
    # sidesteps and 60% jumps (rounded to the nearest sample).
    group = torch.arange(groups // 2, device=self.device)[:, None]
    avoid = (n + group) // 2
    side = (2 * avoid + 2) // 5
    pos = torch.arange(n, device=self.device)
    target = (pos < avoid).long() + (pos < avoid - side).long()

    # Sample with replacement by looking up random ranks in each class.
    # Keep the fallback on device even when a class is absent during warmup.
    kinds = torch.arange(3, device=self.device)[:, None]
    prefix = (labels[:, None] == kinds).cumsum(-1, dtype=torch.int32)
    counts = prefix[:, :, -1]
    fallback = torch.where(counts[:, 1:] > 0, kinds[1:, 0], 0).amax(1, keepdim=True)
    target = torch.where(counts.gather(1, target) > 0, target, fallback)
    ranks = (
      torch.rand_like(target, dtype=torch.float32) * counts.gather(1, target)
    ).int()
    indices = torch.searchsorted(
      prefix, ranks[:, None].expand(-1, 3, -1).contiguous(), right=True
    )
    selected = indices.gather(1, target[:, None]).squeeze(1)
    rows[batch_size // 2 :] = (
      (group + groups // 2) * width + selected // available
    ).flatten()
    age[batch_size // 2 :] = (selected % available).flatten()
    return rows, age


class PatrolWorld(JointWorld):
  split_noise = True

  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    self.noise_mask = noise_rows(self.num_envs, self._feed is not None, self.device)[
      :, None
    ]
    self.routes = (
      kwargs["env"].unwrapped.command_manager.get_term("motion").teacher.patrol.routes
    )

  def _on_reset(self, batch):
    self.route = batch["patrol_route"]
    self.origin = batch["patrol_origin"]
    self.age = batch["patrol_age"]
    self.past_steps = (~batch["pad_mask"]).sum(1) - 1
    super()._on_reset(batch)

  def scene_at_lags(self, lags):
    return history_boxes(
      self.routes,
      self.route,
      self.origin,
      self.age + self.t,
      lags.minimum((self.past_steps + self.t)[:, None]),
    )

  def collision_boxes(self):
    boxes = self.routes.boxes(
      self.route, self.origin + STRIDE * (self.age[:, None] + self.t + 1)
    )
    return torch.cat((self.boxes.expand(len(boxes), -1, -1), boxes), 1)


def is_stage1_checkpoint(source: Path) -> bool:
  """Recognize a Stage 1 run or a numbered snapshot by its training metadata."""
  run = source.parent.parent if source.parent.name == "snapshots" else source
  metadata = run / RUN_FILE
  return (
    metadata.is_file()
    and json.loads(metadata.read_text()).get("recipe") == "classroom-joint-tracking"
  )


def load_actor_weights(actor, state, *, fresh_vision=False):
  if fresh_vision or "vision" not in actor.encoders:
    state = {k: v for k, v in state.items() if not k.startswith("encoders.vision.")}
    if "vision" in actor.encoders:
      state.update(
        {
          f"encoders.vision.{k}": v
          for k, v in actor.encoders["vision"].state_dict().items()
        }
      )
  actor.load_state_dict(state, strict=True)


class PatrolTrainer(Trainer):
  wm_env_cls = PatrolWorld
  replay_cls = PatrolReplay

  split_noise = True

  def __init__(self, *args, fresh_vision=False, **kwargs):
    self.fresh_vision = fresh_vision
    super().__init__(*args, **kwargs)

  def _init_policy(self):
    super()._init_policy()
    self.noise_mask = noise_rows(
      self.env.num_envs, self._sim_feed is not None, self.device
    )[:, None]

  def _load_initial_weights(self, actor, critic):
    source = Path(self.cfg.init_from)
    fresh_vision = self.fresh_vision or is_stage1_checkpoint(source)
    if fresh_vision and "vision" in actor.encoders:
      print(
        "[INFO] Stage 1 initialization: skipping Vision weights, training the new encoder from scratch"
      )
    load_actor_weights(
      actor,
      torch.load(source / "actor.pt", map_location=self.device),
      fresh_vision=fresh_vision,
    )
    critic.load_state_dict(torch.load(source / "critic.pt", map_location=self.device))
    self._wm.load_bundle(
      torch.load(source / "world_model.pt", map_location=self.device)
    )
    print(f"[INFO] Loaded policy and world model from {source}")

  def _buffer_schema(self):
    return super()._buffer_schema() | {
      "teacher_kind": FieldSpec(dtype=torch.uint8),
      "patrol_route": FieldSpec(2, torch.long),
      "patrol_origin": FieldSpec(2),
      "patrol_age": FieldSpec(dtype=torch.long),
    }

  def _step_and_store(self, actions, curr_states, actor_td, extra_fields):
    p = self.motion_cmd.teacher.patrol
    extra_fields.update(
      teacher_kind=self.motion_cmd.teacher.kind.to(torch.uint8),
      patrol_route=p.route.clone(),
      patrol_origin=p.origin.clone(),
      patrol_age=p.age.clone(),
    )
    return super()._step_and_store(actions, curr_states, actor_td, extra_fields)

  def scene_at_lags(self, lags):
    p = self.motion_cmd.teacher.patrol
    return history_boxes(p.routes, p.route, p.origin, p.age, lags)

  def measures(self):
    result = super().measures()
    c = self.motion_cmd
    t = c.teacher
    hit = self.env.unwrapped.termination_manager.get_term("patrol_collision")
    result.update(
      {
        **{
          f"{task.title()}/patrol_collision": hit[slice(*bounds)].sum()
          for task, bounds in self._sim_slots.items()
        },
        "Teacher/encounter": (t.matcher.ttc <= 2).float().mean(),
        "Teacher/side": (t.kind == 1).float().mean(),
        "Teacher/jump": (t.kind == 2).float().mean(),
        "Teacher/airborne": (t.state == State.AIRBORNE).float().mean(),
        "Teacher/prepare": (t.state == State.PREPARE).float().mean(),
        "Teacher/cancellations_per_active_episode": t.matcher.cancelled.float().mean(),
        "Teacher/cbf_residual": t.matcher.residual.mean(),
        "Teacher/unsafe": t.matcher.unsafe.float().mean(),
        "Teacher/patrol_margin": t.matcher.dynamic_margin.mean(),
      }
    )
    return result


if __name__ == "__main__":
  main(stage2=True, trainer=PatrolTrainer, configure_env=configure)
