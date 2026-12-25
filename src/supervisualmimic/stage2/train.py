"""Train Motion or both tracking branches on the moving classroom."""

import json
from pathlib import Path

import torch

from supervisualmimic.runners.runner import RUN_FILE
from supervisualmimic.safe import PatrolForecast, future_patrol_cost, link_cbf_cost
from supervisualmimic.safe import config as safety
from supervisualmimic.safe.future_patrol import ForecastStats
from supervisualmimic.stage1.joint import JointReplay, pack_goals
from supervisualmimic.stage1.runner import FieldSpec, JointWorld
from supervisualmimic.stage1.train import Trainer, main

from .depth_history import CollectionDepthHistory, DepthHistory
from .environment import TrackingDeviation, configure, noise_rows
from .imagination import CONTEXT_SIZE, ImaginedTeacher, ReplanCfg, teacher_context
from .patrol import HULLS, STRIDE, patrol_box_velocity
from .teacher import State


def history_boxes(routes, route, origin, age, lags):
  # Each depth frame uses its own sensor timestamp and episode reset padding.
  return routes.boxes(
    route[:, None],
    origin[:, None] + STRIDE * (age[:, None] - lags).clamp_min(0)[..., None],
  )


class PatrolReplay(JointReplay):
  """Sample uniformly within each task/noise group and retain replanning context."""

  sequence_fields = ("teacher_context",)


class PatrolWorld(JointWorld):
  split_noise = True

  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    # Share differentiable FK with Link-CBF even when compilation is disabled.
    if safety.vision_link_cbf_enabled and "vision" in self._slots:
      self.body_fk = self.representation.world_frame_bodies
    self.noise_mask = noise_rows(self.num_envs, self._feed is not None, self.device)[
      :, None
    ]
    self.routes = (
      kwargs["env"].unwrapped.command_manager.get_term("motion").teacher.patrol.routes
    )

  replanner = None
  forecast = None

  def enable_forecast(self, weight):
    self.future_weight = weight
    self.body_fk = self.representation.world_frame_bodies
    self.forecast = PatrolForecast(self.horizon, self.representation.dt, self.device)
    self.forecast_stats = ForecastStats(self.device)

  def safety_metrics(self):
    return self.forecast_stats.pop() if self.forecast is not None else {}

  @property
  def eager_policy_update(self):
    # Sparse matches change shape. Even with recorded references, capturing
    # the full 48 x 1024 joint update exhausts a 48 GiB GPU at instantiation.
    large_joint = (
      self._feed is not None and self.horizon >= 48 and self.num_envs >= 1024
    )
    return self.replanner is not None or large_joint

  def _wm_step(self, *args, **kwargs):
    result = super()._wm_step(*args, **kwargs)
    if self.forecast is not None:
      lo, hi = self._slots["vision"]
      self.forecast_alive = self.forecast_alive * (1 - result[3][lo:hi].detach())
    if self.replanner is not None:
      self.replanner.gate.alive &= result[3].detach() < 1.0
    return result

  def _current_reference(self):
    current = super()._current_reference()
    if self.t == 0 or self.replanner is None:
      return current
    return self.replanner.advance(
      self.t, self.aux_state, self.joint_state, *current, self.motion.fk
    )

  def _on_reset(self, batch):
    if self.replanner is not None:
      self.replanner.reset(batch, self.aux_state)
    self.route = batch["patrol_route"]
    self.origin = batch["patrol_origin"]
    self.age = batch["patrol_age"]
    if self.forecast is not None:
      lo, hi = self._slots["vision"]
      self.forecast.reset(
        self.routes, self.route[lo:hi], self.origin[lo:hi], self.age[lo:hi], STRIDE
      )
      self.forecast_alive = self.origin.new_ones(hi - lo)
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

  def _obstacle_reward(self, reward, bodies, boxes, distance, normals=None):
    if "vision" not in self._slots or (
      not safety.vision_link_cbf_enabled and self.forecast is None
    ):
      return reward
    lo, hi = self._slots["vision"]
    dt = self.representation.dt
    points, velocity = bodies[0][lo:hi], bodies[2][lo:hi]
    if safety.vision_link_cbf_enabled:
      count = self.boxes.shape[1]
      cost, patrol_cbf = link_cbf_cost(
        points,
        velocity,
        self.radii,
        boxes[lo:hi],
        distance[lo:hi],
        count,
        patrol_box_velocity(boxes[lo:hi, count:]),
        normals=normals[lo:hi] if normals is not None else None,
        return_patrol=True,
      )
    else:
      cost = patrol_cbf = torch.zeros_like(reward[lo:hi])
    f = self.forecast
    if f is not None:
      # FK body 0 is the pelvis at the predicted (t + 1) state.
      future = f.at(self.t + 1)
      v = velocity[:, 0, :2]
      raw, gap, risk = future_patrol_cost(
        points[:, 0, :2], v, future, f.active, f.times, f.weights
      )
      penalty = self.future_weight * raw
      self.forecast_stats.add(
        self.forecast_alive,
        future,
        f.active,
        f.times,
        v,
        gap,
        risk,
        penalty,
        patrol_cbf,
        reward[lo:hi] / dt,
      )
      cost = cost + penalty
    vision = reward[lo:hi] - dt * cost
    return torch.cat((reward[:lo], vision, reward[hi:]))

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

  @property
  def use_replanner(self):
    return (
      self.cfg.imagination_replan and self.cfg.policy.horizon > ReplanCfg.min_remaining
    )

  def _init_policy(self):
    super()._init_policy()
    world = self.wm_env
    if self.cfg.future_patrol_weight and "vision" in world._slots:
      world.enable_forecast(self.cfg.future_patrol_weight)
    if self.cfg.accelerate_imagination and torch.device(self.device).type == "cuda":
      world.body_fk = torch.compile(
        world.representation.world_frame_bodies, fullgraph=True, dynamic=False
      )
      if world._feed is not None:
        world.depth_history = DepthHistory(
          world.task_specs[-1], world.num_envs // 2, self.device
        )
    if self.use_replanner:
      self.wm_env.replanner = ImaginedTeacher(
        self.motion_cmd.teacher, self.wm_env.num_envs
      )
    self.noise_mask = noise_rows(
      self.env.num_envs, self._sim_feed is not None, self.device
    )[:, None]

    self.collection_history = None
    if self._sim_feed is not None:
      self.collection_history = CollectionDepthHistory(
        self._active_task_specs[-1], self.env.num_envs // 2, self.device
      )

  def setup_failure_replay(self):
    super().setup_failure_replay()
    if self.replay_buffer.failures is not None:
      self.replay_buffer.failures.recent_dynamic_max_ratio = (
        self.cfg.recent_dynamic_max_ratio
      )
      self.deviation = TrackingDeviation(self.env.num_envs, self.device)

  def _seed_sim_history(self):
    super()._seed_sim_history()
    if self.collection_history is not None:
      self.collection_history.clear()
      self._sim_feed.clear()
      self._sim_restarted = None

  def _collection_goals(self, motion_times, aux_state):
    if self.collection_history is None:
      return super()._collection_goals(motion_times, aux_state)
    c = self.motion_cmd
    pixels = self.collection_history.read(
      self._sim_feed, c.terrain_ids, c.teacher.patrol.boxes(), self._sim_restarted
    )
    vision = torch.cat((pixels, self._vision_inputs(aux_state)[len(pixels) :]), -1)
    return pack_goals(vision, c.window, aux_state)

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
    schema = super()._buffer_schema() | {
      "patrol_route": FieldSpec(len(HULLS), torch.long),
      "patrol_origin": FieldSpec(len(HULLS)),
      "patrol_age": FieldSpec(dtype=torch.long),
    }

    if self.use_replanner:
      schema["teacher_context"] = FieldSpec(CONTEXT_SIZE)
    return schema

  def _step_and_store(self, actions, curr_states, actor_td, extra_fields):
    p = self.motion_cmd.teacher.patrol
    if self.use_replanner:
      extra_fields["teacher_context"] = teacher_context(self.motion_cmd.teacher)
    extra_fields.update(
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
