"""Stage 1B. Replay carries the navigation state preceding each action."""

import math
from pathlib import Path

import torch

from supervisualmimic.envs.multi_task_world_model_env import MultiTaskWorldModelEnv
from supervisualmimic.learners.learner_utils import CapturedUpdate, build_optimizers
from supervisualmimic.navigation.turn_control import navigation_command
from supervisualmimic.replay_buffer import FieldSpec
from supervisualmimic.terrain.command import heading_of

from .train import StageRunner


class NavigationWorld(MultiTaskWorldModelEnv):
  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    c = kwargs["env"].unwrapped.command_manager.get_term("motion")
    self.reward = c.reward
    dt = c.reward.dt
    self.max_step_reward = dt * 1.5 * (1 + 1.5 * (0.5 * math.pi / dt + 0.05))
    self.nav_cfg = c.teacher.cfg
    self.planner = c.teacher.planner

  def _on_reset(self, batch):
    self.waypoint, self.start, self.goal = batch["route"].split(2, dim=-1)
    self.valid = batch["valid"]
    self.turning = batch["turning"]
    self.history = batch["progress"].reshape(-1, self.reward.window, 2)
    super()._on_reset(batch)

  def _compute_commands(self):
    self._feed.advance(self.aux_state, self.representation.joint_pos(self.rep_state))
    self._update_goal()

  def _update_goal(self):
    xy = self.aux_state[:, :2]
    yaw = heading_of(self.aux_state[:, 3:7])
    command, self.scale = navigation_command(
      self.nav_cfg, xy, yaw, self.waypoint, self.start, self.goal, self.valid
    )
    self._wm_goal_obs = self.planner.limit_speed(xy, yaw, command)
    # Only the continuous navigation command enters the visual encoder.
    self.motion_times = self._wm_goal_obs
    self._build_task_goals()

  def _wm_step(self, rep_state, aux_state, action, last_action, sim_ctx):
    aux, rep = self.dynamics(rep_state, action, aux_state, sim_ctx, self.terrain_feat)
    bodies = self.representation.world_frame_bodies(aux, rep)
    score, terms, self.history = self.reward(
      aux_state,
      aux,
      bodies,
      self.representation.joint_pos(rep),
      action,
      last_action,
      self._wm_goal_obs,
      self.scale,
      self.history,
      self.turning,
    )
    self.turning = terms.turning
    # End this imagination at the local waypoint. Physics replans the next leg.
    reached = (aux[:, :2] - self.waypoint).norm(dim=-1) < self.nav_cfg.reach_distance
    done = (
      terms.collision
      | reached
      | (aux[:, 2] < self._anchor_pos_threshold)
      | (bodies[1][:, 0, 2, 2] < self._anchor_ori_threshold)
      | (aux[:, :2].abs().amax(-1) > 5)
    )
    return (
      aux,
      rep,
      self.representation.joint_state(rep),
      done.float(),
      score * self.reward.dt,
    )


class NavigationRunner(StageRunner):
  wm_env_cls = NavigationWorld
  # Full-step Inductor fusion produced NaN policy gradients on long rollouts.
  # Ray casting, the actor and CUDA graph replay remain accelerated.
  compile_imagination = False

  def _buffer_schema(self):
    return super()._buffer_schema() | dict(
      route=FieldSpec(6),
      progress=FieldSpec(2 * self.motion_cmd.reward.window),
      turning=FieldSpec(dtype=torch.bool),
      valid=FieldSpec(dtype=torch.bool),
    )

  def _build_sim_obs_td(
    self, rep_state, aux_state, sim_actor_obs, motion_times, sim_ctx
  ):
    return super()._build_sim_obs_td(
      rep_state, aux_state, sim_actor_obs, self.motion_cmd.direction, sim_ctx
    )

  def _step_and_store(self, actions, curr_states, actor_td, extra_fields):
    c = self.motion_cmd
    s = c.teacher.state
    extra_fields.update(
      route=torch.cat([s.waypoint, s.segment_start, s.final_goal], -1),
      valid=s.route_valid.clone(),
      turning=c.turning.clone(),
      progress=c.history.flatten(1).clone(),
    )
    return super()._step_and_store(actions, curr_states, actor_td, extra_fields)

  def _load_initial_weights(self, actor, critic):
    source = Path(self.cfg.init_from)
    self._wm.load_bundle(
      torch.load(source / "world_model.pt", map_location=self.device)
    )
    weights = torch.load(source / "actor.pt", map_location=self.device)
    for name in ("decoder", "obs_normalizer"):
      prefix = name + "."
      getattr(actor, name).load_state_dict(
        {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
      )
    actor.decoder.requires_grad_(False)
    print(
      "[INFO] Transferred world model, decoder and proprioception statistics from",
      source,
    )

  def _update_actor_normalization(self, actor_inputs):
    pass

  def _optimizers(self, module, factor):
    cfg = self.cfg.policy
    return build_optimizers(
      [module], cfg.lr * factor, betas=(0.9, cfg.beta2), device=self.device
    )

  def _init_policy(self):
    super()._init_policy()
    p = self.policy_learner
    p.actor_optimizers = self._optimizers(p.actor.encoders["vision"], 1.0)
    self.decoder_lr = 0.0

  def before_step(self, step):
    if step == self.freeze_steps + 1:
      p = self.policy_learner
      p.actor.decoder.requires_grad_(True)
      p.actor_optimizers.extend(self._optimizers(p.actor.decoder, 0.1))
      p._captured_update = CapturedUpdate(p._update_from, p._graph_state)
      self.decoder_lr = 0.1 * self.cfg.policy.lr
      print("[INFO] Decoder unfrozen at", step, "lr", self.decoder_lr)

  def measures(self):
    c = self.motion_cmd
    return {
      "finished_goals": c.finished.sum(),
      "episodes": self._sim_restarted.sum(),
      "collisions": c.terms.collision.sum(),
      "Navigation/velocity": c.terms.track_goal_velocity.mean(),
      "Navigation/heading": c.terms.track_ang_vel_cmd.mean(),
      "Safety/wall_cbf": c.terms.wall_cbf.mean(),
      "Navigation/route_valid": c.teacher.state.route_valid.float().mean(),
      "Train/decoder_lr": c.direction.new_tensor(self.decoder_lr),
    }
