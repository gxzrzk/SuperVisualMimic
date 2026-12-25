"""Motion and vision tracking on the same classroom dynamics model."""

import torch

from supervisualmimic.envs.multi_task_world_model_env import MultiTaskWorldModelEnv
from supervisualmimic.replay_buffer import FieldSpec
from supervisualmimic.runners.failure_replay import FailureReplay, failure_kind
from supervisualmimic.runners.runner import SuperVisualMimicRunner
from supervisualmimic.terrain.boxes import box_signed_distance

from .joint import JointReplay, VisionPolicy, goals
from .reference import GOAL_DIM, motion_goal, targets


class JointWorld(MultiTaskWorldModelEnv):
  def __init__(self, **kwargs):
    super().__init__(**kwargs)
    c = kwargs["env"].unwrapped.command_manager.get_term("motion")
    self.max_step_reward = 5.0 * self.representation.dt
    self.boxes = c.terrain_table
    self.radii = self.boxes.new_tensor(
      [0.13 if name in ("pelvis", "torso_link") else 0.065 for name in c.cfg.body_names]
    )
    self.mask_finished = True

  def sample_initial_states(self):
    return self.replay_buffer.starts(
      self.state_history_length,
      self.num_envs,
      self.horizon,
      motion_only=self._feed is None,
      split_noise=self.split_noise,
    )

  def _on_reset(self, batch):
    self.t = 0
    self.commands = batch["commands"]
    self.last = batch["last"]
    self.ref = batch["reference"].float()
    self.ref[..., 3:7] = torch.nn.functional.normalize(self.ref[..., 3:7], dim=-1)
    self.target = targets(self.motion.fk, self.ref, self.representation.dt)
    super()._on_reset(batch)

  def _compute_commands(self):
    self.t += 1
    if self._feed is not None:
      self._feed.advance(self.aux_state, self.representation.joint_pos(self.rep_state))
    self._update_goal()

  split_noise = False
  scene_at_lags = None

  def _current_reference(self):
    bodies = tuple(body[:, self.t] for body in self.target)
    return self.ref[:, self.t], self.commands[:, self.t], bodies

  def _update_goal(self):
    window, command, self._ref_body_state = self._current_reference()
    if self._feed is None:
      self._wm_goal_obs = motion_goal(window, self.aux_state)
      self._task_goal_obs = {"motion": self._wm_goal_obs}
      return
    self._task_goal_obs = goals(
      self.task_specs,
      self._feed,
      self.terrain_ids,
      command,
      self.aux_state,
      window,
      self.scene_at_lags,
      split_noise=self.split_noise,
      depth_history=self.depth_history,
      step=self.t,
    )
    self._wm_goal_obs = self._task_goal_obs["motion"]

  def collision_boxes(self):
    return self.boxes

  body_fk = None
  depth_history = None

  def _obstacle_reward(self, reward, bodies, boxes, distance, normals=None):
    return reward

  def _score_step(self, aux, rep, action, last_action):
    # Keep the FK graph for the reward. Collision detection only reads positions.
    bodies = self.body_fk(aux, rep) if self.body_fk is not None else None
    aux, rep, joints, prob, reward = super()._score_step(
      aux, rep, action, last_action, bodies=bodies
    )
    with torch.no_grad():
      if bodies is None:
        bodies = self.representation.world_frame_bodies(aux, rep)
      boxes = self.collision_boxes()
      distance, normals = box_signed_distance(bodies[0][:, :, None], boxes[:, None])
      collision = (distance <= self.radii[:, None]).any(dim=(1, 2))
      outside = aux[:, :2].abs().amax(-1) > 5
      hard = collision | outside | (self.last <= self.t)
    reward = self._obstacle_reward(reward, bodies, boxes, distance, normals)
    return aux, rep, joints, torch.where(hard, 1.0, prob), reward


class JointRunner(SuperVisualMimicRunner):
  wm_env_cls = JointWorld
  replay_cls = JointReplay
  compile_imagination = False

  deviation = None

  def setup_failure_replay(self):
    cfg = self.cfg
    if not cfg.failure_replay_version:
      return
    groups = len(self._sim_slots) * (2 if self.split_noise else 1)
    self.replay_buffer.failures = FailureReplay(
      self.replay_buffer,
      groups,
      cfg.policy.horizon,
      cfg.max_iterations,
      cfg.failure_replay_version,
      cfg.failure_memory_capacity,
    )

  def _act_in_sim(self, reading, actions):
    sampler = self.replay_buffer.failures
    if sampler is not None and sampler.version >= 3:
      sampler.approach(reading.aux_state[:, :2])
    if self.deviation is not None:
      # _refresh replaces the window during env.step, while qpos mutates in place.
      window = self.motion_cmd.window
      env = self.env.unwrapped
      previous_xy = env.sim.data.qpos[:, :2].clone()
    result = super()._act_in_sim(reading, actions)
    if sampler is not None:
      event = None
      if self.deviation is not None:
        event = self.deviation.update(
          window,
          previous_xy,
          env.sim.data.qpos,
          env.episode_length_buf,
          self._sim_restarted,
        )
      sampler.record(failure_kind(self.env.unwrapped), self._sim_restarted, event)
    return result

  def _init_policy(self):
    super()._init_policy()
    self.wm_env.horizon = self.cfg.policy.horizon

  def _policy_input_dims(self):
    actor, critic = super()._policy_input_dims()
    return actor, critic - self._num_goals + GOAL_DIM

  def _buffer_schema(self):
    return super()._buffer_schema() | {"teacher_command": FieldSpec(2)}

  split_noise = False
  scene_at_lags = None

  def _vision_inputs(self, aux_state):
    return self.motion_cmd.direction

  def _collection_goals(self, motion_times, aux_state):
    c = self.motion_cmd
    if self._sim_feed is None:
      return {"motion": motion_goal(c.window, aux_state)}
    return goals(
      self._active_task_specs,
      self._sim_feed,
      c.terrain_ids,
      self._vision_inputs(aux_state),
      aux_state,
      c.window,
      self.scene_at_lags,
      split_noise=self.split_noise,
    )

  def _step_and_store(self, actions, curr_states, actor_td, extra_fields):
    c = self.motion_cmd
    # Teacher advances its commands in place during env.step.
    extra_fields["teacher_command"] = c.direction.clone()
    self.replay_buffer.store_reference(c.window)
    return super()._step_and_store(actions, curr_states, actor_td, extra_fields)

  @torch.no_grad()
  def _save_weights(self, directory):
    files = super()._save_weights(directory)
    actor = self.policy_learner.actor
    if "vision" not in actor.encoders:
      return files
    examples = (
      torch.zeros(1, actor.task_specs[-1].goal_dim, device=self.device),
      torch.zeros(1, actor.history_length, actor.obs_dim, device=self.device),
    )
    path = directory / "vision.pt"
    torch.jit.trace(VisionPolicy(actor), examples).save(str(path))
    return [*files, str(path)]

  def measures(self):
    c = self.motion_cmd
    manager = self.env.unwrapped.termination_manager
    fall = manager.get_term("anchor_pos") | manager.get_term("anchor_ori")
    result = {
      "Teacher/switches": c.teacher.switches.float().mean(),
      "Teacher/route_valid": c.teacher.nav.state.route_valid.float().mean(),
    }
    if self.replay_buffer.failures is not None:
      stats = self.replay_buffer.failures.stats
      result.update({f"FailureReplay/{k}": v for k, v in stats.items()})
    for task, bounds in self._sim_slots.items():
      prefix, rows = task.title(), slice(*bounds)
      result[f"{prefix}/tracking_reward"] = c.score[rows].mean()
      for name, metric in (
        ("goals", c.finished),
        ("episodes", self._sim_restarted),
        ("collision", manager.get_term("classroom_collision")),
        ("fall", fall),
        ("outside", manager.get_term("outside")),
        ("failure", manager.terminated),
        ("timeout", manager.time_outs & ~manager.terminated),
      ):
        result[f"{prefix}/{name}"] = metric[rows].sum()
    if "vision" in self._sim_slots:
      result["Tracking/reward_gap"] = (
        result["Motion/tracking_reward"] - result["Vision/tracking_reward"]
      )
    return result
