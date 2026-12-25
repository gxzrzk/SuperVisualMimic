"""Two-stage LP locomotion with map navigation and single-frame torso depth."""

from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp.classroom_goal_command import ClassroomGoalCfg
from mjlab.tasks.velocity.mdp.four_view import (
  HEIGHT,
  VIEWS,
  WIDTH,
  cameras,
  depth_image,
)
from mjlab.tasks.velocity.navigation.classroom import add_classroom
from mjlab.tasks.velocity.rl import VelocityRaycastOnPolicyRunner

from ..g1_raycast_circular_n3_v3.env_cfgs import (
  _enable_command_safety_envelope,
  unitree_g1_circular_goal_flat_g1rw_pure_h1_env_cfg,
)
from ..g1_raycast_circular_n3_v3.rl_cfg import unitree_g1_ppo_raycast_h1_runner_cfg


def furnish(spec):
  add_classroom(spec.worldbody, include_floor=False)


def make_env(furnished, play=False):
  cfg = unitree_g1_circular_goal_flat_g1rw_pure_h1_env_cfg(play=play)
  cfg.episode_length_s = 1e9 if play else 15.0
  # Single-world playback cannot borrow unused contacts from parallel worlds.
  cfg.sim.nconmax = 128
  # Each Warp world has its own copy of the same room at the origin.
  cfg.scene.env_spacing = 0.0
  cfg.curriculum.clear()
  goal = ClassroomGoalCfg(
    entity_name="robot",
    furnished=furnished,
    resampling_time_range=(1e9, 1e9),
    debug_vis=play,
  )
  cfg.commands = {"goal": goal}
  _enable_command_safety_envelope(cfg)
  safety = goal.safety_velocity_envelope
  safety.forward_sensor_name = "depth_front"
  safety.left_sensor_name = "depth_left"
  safety.right_sensor_name = "depth_right"
  for key in list(cfg.events):
    if key.startswith("camera_"):
      del cfg.events[key]
  for key in ("raycast", "raycast_left", "raycast_right"):
    del cfg.observations[key]
  cfg.scene.sensors = (
    tuple(s for s in cfg.scene.sensors if not s.name.startswith("raycast")) + cameras()
  )
  for name in VIEWS:
    cfg.observations[name] = ObservationGroupCfg(
      terms={name: ObservationTermCfg(func=depth_image, params={"sensor_name": name})},
      concatenate_terms=True,
      enable_corruption=False,
    )
  if furnished:
    cfg.scene.spec_fn = furnish
    # Pure-v6 drops these existing LP obstacle penalties. Restore them only
    # for the furnished room, with the original coefficients.
    for name, func, weight in (
      ("body_collision", mdp.body_collision_penalty, -1.0),
      ("feet_collision", mdp.feet_collision_penalty, -0.5),
    ):
      cfg.rewards[name] = RewardTermCfg(
        func=func, weight=weight, params={"sensor_name": name}
      )
  return cfg


def make_runner():
  cfg = unitree_g1_ppo_raycast_h1_runner_cfg()
  cfg.experiment_name = "g1_depth4"
  cfg.obs_groups["actor"] = ("actor", *VIEWS)
  cfg.actor.raycast_obs_name = tuple(VIEWS)
  cfg.actor.raycast_grid_size = (HEIGHT, WIDTH)
  cfg.max_iterations = 4000
  return cfg


for stage, furnished in ((1, False), (2, True)):
  register_mjlab_task(
    task_id=f"Mjlab-G1-Depth4-Stage{stage}",
    env_cfg=make_env(furnished),
    play_env_cfg=make_env(furnished, play=True),
    rl_cfg=make_runner(),
    runner_cls=VelocityRaycastOnPolicyRunner,
  )
