"""LP Pure-v6 with four torso depth views and a final classroom terrain."""

from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.mdp.four_view import (
  HEIGHT,
  VIEWS,
  WIDTH,
  cameras,
  depth_image,
)
from mjlab.tasks.velocity.navigation.classroom import ROOM_SIZE, ClassroomTerrainCfg
from mjlab.tasks.velocity.rl import VelocityRaycastOnPolicyRunner
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from ..g1_raycast_circular_n3_v3.env_cfgs import (
  unitree_g1_circular_goal_flat_g1rw_pure_h1_env_cfg,
  unitree_g1_obstacle_flat_g1rw_pure_astar_h1_env_cfg,
  unitree_g1_obstacle_mild_rough_g1rw_pure_astar_h1_env_cfg,
)
from ..g1_raycast_circular_n3_v3.rl_cfg import unitree_g1_ppo_raycast_h1_runner_cfg

STAGES = {
  1: unitree_g1_circular_goal_flat_g1rw_pure_h1_env_cfg,
  2: unitree_g1_obstacle_flat_g1rw_pure_astar_h1_env_cfg,
  3: unitree_g1_obstacle_mild_rough_g1rw_pure_astar_h1_env_cfg,
}


def make_env(stage, play=False):
  cfg = STAGES[stage](play=play)
  # Single-world playback cannot borrow unused contacts from parallel worlds.
  if play:
    cfg.sim.nconmax = 128
  goal = cfg.commands["goal"]
  if stage == 3:
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
      size=ROOM_SIZE, sub_terrains={"classroom": ClassroomTerrainCfg(proportion=1.0)}
    )
    cfg.scene.terrain.max_init_terrain_level = 0
    # The room centre is occupied. Start in the aisle between desk columns.
    cfg.events["reset_base"].params["pose_range"].update(x=(1.4, 1.8), y=(-3.5, 3.5))
    if hasattr(goal, "path_planning"):
      goal.path_planning.centered_room = True
      goal.path_planning.grid_resolution = 0.1
      goal.min_target_distance = 2.0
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
  return cfg


def make_runner(stage):
  cfg = unitree_g1_ppo_raycast_h1_runner_cfg()
  cfg.experiment_name = "g1_depth4_v6"
  cfg.obs_groups["actor"] = ("actor", *VIEWS)
  cfg.actor.raycast_obs_name = tuple(VIEWS)
  cfg.actor.raycast_grid_size = (HEIGHT, WIDTH)
  cfg.max_iterations = 4500 if stage == 3 else 4000
  return cfg


for stage in STAGES:
  register_mjlab_task(
    task_id=f"Mjlab-G1-Depth4-Stage{stage}",
    env_cfg=make_env(stage),
    play_env_cfg=make_env(stage, play=True),
    rl_cfg=make_runner(stage),
    runner_cls=VelocityRaycastOnPolicyRunner,
  )
