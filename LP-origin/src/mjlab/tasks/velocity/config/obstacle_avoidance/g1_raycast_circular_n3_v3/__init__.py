"""LP-NavOA v6 tasks: locomotion backbone curriculum and the two navigation tasks.

LP-NavOA v6 任务注册：运动主干课程（locomotion backbone curriculum）与两个导航任务。

Registered tasks, and nothing else:
已注册的任务全景（按课程顺序组织）：

Backbone curriculum (locomotion, trained in order)
运动底座课程（按阶段顺序分阶段训练）：
  1. ``Mjlab-CircularGoal-Flat-G1Rw-Pure-v6``       circular heading-speed command
     阶段1：平地圆形航向与线速度追踪指令底座
  2. ``Mjlab-ObstacleFlat-AStar-G1Rw-Pure-v6``      A* waypoint guidance, flat obstacles
     阶段2：平地障碍物，A*全局路径航路点教师引导
  3. ``Mjlab-ObstacleMildRough-AStar-G1Rw-Pure-v6`` A* guidance, obstacles + mild rough
     阶段3：复合障碍物+轻度粗糙高程地形，A*航路点引导

Navigation tasks (open-wall and indoor), each with a planner-free twin
自主导航任务（直墙通道与室内布局），每种均包含带规划器与免规划器双版本：
  4. ``Mjlab-StraightApproach-LowSpeed-G1-v6``       teacher reachable goals
     任务1（教师引导）：直墙直线趋近任务，由专家可达目标生成器引导
  5. ``Mjlab-StraightApproach-LowSpeed-NoPP-G1-v6``  planner-free inference
     任务1（无规划器孪生）：移除专家教师，仅由蒸馏后的本地规划网络推理引导
  6. ``Mjlab-IndoorStraightApproach-G1-v6``          teacher reachable goals
     任务2（教师引导）：复杂室内墙体与柱体空间，由专家可达目标引导
  7. ``Mjlab-IndoorStraightApproach-NoPP-G1-v6``     planner-free inference
     任务2（无规划器孪生）：复杂室内环境纯策略/本地规划器端到端部署推理
"""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl.runner_raycast import VelocityRaycastOnPolicyRunner

from .env_cfgs import (
  unitree_g1_circular_goal_flat_g1rw_pure_h1_env_cfg,
  unitree_g1_indoor_straight_approach_reachable_h1_stage4_env_cfg,
  unitree_g1_indoor_straight_approach_reachable_nopp_h1_env_cfg,
  unitree_g1_obstacle_flat_g1rw_pure_astar_h1_env_cfg,
  unitree_g1_obstacle_mild_rough_g1rw_pure_astar_h1_env_cfg,
  unitree_g1_straight_approach_low_speed_reachable_h1_stage4_env_cfg,
  unitree_g1_straight_approach_low_speed_reachable_nopp_h1_env_cfg,
)
from .rl_cfg import unitree_g1_ppo_raycast_h1_runner_cfg

# ==============================================================================
# Backbone curriculum
# 运动底座递进课程注册
# ==============================================================================
# Stage 1: circular goal tracking on flat ground. Teaches the compact
# [heading error, target speed] command interface that every later stage reuses.
# 阶段 1：平地圆形目标跟踪。
# 训练紧凑的 [航向误差角 \Delta\psi, 目标线速度 v_{cmd}] 指令接口，后续所有阶段均复用该接口。
register_mjlab_task(
  task_id="Mjlab-CircularGoal-Flat-G1Rw-Pure-v6",
  env_cfg=unitree_g1_circular_goal_flat_g1rw_pure_h1_env_cfg(),
  play_env_cfg=unitree_g1_circular_goal_flat_g1rw_pure_h1_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_raycast_h1_runner_cfg(),
  runner_cls=VelocityRaycastOnPolicyRunner,
)

# Stage 2: flat obstacles with A* waypoint supervision. Introduces obstacle
# bypassing through intermediate waypoints while the command interface is fixed.
# 阶段 2：平地离散障碍物，加入 A* 路径航路点教师监督。
# 在指令接口固定的前提下，引入基于中间避障路点的绕行动作学习。
register_mjlab_task(
  task_id="Mjlab-ObstacleFlat-AStar-G1Rw-Pure-v6",
  env_cfg=unitree_g1_obstacle_flat_g1rw_pure_astar_h1_env_cfg(),
  play_env_cfg=unitree_g1_obstacle_flat_g1rw_pure_astar_h1_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_raycast_h1_runner_cfg(),
  runner_cls=VelocityRaycastOnPolicyRunner,
)

# Stage 3: 70% obstacles + 30% mild heightfield rough terrain, still A* guided.
# 阶段 3：70% 障碍物 + 30% 轻度高度场粗糙地面，仍保留 A* 引导。
# 增强策略对地面不平整度与台阶/碎石起伏的鲁棒性。
register_mjlab_task(
  task_id="Mjlab-ObstacleMildRough-AStar-G1Rw-Pure-v6",
  env_cfg=unitree_g1_obstacle_mild_rough_g1rw_pure_astar_h1_env_cfg(),
  play_env_cfg=unitree_g1_obstacle_mild_rough_g1rw_pure_astar_h1_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_raycast_h1_runner_cfg(),
  runner_cls=VelocityRaycastOnPolicyRunner,
)

# ==============================================================================
# Navigation task 1: open straight-wall, 0.5-1.2 m/s
# 导航任务 1：开阔直墙趋近避障任务（速度区间 0.5 ~ 1.2 m/s）
# ==============================================================================
# The teacher stays active and supplies reachable waypoints. This is the task
# the local planner is distilled on.
# 教师模式：专家规划器持续运行并提供动态可达路点。此环境用于训练和蒸馏本地规划网络（Local Planner）。
register_mjlab_task(
  task_id="Mjlab-StraightApproach-LowSpeed-G1-v6",
  env_cfg=unitree_g1_straight_approach_low_speed_reachable_h1_stage4_env_cfg(),
  play_env_cfg=unitree_g1_straight_approach_low_speed_reachable_h1_stage4_env_cfg(
    play=True
  ),
  rl_cfg=unitree_g1_ppo_raycast_h1_runner_cfg(),
  runner_cls=VelocityRaycastOnPolicyRunner,
)

# Planner-free twin: the planner waypoints are removed, so the frozen backbone
# is steered only by the learned local planner. Used for deployment-style
# evaluation of task 1.
# 免规划器孪生任务：完全移除 A* / 专家教师规划器路点生成，冻结的底层运动底座完全由已学习的本地规划器引导。
# 用于任务 1 的实机部署级评估验证。
register_mjlab_task(
  task_id="Mjlab-StraightApproach-LowSpeed-NoPP-G1-v6",
  env_cfg=unitree_g1_straight_approach_low_speed_reachable_nopp_h1_env_cfg(),
  play_env_cfg=unitree_g1_straight_approach_low_speed_reachable_nopp_h1_env_cfg(
    play=True
  ),
  rl_cfg=unitree_g1_ppo_raycast_h1_runner_cfg(),
  runner_cls=VelocityRaycastOnPolicyRunner,
)

# ==============================================================================
# Navigation task 2: indoor room layout, 0.5-1.2 m/s
# 导航任务 2：室内房间与走廊多障碍布局（速度区间 0.5 ~ 1.2 m/s）
# ==============================================================================
# Teacher-guided indoor navigation task.
# 教师引导版本：由专家生成器提供穿过复杂室内障碍物的连续可达路点。
register_mjlab_task(
  task_id="Mjlab-IndoorStraightApproach-G1-v6",
  env_cfg=unitree_g1_indoor_straight_approach_reachable_h1_stage4_env_cfg(),
  play_env_cfg=unitree_g1_indoor_straight_approach_reachable_h1_stage4_env_cfg(
    play=True
  ),
  rl_cfg=unitree_g1_ppo_raycast_h1_runner_cfg(),
  runner_cls=VelocityRaycastOnPolicyRunner,
)

# Planner-free indoor twin.
# 免规划器室内孪生版本：移除专家教师，验证端到端本地规划器在复杂室内场景的自主泛化避障能力。
register_mjlab_task(
  task_id="Mjlab-IndoorStraightApproach-NoPP-G1-v6",
  env_cfg=unitree_g1_indoor_straight_approach_reachable_nopp_h1_env_cfg(),
  play_env_cfg=unitree_g1_indoor_straight_approach_reachable_nopp_h1_env_cfg(play=True),
  rl_cfg=unitree_g1_ppo_raycast_h1_runner_cfg(),
  runner_cls=VelocityRaycastOnPolicyRunner,
)
