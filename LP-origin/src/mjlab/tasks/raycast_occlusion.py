"""Helpers for task-configured raycast near-occlusion domain randomization (DR).
针对任务配置中射线检测近场遮挡 (Raycast Near-Occlusion) 域随机化的辅助工具。

在有限感知 (Limited-Perception) 导航任务中，真实传感器 (如双目深度相机或固态激光雷达)
经常会因近处障碍物突现、镜面反射、视野盲区或数据丢帧产生近场点云遮挡。
本模块提供就地消除这些近场遮挡扰动参数的工具函数，用于基准测试或全视场调试。
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg

# Near-occlusion domain randomization parameter keys.
# 射线近场遮挡域随机化的参数键名列表。
RAYCAST_NEAR_OCCLUSION_PARAM_KEYS = (
  "near_occlusion_prob",
  "near_occlusion_distance_range",
  "near_occlusion_ray_prob",
  "near_occlusion_full_frame_prob",
)

# Default raycast observation group names.
# 默认的射线观测组项名称列表 (包含全局前视、左目、右目射线感知)。
DEFAULT_RAYCAST_OBSERVATION_NAMES = (
  "raycast",
  "raycast_left",
  "raycast_right",
)


def disable_raycast_near_occlusion(
  env_cfg: ManagerBasedRlEnvCfg,
  observation_names: tuple[str, ...] = DEFAULT_RAYCAST_OBSERVATION_NAMES,
) -> tuple[str, ...]:
  """Remove task-configured near-field raycast occlusion parameters.
  就地移除任务配置中的近场射线检测遮挡与丢失扰动参数。

  Tasks enable observation-level near-field occlusion by injecting optional
  keyword arguments into the raycast observation term params. Removing those
  keys restores the default behavior of ``raycast_distances`` without changing
  the underlying sensor or observation function wiring.
  任务通过向射线观测项参数中注入概率和距离范围字典开启近场遮挡。
  移除这些参数键可在不修改底层传感器与观测管道的情况下恢复纯净的物理距离探测。

  Args:
    env_cfg: Environment configuration to mutate in place.
      需要就地修改的环境配置对象 (ManagerBasedRlEnvCfg)。
    observation_names: Raycast observation group names to inspect.
      要检查并清理的射线观测组项名称元组。

  Returns:
    Tuple of observation group names whose term params were updated.
    成功清理并禁用遮挡参数的观测组项名称元组。
  """
  disabled_groups: list[str] = []

  for obs_name in observation_names:
    if obs_name not in env_cfg.observations:
      continue

    obs_group = env_cfg.observations[obs_name]
    if obs_name not in obs_group.terms:
      continue

    obs_term = obs_group.terms[obs_name]
    if not obs_term.params:
      continue

    # Check if any near-occlusion parameters are configured.
    # 检查是否存在近场遮挡相关的随机化参数。
    if not any(key in obs_term.params for key in RAYCAST_NEAR_OCCLUSION_PARAM_KEYS):
      continue

    # Clean out near-occlusion parameter keys.
    # 弹出所有近场遮挡参数键。
    params = dict(obs_term.params)
    for key in RAYCAST_NEAR_OCCLUSION_PARAM_KEYS:
      params.pop(key, None)
    obs_term.params = params
    disabled_groups.append(obs_name)

  return tuple(disabled_groups)
