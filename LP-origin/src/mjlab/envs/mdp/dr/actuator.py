"""Domain randomization functions for actuators and special entity-level DR.

执行机构与延迟领域随机化模块 (Actuator & Delay Domain Randomization)
-------------------------------------------------------------------
提供执行机构动力学特性与通信延迟的领域随机化接口：
1. `pd_gains`: 关节 PD 控制器比例刚度增益 $k_p$ 与微分阻尼增益 $k_d$ 随机化
2. `effort_limits`: 执行机构最大输出力矩/推力上限 $\tau_{max}$ 随机化
3. `sync_actuator_delays`: 多执行器延迟步数同步随机化 (模拟统一传感器/执行器总线延迟)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch

from mjlab.actuator import BuiltinPositionActuator, IdealPdActuator, XmlPositionActuator
from mjlab.actuator.delayed_actuator import DelayedActuator
from mjlab.entity import Entity
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from ._core import _DEFAULT_ASSET_CFG
from ._types import resolve_distribution

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@requires_model_fields("actuator_gainprm", "actuator_biasprm")
def pd_gains(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  kp_range: tuple[float, float],
  kd_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Literal["uniform", "log_uniform"] = "uniform",
  operation: Literal["scale", "abs"] = "scale",
) -> None:
  """Randomize PD stiffness and damping gains.

  随机化执行机构 PD 控制器的刚度与阻尼增益 ($k_p, k_d$)。

  Args:
    env: The environment. RL 强化学习环境实例。
    env_ids: Environment IDs to randomize. If None, randomizes all. 待随机化的环境 ID 集合。
    kp_range: (min, max) for proportional gain randomization. 比例增益 $k_p$ 随机化区间。
    kd_range: (min, max) for derivative gain randomization. 微分增益 $k_d$ 随机化区间。
    asset_cfg: Asset configuration specifying which entity and actuators. 目标实体与执行机构配置。
    distribution: Distribution type ("uniform" or "log_uniform"). 采样分布类型。
    operation: "scale" multiplies default gains by sampled values, "abs" sets
      absolute values. 结合方式：scale 缩放默认值，abs 设置绝对值。
  """
  asset: Entity = env.scene[asset_cfg.name]

  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.int)

  # 解析受控执行机构列表
  if isinstance(asset_cfg.actuator_ids, list):
    actuators = [asset.actuators[i] for i in asset_cfg.actuator_ids]
  elif isinstance(asset_cfg.actuator_ids, slice):
    actuators = asset.actuators[asset_cfg.actuator_ids]
  else:
    actuators = [asset.actuators[asset_cfg.actuator_ids]]

  # 若包裹了延迟包装器，解包获取底层基础执行器
  actuators = [
    a.base_actuator if isinstance(a, DelayedActuator) else a for a in actuators
  ]

  for actuator in actuators:
    ctrl_ids = actuator.global_ctrl_ids

    dist = resolve_distribution(distribution)
    kp_samples = dist.sample(
      torch.tensor(kp_range[0], device=env.device),
      torch.tensor(kp_range[1], device=env.device),
      (len(env_ids), len(ctrl_ids)),
      env.device,
    )
    kd_samples = dist.sample(
      torch.tensor(kd_range[0], device=env.device),
      torch.tensor(kd_range[1], device=env.device),
      (len(env_ids), len(ctrl_ids)),
      env.device,
    )

    # 针对原生 MuJoCo 内置/XML 位置执行器写入 gainprm 与 biasprm
    if isinstance(actuator, (BuiltinPositionActuator, XmlPositionActuator)):
      if operation == "scale":
        default_gainprm = env.sim.get_default_field("actuator_gainprm")
        default_biasprm = env.sim.get_default_field("actuator_biasprm")
        env.sim.model.actuator_gainprm[env_ids[:, None], ctrl_ids, 0] = (
          default_gainprm[ctrl_ids, 0] * kp_samples
        )
        env.sim.model.actuator_biasprm[env_ids[:, None], ctrl_ids, 1] = (
          default_biasprm[ctrl_ids, 1] * kp_samples
        )
        env.sim.model.actuator_biasprm[env_ids[:, None], ctrl_ids, 2] = (
          default_biasprm[ctrl_ids, 2] * kd_samples
        )
      elif operation == "abs":
        env.sim.model.actuator_gainprm[env_ids[:, None], ctrl_ids, 0] = kp_samples
        env.sim.model.actuator_biasprm[env_ids[:, None], ctrl_ids, 1] = -kp_samples
        env.sim.model.actuator_biasprm[env_ids[:, None], ctrl_ids, 2] = -kd_samples

    # 针对理想 PD 执行器直接调用 set_gains 接口
    elif isinstance(actuator, IdealPdActuator):
      assert actuator.stiffness is not None
      assert actuator.damping is not None
      if operation == "scale":
        assert actuator.default_stiffness is not None
        assert actuator.default_damping is not None
        actuator.set_gains(
          env_ids,
          kp=actuator.default_stiffness[env_ids] * kp_samples,
          kd=actuator.default_damping[env_ids] * kd_samples,
        )
      elif operation == "abs":
        actuator.set_gains(env_ids, kp=kp_samples, kd=kd_samples)

    else:
      raise TypeError(
        f"pd_gains only supports BuiltinPositionActuator, "
        f"XmlPositionActuator, and IdealPdActuator (optionally wrapped "
        f"with DelayedActuator), got {type(actuator).__name__}"
      )


@requires_model_fields("actuator_forcerange")
def effort_limits(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  effort_limit_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Literal["uniform", "log_uniform"] = "uniform",
  operation: Literal["scale", "abs"] = "scale",
) -> None:
  """Randomize actuator effort limits.

  随机化执行机构力矩/输出限幅 ($\tau_{max}$)。

  Args:
    env: The environment. 环境实例。
    env_ids: Environment IDs to randomize. If None, randomizes all. 环境 ID。
    effort_limit_range: (min, max) for effort limit randomization. 输出力矩上下限区间。
    asset_cfg: Asset configuration specifying which entity and actuators. 目标配置。
    distribution: Distribution type ("uniform" or "log_uniform"). 分布类型。
    operation: "scale" multiplies default limits, "abs" sets absolute values. 结合算子。
  """
  asset: Entity = env.scene[asset_cfg.name]

  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.int)

  if isinstance(asset_cfg.actuator_ids, list):
    actuators = [asset.actuators[i] for i in asset_cfg.actuator_ids]
  else:
    actuators = asset.actuators[asset_cfg.actuator_ids]

  if not isinstance(actuators, list):
    actuators = [actuators]

  for actuator in actuators:
    ctrl_ids = actuator.global_ctrl_ids
    num_actuators = len(ctrl_ids)

    dist = resolve_distribution(distribution)
    effort_samples = dist.sample(
      torch.tensor(effort_limit_range[0], device=env.device),
      torch.tensor(effort_limit_range[1], device=env.device),
      (len(env_ids), num_actuators),
      env.device,
    )

    if isinstance(actuator, (BuiltinPositionActuator, XmlPositionActuator)):
      if operation == "scale":
        default_forcerange = env.sim.get_default_field("actuator_forcerange")
        env.sim.model.actuator_forcerange[env_ids[:, None], ctrl_ids, 0] = (
          default_forcerange[ctrl_ids, 0] * effort_samples
        )
        env.sim.model.actuator_forcerange[env_ids[:, None], ctrl_ids, 1] = (
          default_forcerange[ctrl_ids, 1] * effort_samples
        )
      elif operation == "abs":
        env.sim.model.actuator_forcerange[
          env_ids[:, None], ctrl_ids, 0
        ] = -effort_samples
        env.sim.model.actuator_forcerange[env_ids[:, None], ctrl_ids, 1] = (
          effort_samples
        )

    elif isinstance(actuator, IdealPdActuator):
      assert actuator.force_limit is not None
      if operation == "scale":
        assert actuator.default_force_limit is not None
        actuator.set_effort_limit(
          env_ids,
          effort_limit=actuator.default_force_limit[env_ids] * effort_samples,
        )
      elif operation == "abs":
        actuator.set_effort_limit(env_ids, effort_limit=effort_samples)

    else:
      raise TypeError(
        f"effort_limits only supports BuiltinPositionActuator, "
        f"XmlPositionActuator, and IdealPdActuator, "
        f"got {type(actuator).__name__}"
      )


def sync_actuator_delays(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  lag_range: tuple[int, int],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Synchronize delay lags across all delayed actuators.

  多执行机构通信延迟步数同步随机化。
  为每个环境采样单个整数延迟步数，并广播应用到该实体的所有延迟执行器。

  Samples a single lag value per environment and applies it to all delayed
  actuators.

  Args:
    env: The environment. 环境实例。
    env_ids: Environment IDs to set. If None, sets all environments. 环境 ID。
    lag_range: (min_lag, max_lag) range for sampling lag values. 延迟步数采样整数区间。
    asset_cfg: Asset configuration specifying which entity and actuators. 目标配置。
  """
  asset: Entity = env.scene[asset_cfg.name]

  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.long)

  if isinstance(asset_cfg.actuator_ids, list):
    actuators = [asset.actuators[i] for i in asset_cfg.actuator_ids]
  elif isinstance(asset_cfg.actuator_ids, slice):
    actuators = asset.actuators[asset_cfg.actuator_ids]
  else:
    actuators = [asset.actuators[asset_cfg.actuator_ids]]

  delayed_actuators = [a for a in actuators if isinstance(a, DelayedActuator)]

  if not delayed_actuators:
    return

  lags = torch.randint(
    lag_range[0],
    lag_range[1] + 1,
    (len(env_ids),),
    device=env.device,
    dtype=torch.long,
  )

  for actuator in delayed_actuators:
    actuator.set_lags(lags, env_ids)
