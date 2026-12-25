"""Compatibility helpers for loading legacy steering checkpoints.
加载历史转向局部规划器模型检查点 (.pt) 的兼容性辅助工具。

背景与设计动机：
项目标准化的转向模块现已重命名为 `local_planner_*` 系列。
然而，先前训练保存的 PyTorch 检查点中通过 pickle 序列化了历史名称 `ren_*`
(Recurrent Equilibrium Network) 下的数据类与网络类型定义。
本模块提供上下文管理器，在调用 `torch.load` 进行反序列化 (unpickling) 期间，
临时向 `sys.modules` 注入轻量伪模块以无缝重定向到现有的全新类定义。
"""

from __future__ import annotations

import contextlib
import importlib
import sys
import types
from pathlib import Path
from typing import Any, Iterator

import torch


def _build_legacy_modules() -> dict[str, types.ModuleType]:
  """Construct dynamic surrogate modules mapping legacy `ren_*` symbols to `local_planner_*`.
  构建动态代理模块字典，将历史 `ren_*` 模块与符号映射至当下的 `local_planner_*` 结构。

  Returns:
    Dictionary mapping legacy module names to mock module instances.
    映射旧模块全限定名至代理模块对象的字典。
  """
  network_mod = importlib.import_module("mjlab.tasks.steering.local_planner_network")
  trainer_mod = importlib.import_module("mjlab.tasks.steering.local_planner_trainer")
  inference_mod = importlib.import_module(
    "mjlab.tasks.steering.local_planner_inference"
  )

  legacy_network = types.ModuleType("mjlab.tasks.steering.ren_network")
  legacy_network.RENNetworkCfg = network_mod.LocalPlannerNetworkCfg
  legacy_network.RENLayer = network_mod.EquilibriumPlannerLayer
  legacy_network.RENNetwork = network_mod.EquilibriumLocalPlannerNetwork
  legacy_network.SimplifiedRENNetwork = network_mod.LocalPlannerNetwork
  legacy_network.RENSteeringCorrector = network_mod.LocalPlannerSteeringCorrector

  legacy_trainer = types.ModuleType("mjlab.tasks.steering.ren_trainer")
  legacy_trainer.G1_REN_JOINT_VEL_INDICES = (
    trainer_mod.G1_LOCAL_PLANNER_JOINT_VEL_INDICES
  )
  legacy_trainer.RENTrainerCfg = trainer_mod.LocalPlannerTrainerCfg
  legacy_trainer.RENObservationBuilder = trainer_mod.LocalPlannerObservationBuilder
  legacy_trainer.RENTrainer = trainer_mod.LocalPlannerTrainer

  legacy_inference = types.ModuleType("mjlab.tasks.steering.ren_inference")
  legacy_inference.RENInferenceCfg = inference_mod.LocalPlannerInferenceCfg
  legacy_inference.RENMetrics = inference_mod.LocalPlannerMetrics
  legacy_inference.RENInference = inference_mod.LocalPlannerInference
  legacy_inference.RENCommandModifier = inference_mod.LocalPlannerCommandModifier

  return {
    legacy_network.__name__: legacy_network,
    legacy_trainer.__name__: legacy_trainer,
    legacy_inference.__name__: legacy_inference,
  }


@contextlib.contextmanager
def legacy_checkpoint_modules() -> Iterator[None]:
  """Context manager that temporarily mounts legacy modules in `sys.modules`.
  上下文管理器：在作用域内临时向 `sys.modules` 挂载历史兼容代理模块，退出时安全还原。

  Yields:
    None.
  """
  legacy_modules = _build_legacy_modules()
  old_modules = {name: sys.modules.get(name) for name in legacy_modules}

  try:
    sys.modules.update(legacy_modules)
    yield
  finally:
    for name, old_module in old_modules.items():
      if old_module is None:
        sys.modules.pop(name, None)
      else:
        sys.modules[name] = old_module


def load_local_planner_checkpoint(
  checkpoint_path: str | Path,
  *,
  map_location: Any,
) -> Any:
  """Load a local planner checkpoint with full backward compatibility for legacy ren_* symbols.
  加载局部规划器检查点，并自动处理旧版本 ren_* 符号的反序列化兼容性。

  Args:
    checkpoint_path: Path to the .pt checkpoint file.
      检查点模型文件路径 (.pt)。
    map_location: Target device or location mapping for torch.load.
      PyTorch 加载目标设备或映射字典 ('cpu', 'cuda:0' 等)。

  Returns:
    The unpickled checkpoint object (typically dict of state_dict and configs).
    反序列化后的检查点对象。
  """
  with legacy_checkpoint_modules():
    return torch.load(checkpoint_path, map_location=map_location, weights_only=False)
