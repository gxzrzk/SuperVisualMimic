"""Steering local planner package.
转向局部规划器 (Steering Local Planner) 功能包。

架构说明：
标准的端到端/分层部署架构采用基于循环神经网络 (GRU) 的局部规划器网络，
该网络仅依靠机器人自身的有限感知 (有限距离射线距离感知 + 本体感受) 实时预测对上层全局航向/速度指令的修正量，
学习避障教师 (Planner/Waypoint Teacher) 的避让动作。同时保留平衡网络 (Equilibrium Network) 变体作为研究基准。

Usage / 使用方法:
  # 离线或在线模仿训练局部规划器：
  python -m mjlab.tasks.steering.train_local_planner --mode train \\
    --task Mjlab-StraightApproach-LowSpeed-G1-v6 \\
    --checkpoint /path/to/policy.pt

  # 载入训练好的局部规划器进行避障转向测试：
  python -m mjlab.tasks.steering.train_local_planner --mode test \\
    --task Mjlab-StraightApproach-LowSpeed-G1-v6 \\
    --local_planner_checkpoint /path/to/local_planner.pt
"""

from mjlab.tasks.steering.local_planner_inference import (
  LocalPlannerCommandModifier as LocalPlannerCommandModifier,
)
from mjlab.tasks.steering.local_planner_inference import (
  LocalPlannerInference as LocalPlannerInference,
)
from mjlab.tasks.steering.local_planner_inference import (
  LocalPlannerInferenceCfg as LocalPlannerInferenceCfg,
)
from mjlab.tasks.steering.local_planner_network import (
  EquilibriumLocalPlannerNetwork as EquilibriumLocalPlannerNetwork,
)
from mjlab.tasks.steering.local_planner_network import (
  LocalPlannerNetwork as LocalPlannerNetwork,
)
from mjlab.tasks.steering.local_planner_network import (
  LocalPlannerNetworkCfg as LocalPlannerNetworkCfg,
)
from mjlab.tasks.steering.local_planner_trainer import (
  LocalPlannerObservationBuilder as LocalPlannerObservationBuilder,
)
from mjlab.tasks.steering.local_planner_trainer import (
  LocalPlannerTrainer as LocalPlannerTrainer,
)
from mjlab.tasks.steering.local_planner_trainer import (
  LocalPlannerTrainerCfg as LocalPlannerTrainerCfg,
)

__all__ = [
  # Network
  "LocalPlannerNetworkCfg",
  "LocalPlannerNetwork",
  "EquilibriumLocalPlannerNetwork",
  # Trainer
  "LocalPlannerTrainerCfg",
  "LocalPlannerTrainer",
  "LocalPlannerObservationBuilder",
  # Inference
  "LocalPlannerInferenceCfg",
  "LocalPlannerInference",
  "LocalPlannerCommandModifier",
]
