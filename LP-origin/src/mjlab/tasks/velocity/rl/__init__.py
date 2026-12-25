"""Reinforcement learning algorithms and runners for velocity tasks.

速度控制任务的强化学习网络架构与训练运行器包。
导出面向光线投射多模态感知的 Actor-Critic 网络结构及定制化 On-Policy PPO 运行器。
"""

from mjlab.tasks.velocity.rl.actor_critic_raycast import (
  ActorCriticRaycast as ActorCriticRaycast,
)
from mjlab.tasks.velocity.rl.actor_critic_raycast import (
  RaycastFrameEncoder as RaycastFrameEncoder,
)
from mjlab.tasks.velocity.rl.actor_critic_raycast import (
  StackedRaycastEncoder as StackedRaycastEncoder,
)
from mjlab.tasks.velocity.rl.runner import (
  VelocityOnPolicyRunner as VelocityOnPolicyRunner,
)
from mjlab.tasks.velocity.rl.runner_raycast import (
  VelocityRaycastOnPolicyRunner as VelocityRaycastOnPolicyRunner,
)

__all__ = [
  "ActorCriticRaycast",
  "RaycastFrameEncoder",
  "StackedRaycastEncoder",
  "VelocityOnPolicyRunner",
  "VelocityRaycastOnPolicyRunner",
]
