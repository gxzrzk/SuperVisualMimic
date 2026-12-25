"""MDP action terms and configurations.

MDP 动作空间项及配置模块 (Action Terms & Configurations)
------------------------------------------------------
提供强化学习智能体与仿真机器人关节、肌腱、位姿交互的多种动作执行器：
1. 关节级控制 (Joint Actions):
   - `JointPositionAction`: 关节目标位置控制 ($q_{target} = a \cdot s + o - \text{bias}$)
   - `JointVelocityAction`: 关节目标速度控制 ($\dot{q}_{target}$)
   - `JointEffortAction`: 关节力矩/推力直接控制 ($\tau_{target}$)
2. 肌腱级控制 (Tendon Actions):
   - `TendonLengthAction`: 驱动肌腱长度控制 ($l_{target}$)
   - `TendonVelocityAction`: 肌腱伸缩速度控制 ($\dot{l}_{target}$)
   - `TendonEffortAction`: 肌腱张力控制 ($f_{target}$)
3. 位姿与末端位姿控制 (Site & Task-space Actions):
   - `SiteEffortAction`: 坐标点 (Site) 作用力/力矩控制
   - `DifferentialIKAction`: 任务空间差分逆运动学 (DLS IK: $(\mathbf{J}^T \mathbf{W}\mathbf{J} + \lambda^2\mathbf{I})\Delta q = \mathbf{J}^T\mathbf{W}\Delta x$)
"""

from mjlab.envs.mdp.actions.actions import JointEffortAction as JointEffortAction
from mjlab.envs.mdp.actions.actions import JointEffortActionCfg as JointEffortActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction as JointPositionAction
from mjlab.envs.mdp.actions.actions import (
  JointPositionActionCfg as JointPositionActionCfg,
)
from mjlab.envs.mdp.actions.actions import JointVelocityAction as JointVelocityAction
from mjlab.envs.mdp.actions.actions import (
  JointVelocityActionCfg as JointVelocityActionCfg,
)
from mjlab.envs.mdp.actions.actions import SiteEffortAction as SiteEffortAction
from mjlab.envs.mdp.actions.actions import SiteEffortActionCfg as SiteEffortActionCfg
from mjlab.envs.mdp.actions.actions import TendonEffortAction as TendonEffortAction
from mjlab.envs.mdp.actions.actions import (
  TendonEffortActionCfg as TendonEffortActionCfg,
)
from mjlab.envs.mdp.actions.actions import TendonLengthAction as TendonLengthAction
from mjlab.envs.mdp.actions.actions import (
  TendonLengthActionCfg as TendonLengthActionCfg,
)
from mjlab.envs.mdp.actions.actions import TendonVelocityAction as TendonVelocityAction
from mjlab.envs.mdp.actions.actions import (
  TendonVelocityActionCfg as TendonVelocityActionCfg,
)
from mjlab.envs.mdp.actions.differential_ik import (
  DifferentialIKAction as DifferentialIKAction,
)
from mjlab.envs.mdp.actions.differential_ik import (
  DifferentialIKActionCfg as DifferentialIKActionCfg,
)
