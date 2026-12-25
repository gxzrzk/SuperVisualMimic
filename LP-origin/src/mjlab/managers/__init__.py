# Copyright (c) 2026, DeepMind Technologies Limited
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Environment managers for modular reinforcement learning simulation.

环境管理器模块入口。
汇聚强化学习环境的核心管理器与配置项，包括：
- ActionManager / ActionTerm: 动作处理与低通滤波/限幅
- CommandManager / CommandTerm: 目标生成与指令重采样
- CurriculumManager / CurriculumTerm: 难度自适应与课程进阶
- EventManager / EventTerm: 领域随机化 (DR)、启动与重置事件
- ManagerBase / ManagerTermBase: 管理器基类与配置契约
- MetricsManager / MetricsTerm: 自定义监控指标收集
- ObservationManager / ObservationGroup: 状态观测构建、历史缓存与噪声添加
- RewardManager / RewardTerm: 奖励函数组装与惩罚项计算
- TerminationManager / TerminationTerm: 超时与失败终止判定
- SceneEntityCfg: 场景实体绑定与切片检索配置
"""

from mjlab.managers.action_manager import ActionManager as ActionManager
from mjlab.managers.action_manager import ActionTerm as ActionTerm
from mjlab.managers.action_manager import ActionTermCfg as ActionTermCfg
from mjlab.managers.command_manager import CommandManager as CommandManager
from mjlab.managers.command_manager import CommandTerm as CommandTerm
from mjlab.managers.command_manager import CommandTermCfg as CommandTermCfg
from mjlab.managers.command_manager import NullCommandManager as NullCommandManager
from mjlab.managers.curriculum_manager import CurriculumManager as CurriculumManager
from mjlab.managers.curriculum_manager import CurriculumTermCfg as CurriculumTermCfg
from mjlab.managers.curriculum_manager import (
  NullCurriculumManager as NullCurriculumManager,
)
from mjlab.managers.event_manager import EventManager as EventManager
from mjlab.managers.event_manager import EventMode as EventMode
from mjlab.managers.event_manager import EventTermCfg as EventTermCfg
from mjlab.managers.manager_base import ManagerBase as ManagerBase
from mjlab.managers.manager_base import ManagerTermBase as ManagerTermBase
from mjlab.managers.manager_base import ManagerTermBaseCfg as ManagerTermBaseCfg
from mjlab.managers.metrics_manager import MetricsManager as MetricsManager
from mjlab.managers.metrics_manager import MetricsTermCfg as MetricsTermCfg
from mjlab.managers.metrics_manager import NullMetricsManager as NullMetricsManager
from mjlab.managers.observation_manager import (
  ObservationGroupCfg as ObservationGroupCfg,
)
from mjlab.managers.observation_manager import ObservationManager as ObservationManager
from mjlab.managers.observation_manager import ObservationTermCfg as ObservationTermCfg
from mjlab.managers.reward_manager import RewardManager as RewardManager
from mjlab.managers.reward_manager import RewardTermCfg as RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg as SceneEntityCfg
from mjlab.managers.termination_manager import TerminationManager as TerminationManager
from mjlab.managers.termination_manager import TerminationTermCfg as TerminationTermCfg
