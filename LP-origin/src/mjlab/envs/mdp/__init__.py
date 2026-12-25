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

"""Markov Decision Process (MDP) terms and operators.

马尔可夫决策过程 (MDP) 算子模块入口。
汇聚通用强化学习任务中的各管理器功能子项：
- dr: 针对 MuJoCo 模型几何、刚体、材质、执行器等属性的领域随机化函数
- actions: 关节位置/速度及微分逆运动学动作处理项
- events: 启动与重置事件、随机脉冲推力
- metrics: 自定义监控指标计算
- observations: 传感器与本体状态观测算子
- rewards: 任务跟踪奖励与正则化惩罚算子
- terminations: 物理失败与超时终止条件
"""

from . import dr as dr
from .actions import *  # noqa: F403
from .events import *  # noqa: F403
from .metrics import *  # noqa: F403
from .observations import *  # noqa: F403
from .rewards import *  # noqa: F403
from .terminations import *  # noqa: F403
