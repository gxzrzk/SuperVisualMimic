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

"""Reinforcement learning (RL) training interfaces and RSL-RL integration.

强化学习模块入口。
导出与 RSL-RL 库对接的向量化仿真环境包装器 (RslRlVecEnvWrapper)、
策略训练运行器 (MjlabOnPolicyRunner) 以及算法与网络超参数配置类。
"""

from mjlab.rl.config import RslRlBaseRunnerCfg as RslRlBaseRunnerCfg
from mjlab.rl.config import RslRlModelCfg as RslRlModelCfg
from mjlab.rl.config import RslRlOnPolicyRunnerCfg as RslRlOnPolicyRunnerCfg
from mjlab.rl.config import RslRlPpoAlgorithmCfg as RslRlPpoAlgorithmCfg
from mjlab.rl.runner import MjlabOnPolicyRunner as MjlabOnPolicyRunner
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper as RslRlVecEnvWrapper
