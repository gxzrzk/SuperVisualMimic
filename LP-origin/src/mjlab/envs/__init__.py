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

"""Manager-based reinforcement learning environments.

基于管理器架构的强化学习环境模块入口。
导出批量强化学习主环境 (ManagerBasedRlEnv)、主环境配置类 (ManagerBasedRlEnvCfg)
以及向量化观测与单步返回类型注解 (VecEnvObs, VecEnvStepReturn)。
"""

from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv as ManagerBasedRlEnv
from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnvCfg as ManagerBasedRlEnvCfg
from mjlab.envs.types import VecEnvObs as VecEnvObs
from mjlab.envs.types import VecEnvStepReturn as VecEnvStepReturn
