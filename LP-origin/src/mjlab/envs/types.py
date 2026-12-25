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

"""Type definitions for vectorized environments.

向量化强化学习环境类型定义。
包含观测字典类型 (VecEnvObs) 与 step 单步返回五元组类型 (VecEnvStepReturn)。
"""

from typing import Dict

import torch

# Vectorized observation type: maps group names to tensors or nested sub-dictionaries
# 向量化环境观测类型：映射组名称至张量或嵌套张量子字典
VecEnvObs = Dict[str, torch.Tensor | Dict[str, torch.Tensor]]

# Step return signature: (observations, rewards, terminated, truncated, extras)
# 环境 step 推进返回五元组：(观测字典, 标量奖励, 失败终止掩码, 超时截断掩码, 诊断附加字典)
VecEnvStepReturn = tuple[VecEnvObs, torch.Tensor, torch.Tensor, torch.Tensor, dict]
