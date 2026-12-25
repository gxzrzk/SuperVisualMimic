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

"""Shared utilities for ONNX policy export across RL tasks.

ONNX 策略模型导出通用工具模块。
提供训练完毕策略网络转换为 ONNX 静态计算图时的元数据提取与注入工具。
将实机部署 (Sim2Real) 必需的硬件与控制参数（关节自然序名称、执行器刚度 $K_p$、
阻尼 $K_d$、默认站立关节角 $q_0$、动作缩放比以及观测/指令切片元数据）直接写入 ONNX 文件的属性表中。
"""

import onnx
import torch

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction


def list_to_csv_str(arr, *, decimals: int = 3, delimiter: str = ",") -> str:
  """Convert list to CSV string with specified decimal precision.

  将列表转换为指定浮点精度的逗号分隔 CSV 格式字符串。

  Args:
    arr: Sequence of numeric values or strings. / 数值或字符串序列。
    decimals: Floating-point precision decimal digits. / 浮点保留小数位数。
    delimiter: Separator string. / 分隔符（默认为逗号）。

  Returns:
    Formatted string. / 格式化后的 CSV 字符串。
  """
  fmt = f"{{:.{decimals}f}}"
  return delimiter.join(
    fmt.format(x)
    if isinstance(x, (int, float))
    else str(x)  # numbers → format, strings → as-is / 数值格式化，字符串保持原样
    for x in arr
  )


def get_base_metadata(
  env: ManagerBasedRlEnv, run_path: str
) -> dict[str, list | str | float]:
  """Get base metadata common to all RL policy exports.

  提取所有强化学习策略导出时通用的核心底层元数据字典。
  包含：
  - 关联的实验运行路径/标识；
  - 按机器人自然关节拓扑排序的关节名称列表；
  - 执行器位置增益刚度 $K_p$（来自 actuator_gainprm）与阻尼 $K_d$（来自 -actuator_biasprm）；
  - 零位/标称默认关节位置 $q_0$；
  - 激活指令名称与 Actor 策略网络所使用的观测输入特征项列表；
  - 关节位置动作缩放比例。

  Args:
    env: The RL environment. / 强化学习环境实例。
    run_path: W&B run path or other identifier. / 实验运行记录路径或唯一标识。

  Returns:
    Dictionary of metadata fields that are common across all tasks.
    跨任务通用的元数据属性字典。
  """
  robot: Entity = env.scene["robot"]
  joint_action = env.action_manager.get_term("joint_pos")
  assert isinstance(joint_action, JointPositionAction)
  # Build mapping from joint name to actuator ID for natural joint order.
  # Each spec actuator controls exactly one joint (via its target field).
  # 建立关节名称到执行器控制 ID 的映射字典，确保索引按自然关节顺序严格对齐：
  joint_name_to_ctrl_id = {}
  for actuator in robot.spec.actuators:
    joint_name = actuator.target.split("/")[-1]
    joint_name_to_ctrl_id[joint_name] = actuator.id
  # Get actuator IDs in natural joint order (same order as robot.joint_names).
  # 获取与 robot.joint_names 完全对齐的执行器索引列表：
  ctrl_ids_natural = [
    joint_name_to_ctrl_id[jname]
    for jname in robot.joint_names  # global joint order / 全局关节拓扑顺序
    if jname in joint_name_to_ctrl_id  # skip non-actuated joints / 忽略非驱动被动关节
  ]
  joint_stiffness = env.sim.mj_model.actuator_gainprm[ctrl_ids_natural, 0]
  joint_damping = -env.sim.mj_model.actuator_biasprm[ctrl_ids_natural, 2]
  return {
    "run_path": run_path,
    "joint_names": list(robot.joint_names),
    "joint_stiffness": joint_stiffness.tolist(),
    "joint_damping": joint_damping.tolist(),
    "default_joint_pos": robot.data.default_joint_pos[0].cpu().tolist(),
    "command_names": list(env.command_manager.active_terms),
    "observation_names": env.observation_manager.active_terms["actor"],
    "action_scale": joint_action._scale[0].cpu().tolist()
    if isinstance(joint_action._scale, torch.Tensor)
    else joint_action._scale,
  }


def attach_metadata_to_onnx(
  onnx_path: str, metadata: dict[str, list | str | float]
) -> None:
  """Attach metadata to an ONNX model file.

  将键值对元数据附加写入到已生成的 ONNX 模型文件中。
  在实机部署（C++ / Python 推理节点）中，底层可直接从 ONNX 中读取该配置，
  实现无需额外传递配置文件的即插即用部署。

  Args:
    onnx_path: Path to the ONNX model file. / ONNX 权重文件路径。
    metadata: Dictionary of metadata key-value pairs to attach. / 待写入的元数据字典。
  """
  model = onnx.load(onnx_path)

  for k, v in metadata.items():
    entry = onnx.StringStringEntryProto()
    entry.key = k
    entry.value = list_to_csv_str(v) if isinstance(v, list) else str(v)
    model.metadata_props.append(entry)

  onnx.save(model, onnx_path)
