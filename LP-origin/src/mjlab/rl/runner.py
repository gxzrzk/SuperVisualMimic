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

"""On-policy RL runner extending RSL-RL with environment state persistence.

强化学习同策略运行器模块。
继承自 RSL-RL 的 OnPolicyRunner，针对 MuJoCo 批量仿真环境提供强化支持：
1. 检查点状态持久化：在权重文件中同步保存环境的全局步数 (common_step_counter)，确保课程学习状态无缝恢复；
2. 历史模型架构兼容性迁移：自动将旧版本权重键名（actor.*, critic.*, obs_normalizer.*, std）平滑映射为当前版本格式；
3. 稳定的 ONNX 静态计算图导出流水线；
4. 适配 W&B 模型云端上传控制。
"""

import os

import torch
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner

from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper


class MjlabOnPolicyRunner(OnPolicyRunner):
  """Base runner that persists environment state across checkpoints.

  增强型在线强化学习运行器。
  在基础 PPO 训练循环之上扩展了检查点读写、模型版本迁移与 ONNX 导出逻辑。
  """

  env: RslRlVecEnvWrapper

  def __init__(
    self,
    env: VecEnv,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
  ) -> None:
    """Initialize runner and prune None configuration entries.

    初始化运行器并清理空值配置项，避免 MLPModel 收到多余的可选参数。

    Args:
      env: Vectorized environment wrapper. / 向量化环境包装器。
      train_cfg: Training configuration dictionary. / 训练配置字典。
      log_dir: Logging directory path. / 日志保存目录路径。
      device: Device string (e.g. 'cuda:0', 'cpu'). / 计算设备。
    """
    # Strip None-valued optional configs so MLPModel doesn't receive them
    # 清理 None 可选参数防止 MLPModel 初始化参数校验失败
    for key in ("actor", "critic"):
      if key in train_cfg:
        for opt in ("cnn_cfg", "distribution_cfg"):
          if train_cfg[key].get(opt) is None:
            train_cfg[key].pop(opt, None)
    super().__init__(env, train_cfg, log_dir, device)

  def export_policy_to_onnx(
    self, path: str, filename: str = "policy.onnx", verbose: bool = False
  ) -> None:
    """Export policy to ONNX format using legacy export path.

    将训练好的策略模型导出为静态 ONNX 格式。
    显式指定 ``dynamo=False`` 与 ``opset_version=18``，避免 PyTorch>=2.9 中 TorchDynamo 路径
    对动态轴 (dynamic_axes) 的弃用警告。

    Overrides the base implementation to set dynamo=False, avoiding warnings about
    dynamic_axes being deprecated with the new TorchDynamo export path
    (torch>=2.9 default).

    Args:
      path: Output directory path. / 输出目录。
      filename: ONNX output file name. / 输出文件名。
      verbose: Whether to print verbose export logs. / 是否打印详尽导出日志。
    """
    onnx_model = self.alg.get_policy().as_onnx(verbose=verbose)
    onnx_model.to("cpu")
    onnx_model.eval()
    os.makedirs(path, exist_ok=True)
    torch.onnx.export(
      onnx_model,
      onnx_model.get_dummy_inputs(),  # type: ignore[operator]
      os.path.join(path, filename),
      export_params=True,
      opset_version=18,
      verbose=verbose,
      input_names=onnx_model.input_names,  # type: ignore[arg-type]
      output_names=onnx_model.output_names,  # type: ignore[arg-type]
      dynamic_axes={},
      dynamo=False,
    )

  def save(self, path: str, infos=None) -> None:
    """Save checkpoint with environment step counter and optional W&B upload.

    保存模型权重检查点：
    1. 提取仿真环境的 ``common_step_counter`` 存入 infos["env_state"]；
    2. 保存算法权重、当前迭代轮数与元信息；
    3. 若配置开启 ``upload_model``，则将文件上传至 Wandb 云端。

    Extends the base implementation to persist the environment's
    common_step_counter and to respect the ``upload_model`` config flag.

    Args:
      path: Checkpoint destination file path. / 检查点目标保存文件路径。
      infos: Optional logging/state metadata dictionary. / 可选的日志与状态元数据字典。
    """
    env_state = {"common_step_counter": self.env.unwrapped.common_step_counter}
    infos = {**(infos or {}), "env_state": env_state}
    # Inline base OnPolicyRunner.save() to conditionally gate W&B upload
    # 保存权重字典
    saved_dict = self.alg.save()
    saved_dict["iter"] = self.current_learning_iteration
    saved_dict["infos"] = infos
    torch.save(saved_dict, path)
    if self.cfg["upload_model"]:
      self.logger.save_model(path, self.current_learning_iteration)

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    """Load checkpoint with automatic legacy migration and environment step restoration.

    从检查点恢复模型权重：
    1. 自动识别并平滑迁移旧版本检查点权重键名（actor.* -> mlp.*, actor_obs_normalizer.* -> obs_normalizer.*）；
    2. 兼容 rsl-rl 4.x 到 5.x 的动作分布高斯方差键名（std -> distribution.std_param）；
    3. 恢复环境全局步数 ``common_step_counter``，保证课程学习进度不丢失。

    Extends the base implementation to:
    1. Restore common_step_counter to preserve curricula state.
    2. Migrate legacy checkpoints (actor.* -> mlp.*, actor_obs_normalizer.*
      -> obs_normalizer.*) to the current format (rsl-rl>=4.0).

    Args:
      path: Checkpoint file path to load. / 待恢复的检查点文件路径。
      load_cfg: Configuration dictionary for loading. / 权重加载配置字典。
      strict: Whether to strictly enforce state_dict key matching. / 是否严格匹配键名。
      map_location: Device mapping target. / 权重反序列化目标计算设备。

    Returns:
      Checkpoint metadata infos dictionary. / 检查点元数据信息字典。
    """
    loaded_dict = torch.load(path, map_location=map_location, weights_only=False)

    if "model_state_dict" in loaded_dict:
      print(f"Detected legacy checkpoint at {path}. Migrating to new format...")
      model_state_dict = loaded_dict.pop("model_state_dict")
      actor_state_dict = {}
      critic_state_dict = {}

      for key, value in model_state_dict.items():
        # Migrate actor keys / 迁移 Actor 策略网络权重键名
        if key.startswith("actor."):
          new_key = key.replace("actor.", "mlp.", 1)
          actor_state_dict[new_key] = value
        elif key.startswith("actor_obs_normalizer."):
          new_key = key.replace("actor_obs_normalizer.", "obs_normalizer.", 1)
          actor_state_dict[new_key] = value
        elif key in ["std", "log_std"]:
          actor_state_dict[key] = value
        elif key.startswith("raycast_encoder."):
          # Legacy checkpoint stores raycast encoder at top-level;
          # new ActorCriticRaycast model also has it as a direct attribute.
          # 旧检查点将光线投射编码器存放在顶层；新架构也将其作为直接属性保留
          actor_state_dict[key] = value

        # Migrate critic keys / 迁移 Critic 价值网络权重键名
        if key.startswith("critic."):
          new_key = key.replace("critic.", "mlp.", 1)
          critic_state_dict[new_key] = value
        elif key.startswith("critic_obs_normalizer."):
          new_key = key.replace("critic_obs_normalizer.", "obs_normalizer.", 1)
          critic_state_dict[new_key] = value

      loaded_dict["actor_state_dict"] = actor_state_dict
      loaded_dict["critic_state_dict"] = critic_state_dict

    # Migrate rsl-rl 4.x actor keys to 5.x distribution keys
    # 将 rsl-rl 4.x 的高斯分布标准差键名迁移为 5.x 的 distribution.* 命名空间
    actor_sd = loaded_dict.get("actor_state_dict", {})
    if "std" in actor_sd:
      actor_sd["distribution.std_param"] = actor_sd.pop("std")
    if "log_std" in actor_sd:
      actor_sd["distribution.log_std_param"] = actor_sd.pop("log_std")

    load_iteration = self.alg.load(loaded_dict, load_cfg, strict)
    if load_iteration:
      self.current_learning_iteration = loaded_dict["iter"]

    # Restore curriculum environment step counter / 恢复课程学习环境总步数
    infos = loaded_dict["infos"]
    if infos and "env_state" in infos:
      self.env.unwrapped.common_step_counter = infos["env_state"]["common_step_counter"]
    return infos
