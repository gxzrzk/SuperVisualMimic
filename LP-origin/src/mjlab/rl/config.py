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

"""RSL-RL configuration dataclasses.

RSL-RL 强化学习训练配置模块。
定义策略/价值神经网络模型结构 (RslRlModelCfg)、PPO 优化算法超参数 (RslRlPpoAlgorithmCfg)
以及在线运行器与日志实验配置 (RslRlBaseRunnerCfg, RslRlOnPolicyRunnerCfg)。
"""

from dataclasses import dataclass, field
from typing import Any, Literal, Tuple


@dataclass
class RslRlModelCfg:
  """Config for a single neural network model (Actor or Critic).

  神经网络模型架构配置类（策略网络 Actor 或价值网络 Critic）。
  支持多层感知机 (MLPModel) 与卷积编码器 (CNNModel)。
  """

  hidden_dims: Tuple[int, ...] = (128, 128, 128)
  """The hidden dimensions of the network. / 隐藏层神经元维度元组。"""

  activation: str = "elu"
  """The activation function. / 激活函数名称 (如 'elu', 'relu', 'tanh')。"""

  obs_normalization: bool = False
  """Whether to normalize the observations. Default is False. / 是否对输入观测进行在线均值方差归一化。"""

  cnn_cfg: dict[str, Any] | None = None
  """CNN encoder config. When set, class_name should be "CNNModel".

  卷积编码器配置字典。设置时 class_name 应为 "CNNModel"。
  Passed to ``rsl_rl.modules.CNN``. Common keys: output_channels,
  kernel_size, stride, padding, activation, global_pool, max_pool.
  """

  distribution_cfg: dict[str, Any] | None = None
  """Distribution config dict passed to rsl_rl. Example::

  动作概率分布配置字典（策略网络专用）。示例：
    {"class_name": "GaussianDistribution",
     "init_std": 1.0, "std_type": "scalar"}

  ``None`` means deterministic output (use for critic). / 为 None 时表示确定性标量输出（用于 Critic 价值评估）。
  """

  class_name: str = "MLPModel"
  """Model class name resolved by RSL-RL (MLPModel or CNNModel). / RSL-RL 模型类名称。"""


@dataclass
class RslRlPpoAlgorithmCfg:
  """Config for the PPO algorithm.

  近端策略优化算法 (Proximal Policy Optimization, PPO) 超参数配置类。
  """

  num_learning_epochs: int = 5
  """The number of learning epochs per update. / 每次更新时在当前采样数据上的优化轮数 (Epochs)。"""

  num_mini_batches: int = 4
  """The number of mini-batches per update. / 每次更新划分的 Mini-batch 批次数。
  mini batch size = num_envs * num_steps / num_mini_batches
  """

  learning_rate: float = 1e-3
  """The learning rate. / 优化器初始学习率。"""

  schedule: Literal["adaptive", "fixed"] = "adaptive"
  """The learning rate schedule. / 学习率自适应调度策略 ('adaptive' 或 'fixed')。"""

  gamma: float = 0.99
  """The discount factor. / 未来回报折扣因子 $\gamma$。"""

  lam: float = 0.95
  """The lambda parameter for Generalized Advantage Estimation (GAE). / 广义优势估计参数 $\lambda$。"""

  entropy_coef: float = 0.005
  """The coefficient for the entropy loss. / 策略熵正则化损失系数（鼓励动作探索）。"""

  desired_kl: float = 0.01
  """The desired KL divergence between the new and old policies. / 新旧策略间期望的目标 KL 散度（用于自适应调整学习率）。"""

  max_grad_norm: float = 1.0
  """The maximum gradient norm for the policy. / 梯度裁剪的最大范数（防止梯度爆炸）。"""

  value_loss_coef: float = 1.0
  """The coefficient for the value loss. / 价值网络均方误差损失权重系数。"""

  use_clipped_value_loss: bool = True
  """Whether to use clipped value loss. / 是否使用截断价值函数损失（类似策略截断以稳定 Critic 训练）。"""

  clip_param: float = 0.2
  """The clipping parameter for the policy. / PPO 策略概率比截断参数 $\epsilon$（如 0.2 对应 $[1-\epsilon, 1+\epsilon]$）。"""

  normalize_advantage_per_mini_batch: bool = False
  """Whether to normalize the advantage per mini-batch. Default is False. If True, the
  advantage is normalized over the mini-batches only. Otherwise, the advantage is
  normalized over the entire collected trajectories.
  是否在每个 mini-batch 内独立归一化优势函数；若为 False 则在整个轨迹收集批次上全局归一化。
  """

  optimizer: Literal["adam", "adamw", "sgd", "rmsprop"] = "adam"
  """The optimizer to use. / 优化器类型。"""

  share_cnn_encoders: bool = False
  """Share CNN encoders between actor and critic. / 是否在 Actor 和 Critic 间共享底层卷积视觉特征提取器。"""

  class_name: str = "PPO"
  """Algorithm class name resolved by RSL-RL. / 算法类名。"""


@dataclass
class RslRlBaseRunnerCfg:
  """Base runner configuration for RSL-RL experiments.

  RSL-RL 实验运行器基础配置类。
  """

  seed: int = 42
  """The seed for the experiment. Default is 42. / 实验全局随机种子。"""

  num_steps_per_env: int = 24
  """The number of steps per environment update. / 每次更新前每个环境采集的轨迹长度（时间步数）。"""

  max_iterations: int = 300
  """The maximum number of iterations. / 训练总迭代轮数。"""

  obs_groups: dict[str, tuple[str, ...]] = field(
    default_factory=lambda: {"actor": ("actor",), "critic": ("critic",)},
  )
  """Mapping of policy roles to observation group names in the environment. / 策略角色到环境观测组名称的映射。"""

  save_interval: int = 50
  """The number of iterations between saves. / 权重检查点保存间隔轮数。"""

  experiment_name: str = "exp1"
  """Directory name used to group runs under ``logs/rsl_rl/{experiment_name}/``.
  实验分组根目录名称。
  """

  run_name: str = ""
  """Optional label appended to the timestamped run directory
  (e.g. ``2025-01-27_14-30-00_{run_name}``). Also becomes the
  display name for the run in wandb.
  追加到带时间戳运行目录后的自定义标签，同时作为 Wandb 的运行显示名称。
  """

  logger: Literal["wandb", "tensorboard"] = "wandb"
  """The logger to use. Default is wandb. / 训练监控日志工具 ('wandb' 或 'tensorboard')。"""

  wandb_project: str = "mjlab"
  """The wandb project name. / Weights & Biases 项目名称。"""

  wandb_tags: Tuple[str, ...] = ()
  """Tags for the wandb run. Default is empty tuple. / 附加给 Wandb 运行的标签元组。"""

  resume: bool = False
  """Whether to resume the experiment. Default is False. / 是否从历史检查点恢复训练。"""

  load_run: str = ".*"
  """The run directory to load. Default is ".*" which means all runs. If regex
  expression, the latest (alphabetical order) matching run will be loaded.
  待加载的运行目录名称或正则表达式；默认匹配字典序最新的记录。
  """

  load_checkpoint: str = "model_.*.pt"
  """The checkpoint file to load. Default is "model_.*.pt" (all). If regex expression,
  the latest (alphabetical order) matching file will be loaded.
  待恢复的模型检查点文件名或正则匹配模式。
  """

  clip_actions: float | None = None
  """The clipping range for action values. If None (default), no clipping is applied.
  动作输出幅值绝对值截断阈值（若为 None 则不施加截断）。
  """

  upload_model: bool = True
  """Whether to upload model files (.pt, .onnx) to W&B on save. Set to
  False to keep metric logging but avoid storage usage. Default is True.
  在保存检查点时是否将模型权重文件 (.pt, .onnx) 上传至 Wandb 云端。
  """


@dataclass
class RslRlOnPolicyRunnerCfg(RslRlBaseRunnerCfg):
  """Configuration for on-policy PPO training runner.

  同策略 (On-Policy) PPO 训练运行器顶层配置类。
  整合策略 Actor、价值 Critic 与 PPO 算法超参数。
  """

  class_name: str = "OnPolicyRunner"
  """The runner class name. Default is OnPolicyRunner. / 运行器类名称。"""

  actor: RslRlModelCfg = field(
    default_factory=lambda: RslRlModelCfg(
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      }
    )
  )
  """The actor configuration. / 策略网络 (Actor) 结构配置。"""

  critic: RslRlModelCfg = field(default_factory=RslRlModelCfg)
  """The critic configuration. / 价值网络 (Critic) 结构配置。"""

  algorithm: RslRlPpoAlgorithmCfg = field(default_factory=RslRlPpoAlgorithmCfg)
  """The algorithm configuration. / PPO 算法超参数配置。"""
