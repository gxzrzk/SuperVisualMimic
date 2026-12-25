"""RL configuration for Unitree G1 velocity task with multi-direction circular raycast.

基于多方向环形光线投射（Raycast）感知的 Unitree G1 机器人速度控制任务强化学习配置。
包含感知网络架构（CNN特征提取器）、PPO优化超参数、非对称Actor-Critic观测分组定义。
"""

from dataclasses import dataclass

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


@dataclass
class RslRlRaycastModelCfg(RslRlModelCfg):
  """Config for a model with raycast temporal encoding.

  带有光线投射时空编码器的策略/价值网络模型配置类。
  继承自基础 RslRlModelCfg，扩展支持 2D/3D 距离点阵的时序特征编码。
  """

  # Implementation class path / 实现类的完整模块导入路径
  class_name: str = "mjlab.tasks.velocity.rl:ActorCriticRaycast"
  # Target raycast observation group names / 目标光线投射观测组名称（单组字符串或多组元组）
  raycast_obs_name: str | tuple[str, ...] = "raycast"
  # Length of temporal observation history / 历史帧滑窗长度
  raycast_history_length: int = 3
  # Spatial dimensions of the raycast grid (height x width) / 投射线栅格二维尺寸 (高度点数, 水平角度点数)
  raycast_grid_size: tuple[int, int] = (8, 8)
  # Flattened feature dimension per temporal frame / 每一帧经卷积/线性投射后的输出特征维度
  raycast_frame_output_dim: int = 32
  # Number of output channels for the 2D convolution / 二维卷积层输出通道数
  raycast_conv_out_channels: int = 16
  # Convolution kernel size / 卷积核大小
  raycast_conv_kernel_size: int = 2
  # Final latent embedding dimension output to MLP trunk / 融合时序后送入策略主干MLP的潜空间表征维度
  raycast_latent_dim: int = 32
  # Whether actor and critic share the perception encoder / Actor 与 Critic 是否共享感知特征提取器权重
  share_raycast_encoder: bool = True


def unitree_g1_ppo_raycast_h1_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration with multi-direction single-frame raycast.

  创建基于多方向单帧光线投射感知的 PPO 训练器配置。

  This configuration uses three raycast sensors (front, left, right) to provide
  wider field-of-view obstacle detection. The critic uses height scan for
  privileged terrain information during training.

  设计架构特点：
  1. 多方向感知：利用三组光线投射传感器（正前方 front、左侧 left、右侧 right），
     组合覆盖宽广视场角（FOV），有效识别侧向切入与弯道内侧障碍物。
  2. 非对称 Actor-Critic (Asymmetric Actor-Critic)：
     - Actor（实机可部署）：仅接收本体感觉（actor）与三向光线测距（raycast, raycast_left, raycast_right）。
     - Critic（特权评估）：接收全局特权信息（包含地面精确高度扫描 height scan、真实接触状态等）。
  3. 自适应学习率 (Adaptive Learning Rate)：基于期望 KL 散度（desired_kl = 0.01）动态调节学习率步长。
  """
  # Raycast visual encoder sub-configuration / 光线投射感知编码器参数子字典
  _raycast_cfg: dict = dict(
    # Tri-directional raycast observation keys / 前、左、右三路测距观测键
    raycast_obs_name=("raycast", "raycast_left", "raycast_right"),
    # Single frame observation (memory handled by recurrent/proprioceptive state) / 单帧输入（不保留历史帧堆叠）
    raycast_history_length=1,
    # 8x8 angular-elevation scan grid / 8x8 俯仰-偏航测距阵列
    raycast_grid_size=(8, 8),
    # 32-dim frame representation / 单帧投射特征维度
    raycast_frame_output_dim=32,
    # 16-channel convolution / 16 通道特征抽取
    raycast_conv_out_channels=16,
    # 1x1 point-wise convolution for cross-channel projection / 1x1 逐点卷积（用于通道间融合）
    raycast_conv_kernel_size=1,
    # Latent dimension concatenated with proprioception / 最终 32 维隐层表征向量
    raycast_latent_dim=32,
    # Separate encoder weights for actor / 独立编码器权重，避免策略与价值梯度的表征干扰
    share_raycast_encoder=False,
  )
  return RslRlOnPolicyRunnerCfg(
    # Observation group routing for Actor-Critic / 观测组分流路由配置
    obs_groups={
      # Actor sees proprioception and exteroceptive raycast beams / Actor 观测本体状态与三向光线测距
      "actor": ("actor", "raycast", "raycast_left", "raycast_right"),
      # Critic sees privileged observations (e.g. ground truth heightfield, uncorrupted states) / Critic 观测全量特权信息
      "critic": ("critic",),
    },
    actor=RslRlRaycastModelCfg(
      # MLP trunk dimensions / 策略网络主干多层感知机隐层维度: 512 -> 256 -> 128
      hidden_dims=(512, 256, 128),
      # Activation function / 激活函数: ELU
      activation="elu",
      # Online running mean/variance normalization / 在线运行均值-方差观测归一化
      obs_normalization=True,
      # Gaussian action distribution / 高斯动作分布
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,     # Initial exploration standard deviation / 初始探索标准差
        "std_type": "scalar", # Shared scalar std across all action dimensions / 跨动作维度共享标量标准差
      },
      **_raycast_cfg,
    ),
    critic=RslRlModelCfg(
      # Critic value MLP trunk / 价值网络主干多层感知机隐层维度: 512 -> 256 -> 128
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,         # Value loss weighting coefficient / 价值损失加权系数 c_1 = 1.0
      use_clipped_value_loss=True, # PPO value function clipping / 启用价值函数截断，防止价值网络剧烈更新
      clip_param=0.2,              # PPO policy surrogate clip epsilon / 策略概率比截断参数 \epsilon = 0.2
      entropy_coef=0.01,           # Action entropy regularization / 动作熵正则化系数 c_2 = 0.01
      num_learning_epochs=5,       # PPO update epochs per rollout / 每次采样迭代的梯度更新轮数
      num_mini_batches=4,          # Mini-batches per epoch / 每轮梯度更新划分的 Mini-Batch 数量
      learning_rate=1.0e-3,        # Initial Adam learning rate / 初始学习率 \alpha = 10^{-3}
      schedule="adaptive",         # Adaptive LR based on KL divergence / 基于 KL 散度的自适应学习率调整策略
      gamma=0.99,                  # MDP discount factor / 强化学习折扣因子 \gamma = 0.99
      lam=0.95,                    # GAE lambda parameter / 广义优势估计参数 \lambda = 0.95
      desired_kl=0.01,             # Target KL divergence threshold / 目标 KL 散度阈值 d_{targ} = 0.01
      max_grad_norm=1.0,           # Maximum gradient norm for clipping / 梯度裁剪最大范数阈值
    ),
    experiment_name="g1_velocity_raycast_h1", # Experiment run identifier / 实验名称标识符
    save_interval=50,                        # Model checkpoint saving frequency (iterations) / 检查点保存间隔（每50次迭代）
    num_steps_per_env=24,                    # Rollout horizon per environment per iteration / 每个环境单次采样的时域步长 (Horizon T = 24)
    max_iterations=7_500,                    # Maximum total training iterations / 最大总训练迭代次数
  )
