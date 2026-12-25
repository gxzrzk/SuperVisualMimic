"""Steering local planner network implementations.
转向局部规划器神经网络架构实现。

本模块包含两大类局部路径与航向规划模型：
1. 核心工业部署模型 `LocalPlannerNetwork`：基于门控循环单元 (GRUCell) 与 2D 卷积网格编码器的时序循环规划器，
   通过行为克隆 (Behavior Cloning) 从全局规划器教师轨迹中学习局部避障修正量：
   - 输出项 1: $\Delta\psi \in [-\Delta\psi_{\max}, \Delta\psi_{\max}]$（航向偏航角修正量）
   - 输出项 2: $\hat{v}_{\text{lin}} \in [-\hat{v}_{\max}, \hat{v}_{\max}]$（预测当前前向线速度，用于辅助航位推算 Dead Reckoning）
2. 实验性平衡网络变体 `EquilibriumLocalPlannerNetwork`：基于反对称+负对角线隐式平衡定点迭代 (Implicit Fixed-Point)
   的收缩动力学 (Contraction Dynamics) 结构。
3. 2D 卷积特征提取器 `RaycastCNNEncoder`：将 8x8 射线测距深度矩阵压缩为紧凑的低维潜空间特征。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class RaycastCNNEncoder(nn.Module):
  """CNN encoder for a single frame of raycast distances.
  单帧射线检测距离网格的 2D 卷积特征编码器。

  架构设计：
  与速度避障任务中的 RaycastFrameEncoder 保持一致：
  输入 [B, 1, 8, 8] -> Conv2d(1, output_dim, kernel=3, stride=2, padding=1) -> 激活函数 -> 自适应全局平均池化 (GAP)
  输出特征张量维度为 [B, output_dim] (默认 32 维)。

  For 8x8 input / 8x8 测距网格流转过程:
    Conv2d: [B, 1, 8, 8] -> [B, C, 4, 4]
    GAP:    [B, C, 4, 4] -> [B, C]
  """

  def __init__(
    self,
    input_dim: int = 64,
    output_dim: int = 32,
    activation: str = "elu",
    grid_size: tuple[int, int] = (8, 8),
  ):
    """Initialize raycast CNN encoder.
    初始化射线卷积编码器。

    Args:
      input_dim: Total raycast values (8 * 8 = 64).
        展平后的射线测距数值总维度 (8 * 8 = 64)。
      output_dim: Channel dimension of the output latent representation.
        输出潜向量的通道特征维度 (默认 32)。
      activation: Non-linear activation name ('elu', 'relu', 'tanh', etc.).
        非线性激活函数名称。
      grid_size: 2D spatial layout (height, width) of the raycast grid.
        射线测距在二维传感器网格上的空间尺寸 (高度, 宽度)。
    """
    super().__init__()
    self.input_dim = input_dim
    self.output_dim = output_dim
    self.grid_height, self.grid_width = grid_size

    expected_dim = self.grid_height * self.grid_width
    if input_dim != expected_dim:
      raise ValueError(
        f"Input dim {input_dim} doesn't match grid {grid_size} = {expected_dim}"
      )

    act = {
      "elu": nn.ELU(),
      "relu": nn.ReLU(),
      "tanh": nn.Tanh(),
      "leaky_relu": nn.LeakyReLU(),
      "gelu": nn.GELU(),
    }[activation]

    self.conv = nn.Conv2d(
      in_channels=1,
      out_channels=output_dim,
      kernel_size=3,
      stride=2,
      padding=1,
    )
    self.act = act
    self.gap = nn.AdaptiveAvgPool2d(1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Encode raycast distances into a compact latent vector.
    将展平的射线距离编码为低维几何特征潜向量。

    Args:
      x: Raycast distances [B, input_dim] (flattened 8x8 grid).
        输入的展平射线距离张量 [B, 64]。

    Returns:
      Encoded features [B, output_dim].
      编码后的潜特征张量 [B, output_dim]。
    """
    B = x.shape[0]
    x = x.view(B, 1, self.grid_height, self.grid_width)
    x = self.act(self.conv(x))
    x = self.gap(x).view(B, -1)
    return x


@dataclass
class LocalPlannerNetworkCfg:
  """Configuration for steering local planner networks.
  转向局部规划器网络结构与超参数配置类。
  """

  # Input dimensions / 输入特征维度配置
  base_heading_dim: int = 2
  """Dimension of robot heading from IMU quaternion: [cos_yaw, sin_yaw].
  Provides drift-free absolute orientation to the network. The 2D
  trigonometric encoding avoids ±π wrapping discontinuities.
  来自 IMU 四元数的基座偏航角三角函数编码 [cos_yaw, sin_yaw] (2 维)。
  为网络提供无积分漂移的绝对朝向，并消除 ±π 周期截断间断点。
  """

  odom_vel_dim: int = 0
  """Dimension of odometry body-frame velocity input.
  0 = legacy (no odometry, use joint_vel for implicit velocity estimation).
  2 = odometry mode (vx, vy from odometry; typically joint_vel_dim=0).
  机体坐标系下的里程计速度输入维度：0 表示无里程计 (由关节速度隐式估计)，2 表示里程计速度 [vx, vy]。
  """

  joint_vel_dim: int = 23
  """Dimension of joint velocities from motor encoders (23 for G1).
  Includes legs (12) + waist (3) + both upper arms (4+4).
  Set to 0 in odometry mode when joint velocities are not needed.
  来自电机编码器的关节角速度输入维度 (Unitree G1 包含腿部 12 + 腰部 3 + 双臂 8 = 23 自由度)。
  """

  raycast_dim: int = 64
  """Dimension of a single raycast observation (8x8 grid = 64).
  单组射线检测观测维度 (8x8 空间点阵 = 64)。
  """

  num_raycast_groups: int = 1
  """Number of raycast observation groups.
  1 for single forward camera (n1), 3 for forward+left+right (n3).
  Each group is encoded independently through the same shared CNN,
  and the resulting latent vectors are concatenated.
  射线观测组数量：1 为单目正向 (n1)，3 为前向+左向+右向三目全景组合 (n3)。
  """

  goal_direction_dim: int = 4
  """Dimension of goal direction vector in body frame:
  [dx_scaled, dy_scaled, cos_bearing, sin_bearing].
  - dx/dy_scaled: body-frame goal displacement / 10 (distance info)
  - cos/sin_bearing: unit direction to goal (pure bearing info)
  This 4D representation provides a stronger directional signal than
  the original 1D scalar bearing, crucial for goal-seeking in open space.
  机体坐标系下的目标方向 4 维特征向量：
  [dx/10, dy/10, cos(theta), sin(theta)]，同时编码空间距离尺度与单位朝向。
  """

  # Legacy equilibrium-network parameters / 平衡网络隐式状态配置
  state_dim: int = 48
  """Dimension of the internal recurrent state (hidden state).
  48D gives enough capacity to remember avoidance/goal-seeking mode.
  循环内部隐状态维度 (默认 48 维，用于记忆避障和目标导航模式)。
  """

  hidden_dims: tuple[int, ...] = (96, 64)
  """Hidden layer dimensions for input/output MLPs.
  First dim (96) is the input projection; second (64) is the output hidden.
  输入映射与输出解码 MLP 的隐藏层维度序列。
  """

  contraction_rate: float = 0.9
  """Contraction rate for equilibrium constraint (0 < rate < 1).
  Smaller values = stronger contraction = more stable but less expressive.
  平衡网络动力学收缩率 (谱范数上界约束，越小越稳定但表达能力收紧)。
  """

  equilibrium_iterations: int = 10
  """Number of iterations for implicit equilibrium computation.
  隐式定点迭代最大更新步数。
  """

  equilibrium_tolerance: float = 1e-4
  """Tolerance for equilibrium convergence.
  定点收敛残差阈值。
  """

  # Output configuration / 输出控制项与物理限幅配置
  output_dim: int = 2
  """Output dimension: [delta_yaw, pred_lin_vel].
  网络输出总维度：[偏航角修正量 delta_yaw, 预测线速度 pred_lin_vel]。
  """

  max_yaw_correction: float = 1.7453
  """Maximum delta yaw output (rad). Output is clipped to [-max, max].
  1.7453 rad ≈ 100° allows aggressive high-speed avoidance turns.
  最大偏航修正角度 (弧度)：1.7453 rad 对应约 100°，支持大角度激进避障急转弯。
  """

  max_vel_pred: float = 2.0
  """Maximum predicted linear velocity (m/s).
  前向预测线速度的物理饱和限幅 (m/s)。
  """

  # Hidden state decay (clearance-based) / 基于视场净空的隐状态遗忘参数
  raycast_max_distance: float = 4.0
  """Max raycast sensor distance (m). Observations are normalised to [0, 1].
  射线传感器最大量程距离 (4.0 米)。
  """

  hidden_decay_threshold: float = 3.0
  """Raycast clearance (m) below which hidden state is fully preserved.
  Above this threshold, the hidden state decays toward zero.
  净空阈值 (米)：当障碍物测距大于此阈值时，隐状态朝零衰减，冲刷陈旧避障记忆。
  """

  hidden_decay_scale: float = 3.0
  """Sigmoid steepness for decay transition.
  平滑衰减 Sigmoid 曲线的陡峭度系数。
  """

  hidden_decay_min: float = 0.9
  """Minimum decay factor in open space. 0.9 means 10% decay per step.
  开阔空间中的最小单步保持因子 (0.9 意味着每步衰减 10%)。
  """

  hidden_decay_quantile: float = 0.5
  """Quantile (0–1) of all raycast distances used for clearance estimate.
  Using the median (0.5) is robust to ground-hitting rays.
  用于估计环境净空的分位数 (中位数 0.5 能有效过滤打到地面的俯视射线)。
  """

  output_smoothing: float = 0.3
  """Exponential smoothing factor for output (0 = no smoothing, 1 = max smoothing).
  指令输出的一阶指数平滑滤波系数。
  """

  # Raycast CNN encoder configuration / 射线 CNN 编码器开关
  use_raycast_cnn: bool = True
  """Use CNN encoder for raycast observations instead of raw flattened input.
  是否采用 2D 卷积网格编码器提取局部空间几何特征。
  """

  raycast_grid_size: tuple[int, int] = (8, 8)
  """Raycast grid dimensions (height, width) for CNN reshape.
  卷积输入网格维度 (高, 宽)。
  """

  raycast_cnn_output_dim: int = 32
  """Output dimension of the per-frame CNN encoder.
  单帧射线卷积提取后的通道特征潜向量维度 (32)。
  """

  raycast_cnn_activation: str = "elu"
  """Activation function used inside the CNN encoder.
  CNN 卷积层内部非线性激活函数。
  """

  use_independent_raycast_cnn: bool = False
  """Use independent CNN encoders for each raycast group instead of sharing.
  是否为多组射线 (前/左/右) 分别维护独立的 CNN 权重而非权重共享。
  """

  # Activation and initialization / 全局激活与参数初始化
  activation: str = "tanh"
  """Activation function: 'tanh', 'relu', 'elu'.
  主干网络隐藏层激活函数。
  """

  init_scale: float = 0.1
  """Scale for weight initialization.
  权重正交初始化增益缩放尺度。
  """


class EquilibriumPlannerLayer(nn.Module):
  """Legacy equilibrium recurrent layer.
  遗留的隐式平衡循环神经网络层。

  Implements an implicit fixed-point update with contracting dynamics.
  实现基于收缩动力学 (Contracting Dynamics) 的隐式定点迭代更新机制。

  The layer computes: h = σ(W_h @ h + W_x @ x + b)
  subject to the equilibrium constraint that makes the dynamics contracting.
  该层求解非线性不动点方程：h = tanh(W_h @ h + W_x @ x + b)
  通过对权重矩阵 W_h 进行反对称+负对角线参数化，确保其谱半径严格小于 1，
  从而保证根据 Banach 不动点定理，迭代序列必全局指数收敛到唯一平衡态。

  This is achieved by parameterizing W_h such that its spectral radius < 1:
  W_h = (W_skew - W_skew^T) + diag(gamma * tanh(W_diag)), 其中 gamma 为收缩率。
  """

  def __init__(
    self,
    state_dim: int,
    input_dim: int,
    contraction_rate: float = 0.9,
    equilibrium_iterations: int = 10,
    equilibrium_tolerance: float = 1e-4,
  ):
    """Initialize equilibrium recurrent layer.
    初始化隐式平衡循环层。

    Args:
      state_dim: Dimension of recurrent equilibrium state.
        循环隐状态向量维度。
      input_dim: Dimension of projected input features.
        投影后的输入特征维度。
      contraction_rate: Strict upper bound on spectral radius (0 < rate < 1).
        谱半径严格上界收缩率 (0 < rate < 1)。
      equilibrium_iterations: Maximum fixed-point iteration steps.
        不动点迭代最大步数。
      equilibrium_tolerance: Residual norm stopping threshold.
        收敛残差范数容差。
    """
    super().__init__()
    self.state_dim = state_dim
    self.input_dim = input_dim
    self.contraction_rate = contraction_rate
    self.equilibrium_iterations = equilibrium_iterations
    self.equilibrium_tolerance = equilibrium_tolerance

    # State transition weights (parameterized for contraction)
    # 状态转移权重 (反对称分量 + 负定对角线分量参数化，确保收缩稳定性)
    self.W_skew = nn.Parameter(torch.zeros(state_dim, state_dim))
    self.W_diag = nn.Parameter(torch.ones(state_dim) * -0.5)

    # Input projection
    # 输入线性映射层
    self.W_x = nn.Linear(input_dim, state_dim)

    # Bias
    # 隐状态偏置向量
    self.bias = nn.Parameter(torch.zeros(state_dim))

    # Initialize
    self._init_weights()

  def _init_weights(self) -> None:
    """Initialize weights for stability.
    为保证收缩稳定性进行特定的权重正交与均匀初始化。
    """
    nn.init.orthogonal_(self.W_skew, gain=0.1)
    nn.init.uniform_(self.W_diag, -0.8, -0.2)
    nn.init.orthogonal_(self.W_x.weight, gain=0.5)
    nn.init.zeros_(self.W_x.bias)

  def _get_stable_W_h(self) -> torch.Tensor:
    """Construct stable state transition matrix.
    构建谱半径严格小于收缩率的负定/反对称组合状态转移矩阵。

    Uses skew-symmetric + negative diagonal parameterization to ensure
    the eigenvalues have negative real parts, guaranteeing contraction.

    Returns:
      State transition matrix with spectral radius < contraction_rate.
      满足收缩约束的状态转移矩阵 W_h。
    """
    # Skew-symmetric part (eigenvalues are purely imaginary).
    # 反对称部分 (特征值为纯虚数，不放大也不衰减能量)。
    W_skew = self.W_skew - self.W_skew.t()

    # Negative diagonal ensures stability (eigenvalues have strictly negative real parts).
    # 负对角线提供耗散能量阻尼，确保特征值实部严格为负。
    W_diag = torch.diag(self.contraction_rate * torch.tanh(self.W_diag))

    # Combined matrix.
    # 组合状态转移矩阵。
    W_h = W_skew + W_diag

    return W_h

  def forward(
    self,
    x: torch.Tensor,
    h_prev: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Forward pass through the equilibrium layer via fixed-point iterations.
    通过不动点隐式迭代执行平衡层的前向计算。

    Args:
      x: Input tensor [B, input_dim].
        输入特征张量 [B, input_dim]。
      h_prev: Previous hidden state [B, state_dim], or None for initial zeros.
        上一时刻的隐状态 [B, state_dim]，若为 None 则全零初始化。

    Returns:
      New converged hidden state [B, state_dim].
      迭代收敛后的新隐状态 [B, state_dim]。
    """
    B = x.shape[0]
    device = x.device

    # Initialize hidden state if not provided.
    if h_prev is None:
      h_prev = torch.zeros(B, self.state_dim, device=device)

    # Get stable transition matrix.
    W_h = self._get_stable_W_h()

    # Input contribution.
    x_proj = self.W_x(x)

    # Implicit equilibrium iteration:
    # h = tanh(W_h @ h + W_x @ x + bias)
    # 隐式定点阻尼迭代更新循环。
    h = h_prev
    h_new = h_prev  # Initialize h_new
    for _ in range(self.equilibrium_iterations):
      h_new = torch.tanh(F.linear(h, W_h) + x_proj + self.bias)

      # Check convergence.
      # 残差范数判定收敛。
      if torch.norm(h_new - h) < self.equilibrium_tolerance:
        break

      # Mix with previous for numerical stability (Damped Krasnoselskii-Mann iteration).
      # 阻尼混合步以提升数值稳定性。
      h = 0.5 * h_new + 0.5 * h

    return h_new


class EquilibriumLocalPlannerNetwork(nn.Module):
  """Legacy equilibrium local planner network.
  遗留的基于收缩平衡动力学的局部导航规划器。

  This network serves as a local navigation planner based on:
  - Current yaw rate (1D) or 2D heading [cos, sin]
  - Joint velocities from motor encoders (23D)
  - Raycast observations (64D or 3x32D CNN features)
  - Goal direction vector (4D body-frame displacement & bearing)

  Outputs a 2D vector:
  - delta_yaw (1D): heading control command for Actor
  - pred_lin_vel (1D): predicted current linear velocity (for external DR)

  Architecture / 拓扑网络结构:
    Input MLP -> Equilibrium Contracting Layer -> Output MLP -> [delta_yaw, pred_lin_vel]
  """

  def __init__(self, cfg: LocalPlannerNetworkCfg):
    super().__init__()
    self.cfg = cfg

    # --- Raycast CNN encoder (optional) ---
    # 可选配置的射线网格 2D 卷积特征提取器
    if cfg.use_raycast_cnn:
      if cfg.use_independent_raycast_cnn and cfg.num_raycast_groups > 1:
        # Independent CNN for each raycast group (front/left/right)
        # 为每组独立相机射线维护专有 CNN 编码器
        self.raycast_cnn = None
        self.raycast_cnns = nn.ModuleList(
          [
            RaycastCNNEncoder(
              input_dim=cfg.raycast_dim,
              output_dim=cfg.raycast_cnn_output_dim,
              activation=cfg.raycast_cnn_activation,
              grid_size=cfg.raycast_grid_size,
            )
            for _ in range(cfg.num_raycast_groups)
          ]
        )
      else:
        # Shared CNN across all groups (legacy)
        # 共享同一个 CNN 编码器权重
        self.raycast_cnn = RaycastCNNEncoder(
          input_dim=cfg.raycast_dim,
          output_dim=cfg.raycast_cnn_output_dim,
          activation=cfg.raycast_cnn_activation,
          grid_size=cfg.raycast_grid_size,
        )
        self.raycast_cnns = None
      raycast_feature_dim = cfg.raycast_cnn_output_dim * cfg.num_raycast_groups
    else:
      self.raycast_cnn = None
      self.raycast_cnns = None
      raycast_feature_dim = cfg.raycast_dim * cfg.num_raycast_groups

    # Total raw raycast dimension in the observation tensor
    self._total_raw_raycast_dim = cfg.raycast_dim * cfg.num_raycast_groups

    # Offset to the start of raycast in the raw observation tensor
    self._raycast_obs_offset = (
      cfg.base_heading_dim + cfg.odom_vel_dim + cfg.joint_vel_dim
    )

    # Calculate total input dimension
    self.input_dim = (
      cfg.base_heading_dim
      + cfg.odom_vel_dim
      + cfg.joint_vel_dim
      + raycast_feature_dim
      + cfg.goal_direction_dim
    )

    # Input encoder MLP
    input_layers = []
    prev_dim = self.input_dim
    activation = self._get_activation(cfg.activation)

    for hidden_dim in cfg.hidden_dims:
      input_layers.append(nn.Linear(prev_dim, hidden_dim))
      input_layers.append(nn.LayerNorm(hidden_dim))
      input_layers.append(activation)
      prev_dim = hidden_dim

    self.input_encoder = nn.Sequential(*input_layers)

    # Equilibrium layer with contraction-style dynamics.
    self.equilibrium_layer = EquilibriumPlannerLayer(
      state_dim=cfg.state_dim,
      input_dim=prev_dim,
      contraction_rate=cfg.contraction_rate,
      equilibrium_iterations=cfg.equilibrium_iterations,
      equilibrium_tolerance=cfg.equilibrium_tolerance,
    )

    # Output decoder MLP
    output_layers = []
    prev_dim = cfg.state_dim
    for hidden_dim in reversed(cfg.hidden_dims):
      output_layers.append(nn.Linear(prev_dim, hidden_dim))
      output_layers.append(nn.LayerNorm(hidden_dim))
      output_layers.append(activation)
      prev_dim = hidden_dim

    # Final output layer: [delta_yaw, pred_lin_vel]
    output_layers.append(nn.Linear(prev_dim, cfg.output_dim))
    # No activation here - per-dimension scaling applied in forward()

    self.output_decoder = nn.Sequential(*output_layers)

    # Output smoothing state
    self._prev_output: torch.Tensor | None = None

    # Initialize weights
    self._init_weights()

  def _get_activation(self, name: str) -> nn.Module:
    """Get activation function by name."""
    activations = {
      "relu": nn.ReLU(),
      "tanh": nn.Tanh(),
      "elu": nn.ELU(),
      "leaky_relu": nn.LeakyReLU(),
      "gelu": nn.GELU(),
    }
    if name not in activations:
      raise ValueError(
        f"Unknown activation: {name}. Choose from {list(activations.keys())}"
      )
    return activations[name]

  def _init_weights(self) -> None:
    """Initialize network weights."""
    for m in self.modules():
      if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=self.cfg.init_scale)
        if m.bias is not None:
          nn.init.zeros_(m.bias)

  def forward(
    self,
    obs: torch.Tensor,
    hidden_state: torch.Tensor | None = None,
    return_hidden: bool = False,
  ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Forward pass through equilibrium local planner network.
    执行平衡局部规划网络的前向计算。

    Args:
      obs: Input observation tensor of shape [B, input_dim] where:
        - obs[:, 0:2]:  base_heading [cos_yaw, sin_yaw] (from IMU quat)
        - obs[:, 2:25]: joint_vel (23 joint velocities from encoders)
        - obs[:, 25:89]: raycast (8x8 = 64 values)
        - obs[:, 89:93]: goal_direction (4D body-frame goal vector)
          [dx_scaled, dy_scaled, cos_bearing, sin_bearing]
        输入的完整观测拼接张量 [B, input_dim]。

      hidden_state: Previous recurrent hidden state [B, state_dim], or None.
        上一时刻的循环隐状态 [B, state_dim]，若为 None 则为全零。

      return_hidden: If True, also return the new hidden state.
        若为 True 则额外返回定点迭代后的新隐状态。

    Returns:
      If return_hidden=False:
        Output tensor [B, 2]: [delta_yaw, pred_lin_vel]
      If return_hidden=True:
        Tuple of (output [B, 2], new_hidden_state)
    """
    # --- Extract and encode raycast group(s) through CNN ---
    # 提取多组射线测距并通过 2D 卷积网格编码器提取局部空间特征
    if self.raycast_cnn is not None or self.raycast_cnns is not None:
      ray_s = self._raycast_obs_offset
      ray_e = ray_s + self._total_raw_raycast_dim
      pre_ray = obs[:, :ray_s]  # heading [+ odom_vel] [+ joint_vel]
      post_ray = obs[:, ray_e:]  # goal_direction
      latents = []
      for g in range(self.cfg.num_raycast_groups):
        g_s = ray_s + g * self.cfg.raycast_dim
        g_e = g_s + self.cfg.raycast_dim
        if self.raycast_cnns is not None:
          latents.append(self.raycast_cnns[g](obs[:, g_s:g_e]))
        else:
          assert self.raycast_cnn is not None
          latents.append(self.raycast_cnn(obs[:, g_s:g_e]))
      obs_encoded = torch.cat([pre_ray, *latents, post_ray], dim=-1)
    else:
      obs_encoded = obs

    # Encode input projection.
    encoded = self.input_encoder(obs_encoded)

    # Legacy equilibrium recurrence (solve for contractive fixed point).
    # 隐式定点迭代收敛至平衡态。
    new_hidden = self.equilibrium_layer(encoded, hidden_state)

    # Decode output [B, output_dim].
    raw_output = self.output_decoder(new_hidden)

    # Per-dimension scaling and saturation clipping.
    # 分维度缩放与饱和激活限制：tanh 映射到 [-max, max]。
    delta_yaw = torch.tanh(raw_output[:, 0:1]) * self.cfg.max_yaw_correction
    if self.cfg.output_dim >= 2:
      pred_lin_vel = torch.tanh(raw_output[:, 1:2]) * self.cfg.max_vel_pred
      output = torch.cat([delta_yaw, pred_lin_vel], dim=-1)
    else:
      output = delta_yaw

    if return_hidden:
      return output, new_hidden
    return output

  def predict(
    self,
    base_ang_vel: torch.Tensor,
    joint_vel: torch.Tensor,
    raycast: torch.Tensor,
    goal_direction: torch.Tensor,
    hidden_state: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict navigation outputs from separate observations.
    从分离的单项观测分量中预测导航输出控制量。

    Args:
      base_ang_vel: [B, 1] base angular velocity (yaw rate only).
        机体偏航角速度 (yaw rate)。
      joint_vel: [B, 23] joint velocities from motor encoders.
        电机编码器测得的 23 自由度关节角速度。
      raycast: [B, 64] raycast distances (8x8 grid).
        8x8 射线测距距离张量。
      goal_direction: [B, 4] body-frame goal direction vector.
        机体坐标系下的目标 4 维距离与航向特征向量。
      hidden_state: [B, state_dim] previous hidden state or None.
        上一时刻的隐状态。

    Returns:
      Tuple of (output [B, 2], new_hidden_state [B, state_dim]).
      包含输出控制量 [delta_yaw, pred_lin_vel] 与更新后隐状态的元组。
    """
    obs = torch.cat([base_ang_vel, joint_vel, raycast, goal_direction], dim=-1)
    return self.forward(obs, hidden_state, return_hidden=True)  # type: ignore

  def reset_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
    """Get initial hidden state (zeros).
    获取全零初始化的循环隐状态张量。

    Args:
      batch_size: Number of environments / batch items.
        环境并行数或批大小。
      device: Device for the tensor.
        计算设备。

    Returns:
      Zero-initialized hidden state [batch_size, state_dim].
      形状为 [batch_size, state_dim] 的全零隐状态张量。
    """
    return torch.zeros(batch_size, self.cfg.state_dim, device=device)


class LocalPlannerNetwork(nn.Module):
  """GRU-based local planner used for training and deployment.
  基于 GRU 门控循环单元的局部导航规划器 (工业训练与实机部署主干网络)。

  The network consumes local sensor observations and emits two values:
  ``delta_yaw`` for steering and ``pred_lin_vel`` for dead reckoning.
  该网络消费机器人的本体感受与局部视觉测距，实时预测两个核心输出：
  1. `delta_yaw`: 航向偏航角修正增量，叠加上层目标航向后指导底层步态策略。
  2. `pred_lin_vel`: 预测的当前物理前向线速度，供外部航位推算器 (Dead Reckoning) 积分。
  """

  def __init__(self, cfg: LocalPlannerNetworkCfg):
    super().__init__()
    self.cfg = cfg

    # --- Raycast CNN encoder (optional) ---
    # 2D 卷积网格特征提取层配置
    if cfg.use_raycast_cnn:
      if cfg.use_independent_raycast_cnn and cfg.num_raycast_groups > 1:
        # Independent CNN for each raycast group (front/left/right)
        self.raycast_cnn = None
        self.raycast_cnns = nn.ModuleList(
          [
            RaycastCNNEncoder(
              input_dim=cfg.raycast_dim,
              output_dim=cfg.raycast_cnn_output_dim,
              activation=cfg.raycast_cnn_activation,
              grid_size=cfg.raycast_grid_size,
            )
            for _ in range(cfg.num_raycast_groups)
          ]
        )
      else:
        # Shared CNN across all groups (legacy)
        self.raycast_cnn = RaycastCNNEncoder(
          input_dim=cfg.raycast_dim,
          output_dim=cfg.raycast_cnn_output_dim,
          activation=cfg.raycast_cnn_activation,
          grid_size=cfg.raycast_grid_size,
        )
        self.raycast_cnns = None
      raycast_feature_dim = cfg.raycast_cnn_output_dim * cfg.num_raycast_groups
    else:
      self.raycast_cnn = None
      self.raycast_cnns = None
      raycast_feature_dim = cfg.raycast_dim * cfg.num_raycast_groups

    # Total raw raycast dimension in the observation tensor
    self._total_raw_raycast_dim = cfg.raycast_dim * cfg.num_raycast_groups

    # Offset to the start of raycast in the raw observation tensor
    self._raycast_obs_offset = (
      cfg.base_heading_dim + cfg.odom_vel_dim + cfg.joint_vel_dim
    )

    # Calculate total input dimension
    self.input_dim = (
      cfg.base_heading_dim
      + cfg.odom_vel_dim
      + cfg.joint_vel_dim
      + raycast_feature_dim
      + cfg.goal_direction_dim
    )

    # Input projection
    # 输入线性映射层 (Linear -> LayerNorm -> Tanh)
    self.input_proj = nn.Sequential(
      nn.Linear(self.input_dim, cfg.hidden_dims[0]),
      nn.LayerNorm(cfg.hidden_dims[0]),
      nn.Tanh(),
    )

    # Recurrent layer (GRU for simplicity and robust temporal memory)
    # 单层 GRUCell 循环记忆单元
    self.gru = nn.GRUCell(
      input_size=cfg.hidden_dims[0],
      hidden_size=cfg.state_dim,
    )

    # Output layers: [delta_yaw, pred_lin_vel]
    # 输出解码网络 (隐藏层 MLP + 线性输出头)
    self.output_hidden = nn.Sequential(
      nn.Linear(cfg.state_dim, cfg.hidden_dims[-1]),
      nn.LayerNorm(cfg.hidden_dims[-1]),
      nn.Tanh(),
    )
    self.output_head = nn.Linear(cfg.hidden_dims[-1], cfg.output_dim)

    self._init_weights()

  def _init_weights(self) -> None:
    """Initialize weights using orthogonal matrices.
    采用正交矩阵初始化全连接层权重，加速时序反向传播收敛。
    """
    for m in self.modules():
      if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=0.5)
        if m.bias is not None:
          nn.init.zeros_(m.bias)

  def forward(
    self,
    obs: torch.Tensor,
    hidden_state: torch.Tensor | None = None,
    return_hidden: bool = False,
  ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Forward pass through GRU local planner network.
    执行 GRU 局部规划器单步前向推理计算。

    Args:
      obs: Input observation tensor [B, input_dim].
        输入观测张量 [B, input_dim]。
      hidden_state: Previous hidden state [B, state_dim], or None.
        上一时刻 GRU 隐状态 [B, state_dim]。
      return_hidden: If True, also return the new hidden state.
        是否返回更新后的隐状态。

    Returns:
      Output [B, 2]: [delta_yaw, pred_lin_vel], optionally with hidden state.
      规划修正量输出 [B, 2]，可选附带更新后的隐状态。
    """
    B = obs.shape[0]
    device = obs.device

    # Initialize hidden state if needed.
    if hidden_state is None:
      hidden_state = torch.zeros(B, self.cfg.state_dim, device=device)

    # Keep full hidden state across steps; the GRU's internal reset/update
    # gates smoothly modulate memory retention without external heuristic decay.
    # 保持完整的隐状态；由 GRU 内部的更新门和重置门自适应学习开阔地与障碍区的记忆遗忘。
    _decay = torch.ones(B, device=device)

    # --- Extract and encode raycast group(s) through CNN ---
    # 提取多目射线距离并经 CNN 降维编码
    if self.raycast_cnn is not None or self.raycast_cnns is not None:
      ray_s = self._raycast_obs_offset
      ray_e = ray_s + self._total_raw_raycast_dim
      pre_ray = obs[:, :ray_s]  # heading [+ odom_vel] [+ joint_vel]
      post_ray = obs[:, ray_e:]  # goal_direction
      latents = []
      for g in range(self.cfg.num_raycast_groups):
        g_s = ray_s + g * self.cfg.raycast_dim
        g_e = g_s + self.cfg.raycast_dim
        if self.raycast_cnns is not None:
          latents.append(self.raycast_cnns[g](obs[:, g_s:g_e]))
        else:
          assert self.raycast_cnn is not None
          latents.append(self.raycast_cnn(obs[:, g_s:g_e]))
      obs_for_proj = torch.cat([pre_ray, *latents, post_ray], dim=-1)
    else:
      obs_for_proj = obs

    # Input projection.
    x = self.input_proj(obs_for_proj)

    # GRU recurrent update step.
    new_hidden = self.gru(x, hidden_state)

    # Output projection & saturation scaling:
    # delta_yaw = tanh(raw_0) * max_yaw_correction
    # pred_lin_vel = tanh(raw_1) * max_vel_pred
    hidden_out = self.output_hidden(new_hidden)
    raw_output = self.output_head(hidden_out)  # [B, output_dim]
    delta_yaw = torch.tanh(raw_output[:, 0:1]) * self.cfg.max_yaw_correction
    if self.cfg.output_dim >= 2:
      pred_lin_vel = torch.tanh(raw_output[:, 1:2]) * self.cfg.max_vel_pred
      output = torch.cat([delta_yaw, pred_lin_vel], dim=-1)
    else:
      output = delta_yaw

    if return_hidden:
      return output, new_hidden
    return output

  def reset_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
    """Get initial hidden state (zeros).
    获取全零初始化的 GRU 隐状态。
    """
    return torch.zeros(batch_size, self.cfg.state_dim, device=device)


class LocalPlannerSteeringCorrector(nn.Module):
  """Wrapper that adds confidence estimation on top of a planner network.
  包装器模块：在局部规划器网络之上封装置信度评估头与状态容器。

  This module wraps the local planner network and provides:
  - delta_yaw: primary heading command for Actor (偏航角修正量)
  - pred_lin_vel: predicted linear velocity (预测前向线速度)
  - confidence: optional confidence estimate in [0, 1] (动作输出置信度估计)
  - State management for recurrent computation (时序隐状态自动维护)
  """

  def __init__(
    self,
    cfg: LocalPlannerNetworkCfg,
    use_equilibrium_network: bool = False,
  ):
    """Initialize local planner steering corrector.
    初始化局部规划转向修正器。

    Args:
      cfg: Local planner network configuration.
        局部规划器网络结构配置对象。
      use_equilibrium_network: If True, uses legacy Equilibrium network.
        若为 True 则使用遗留的平衡网络，默认使用标准的 GRU 网络。
    """
    super().__init__()
    self.cfg = cfg

    # Main network
    if use_equilibrium_network:
      self.network = EquilibriumLocalPlannerNetwork(cfg)
    else:
      self.network = LocalPlannerNetwork(cfg)

    # Auxiliary head for confidence estimation (Sigmoid output in [0, 1])
    # 辅助置信度预测分支
    self.confidence_head = nn.Sequential(
      nn.Linear(cfg.state_dim, 32),
      nn.ReLU(),
      nn.Linear(32, 1),
      nn.Sigmoid(),
    )

    # Hidden state storage
    self._hidden_state: torch.Tensor | None = None

  def forward(
    self,
    obs: torch.Tensor,
    hidden_state: torch.Tensor | None = None,
  ) -> dict[str, torch.Tensor]:
    """Forward pass with all outputs packaged in a dictionary.
    执行前向推理并将所有控制量、置信度与隐状态打包为字典。

    Args:
      obs: Input observations [B, input_dim].
        输入传感器特征张量 [B, input_dim]。
      hidden_state: Optional hidden state override.
        可选的隐状态覆盖值。

    Returns:
      Dictionary with keys:
        - 'delta_yaw': [B, 1] primary steering correction angle.
        - 'output': [B, 2] concatenated [delta_yaw, pred_lin_vel].
        - 'confidence': [B, 1] confidence estimate in [0, 1].
        - 'hidden_state': [B, state_dim] updated recurrent hidden state.
        - 'pred_lin_vel': [B, 1] predicted body linear velocity (if output_dim >= 2).
    """
    if hidden_state is None:
      hidden_state = self._hidden_state

    full_output, new_hidden = self.network(obs, hidden_state, return_hidden=True)
    confidence = self.confidence_head(new_hidden)

    # Update stored hidden state.
    self._hidden_state = new_hidden

    result = {
      "delta_yaw": full_output[:, 0:1],
      "output": full_output,
      "confidence": confidence,
      "hidden_state": new_hidden,
    }
    if full_output.shape[-1] >= 2:
      result["pred_lin_vel"] = full_output[:, 1:2]
    return result

  def reset(self, batch_size: int, device: torch.device) -> None:
    """Reset hidden state for new episodes.
    在回合重置或环境重置时清空维护的时序隐状态。
    """
    self._hidden_state = self.network.reset_hidden(batch_size, device)

  def get_correction(
    self,
    obs: torch.Tensor,
    hidden_state: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Get only the yaw correction (convenience method).
    便捷提取函数：仅获取偏航角修正量张量 [B, 1]。

    Args:
      obs: Input observations [B, input_dim].
        输入传感器特征张量 [B, input_dim]。
      hidden_state: Optional hidden state override.
        可选的隐状态覆盖值。

    Returns:
      Yaw correction [B, 1].
      偏航角修正量张量 [B, 1]。
    """
    outputs = self.forward(obs, hidden_state)
    return outputs["delta_yaw"]
