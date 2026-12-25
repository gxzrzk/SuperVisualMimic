"""Actor-Critic with Raycast Encoding for obstacle avoidance.

面向障碍物避障任务的带光线投射编码（Raycast Encoding）Actor-Critic 神经网络架构。

This module provides a raycast-aware model that processes raycast distance
observations using a temporal encoder similar to depth image processing.
The encoder extracts features from each frame independently, then uses 1D
convolution to aggregate temporal information across frames.

本模块提供光线感知强化学习网络模型，采用类似于深度图像时序处理的高效编码器处理多方向激光测距阵列：
1. 空间特征提取（Spatial Feature Extraction）：针对单帧 8x8 光线距离图进行轻量级二维卷积与全局平均池化（GAP）。
2. 时序特征聚合（Temporal Feature Aggregation）：针对时间滑窗（或稀疏选帧）的多帧距离图特征，执行一维时间卷积（1D Conv）。
3. 潜空间融合（Latent Fusion）：将降维后的空间-时序几何表征与机器人本体感觉（Proprioception）拼接，送入多层感知机（MLP）主干。

Compatible with rsl_rl >= 5.0 where actor and critic are separate model
instances. Each instance of ActorCriticRaycast handles a single role
("actor" or "critic").

兼容 rsl_rl >= 5.0 的模块化接口规范：Actor 与 Critic 采用独立的模型实例。
每个 ActorCriticRaycast 实例根据其 role ("actor" 或 "critic") 独立装载、分流观测并计算输出。

Architecture / 网络计算拓扑:
1. Per-frame CNN feature extraction (for 8x8 raycast grid) / 单帧 CNN 空间特征提取 (8x8 栅格)
2. 1D Conv temporal aggregation / 1D 卷积跨时域信息汇聚
3. MLP fusion to latent space / 多层感知机压缩至紧凑潜空间表征
4. Concatenation with other observations for the role's MLP / 与本体感觉归一化特征拼接后送入控制头 MLP
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from rsl_rl.modules import MLP, EmpiricalNormalization

if TYPE_CHECKING:
  from rsl_rl.modules.distribution import Distribution


def get_activation(act_name: str) -> nn.Module:
  """Get activation function by name.

  根据字符串名称解析并返回对应的 PyTorch 激活函数层。

  Args:
    act_name: Activation name ('elu', 'selu', 'relu', 'lrelu', 'tanh', 'sigmoid').

  Returns:
    nn.Module: PyTorch activation module.
  """
  activations = {
    "elu": nn.ELU(),
    "selu": nn.SELU(),
    "relu": nn.ReLU(),
    "lrelu": nn.LeakyReLU(),
    "tanh": nn.Tanh(),
    "sigmoid": nn.Sigmoid(),
  }
  if act_name not in activations:
    raise ValueError(
      f"Invalid activation: {act_name}. Choose from {list(activations.keys())}"
    )
  return activations[act_name]


class RaycastFrameEncoder(nn.Module):
  """Encodes a single frame of raycast distances using a minimal CNN.

  使用极简 CNN 架构对单帧光线投射测距栅格进行特征提取。

  Designed for 8x8 raycast grid. Uses a single-layer CNN with Global Average
  Pooling (GAP) for maximum parameter efficiency.
  专为 8x8 俯仰-水平角度测距点阵设计。采用单层步长卷积配合全局自适应平均池化（GAP），
  在提供空间几何不变性的同时，将参数量压缩至极限以最大化强化学习采样吞吐。

  Architecture for 8x8 input / 8x8 输入的前向网络架构:
    Conv2d(1, output_dim, kernel=3, stride=2, padding=1) -> [B, output_dim, 4, 4]
    GlobalAvgPool -> [B, output_dim]

  Design rationale / 设计机理与数学推导:
    - 8x8 = 64 像素（点数）极小，过深的网络极易导致空间过度平滑或梯度弥散。
    - 3x3 卷积核，步长 stride=2，每个输出单元具有有效的局部感受野并完成下采样。
    - GAP（全局平均池化）彻底消除全连接层带来的额外权重，具备平移不变性。
    - 总参数量极小: 1 * output_dim * 3 * 3 + output_dim = 10 * output_dim (当 dim=32 时仅 320 个参数)。
  """

  def __init__(
    self,
    input_dim: int,
    output_dim: int = 32,
    activation: str = "elu",
    grid_size: tuple[int, int] = (8, 8),
  ):
    """Initialize the frame encoder.

    Args:
      input_dim: Total points per frame (height * width) / 单帧总点数 (H * W)。
      output_dim: Output latent feature dimension / 输出隐层特征维度 (默认 32)。
      activation: Activation name / 激活函数名称 (默认 'elu')。
      grid_size: 2D grid shape (height, width) / 2D 栅格尺寸 (高, 宽)。
    """
    super().__init__()
    self.input_dim = input_dim
    self.output_dim = output_dim
    self.grid_height, self.grid_width = grid_size

    # Verify input dimension matches grid / 校验输入扁平维度与栅格大小是否严格一致
    expected_dim = self.grid_height * self.grid_width
    if input_dim != expected_dim:
      raise ValueError(
        f"Input dim {input_dim} doesn't match grid {grid_size} = {expected_dim}"
      )

    act = get_activation(activation)

    # Minimal CNN: single conv layer + global average pooling
    # Conv: 8x8x1 -> 4x4xC (stride=2 downsamples by 2x)
    # 单层卷积：输入 1 通道，输出 output_dim 通道，步长 2 实现下采样
    self.conv = nn.Conv2d(
      in_channels=1,
      out_channels=output_dim,
      kernel_size=3,
      stride=2,
      padding=1,
    )
    self.act = act
    # GAP: 4x4xC -> 1x1xC -> C (Global Average Pooling / 自适应全局平均池化)
    self.gap = nn.AdaptiveAvgPool2d(1)

    # Count parameters / 打印统计参数量
    num_params = sum(p.numel() for p in self.parameters())
    print(
      f"RaycastFrameEncoder: grid={grid_size}, output={output_dim}, params={num_params}"
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Encode raycast distances using minimal CNN.

    利用轻量 CNN 对单帧光线距离点阵进行几何特征编码。

    Args:
      x: Raycast distances of shape [batch_size, input_dim] / 扁平测距张量 [B, H*W]。

    Returns:
      Encoded features of shape [batch_size, output_dim] / 编码后的空间特征向量 [B, output_dim]。
    """
    batch_size = x.shape[0]
    # Reshape to 2D image format: [B, D] -> [B, 1, H, W]
    # 重塑为 2D 单通道图像格式
    x = x.view(batch_size, 1, self.grid_height, self.grid_width)
    # Single conv layer with non-linear activation / 执行 2D 卷积与非线性激活
    x = self.conv(x)
    x = self.act(x)
    # Global average pooling: [B, C, H', W'] -> [B, C, 1, 1] -> [B, C]
    # 全局池化并压平
    x = self.gap(x)
    x = x.view(batch_size, -1)
    return x


class StackedRaycastEncoder(nn.Module):
  """Encodes a sequence of raycast frames using temporal convolution.

  利用时序一维卷积对多帧时序光线点阵进行编码聚合。

  Processes each frame with a shared CNN encoder, then applies 1D convolution
  along the temporal dimension to capture motion patterns.
  首先通过权值共享的单帧 CNN 提取各时间切片上的空间特征，随后沿时间维度执行 1D 卷积，
  有效捕捉障碍物的相对运动速度、趋近趋势以及机器人自身的移动视差。

  Supports sparse frame sampling to efficiently capture both recent detail and
  long-term context. For example, with history_length=30 and frame_indices=(0,1,2,5,10,20,29),
  we sample 7 frames: 3 most recent (0.06s) + 4 sparse older frames spanning 0.6s.
  支持稀疏时序抽样（Sparse Frame Sampling）：
  例如历史缓存区长度为 30 帧，索引配置为 (0, 1, 2, 5, 10, 20, 29)，
  仅需处理 7 帧，既保留了近 0.06s 的高频精细运动变化，又覆盖了跨度达 0.6s 的宏观环境动态。

  Architecture / 时空计算流水线:
    1. Sparse frame selection / 稀疏采样: [B, T_full, H*W] -> [B, T_sparse, H*W]
    2. Per-frame CNN encoding / 逐帧 CNN 编码: [B, T_sparse, H*W] -> [B, T_sparse, D_frame]
    3. 1D Conv temporal / 1D 时序卷积: [B, D_frame, T_sparse] -> [B, C_out, T']
    4. MLP fusion / 多层感知机汇聚: [B, C_out * T'] -> [B, D_latent]
  """

  def __init__(
    self,
    input_dim: int,
    history_length: int = 3,
    frame_indices: tuple[int, ...] | None = None,
    frame_output_dim: int = 32,
    conv_out_channels: int = 16,
    conv_kernel_size: int = 2,
    latent_dim: int = 32,
    activation: str = "elu",
    grid_size: tuple[int, int] = (8, 8),
  ):
    """Initialize the raycast encoder.

    初始化时空光线点阵编码器。

    Args:
      input_dim: Dimension of single frame (H * W for raycast grid) / 单帧输入维度。
      history_length: Total number of frames in the history buffer / 历史缓存总帧数。
      frame_indices: Indices of frames to sample from history (0=oldest, -1=newest).
                     If None, uses all frames. Example: (0, 1, 2, 5, 10, 20, 29)
                     means sample frames at those positions from a 30-frame buffer.
                     稀疏采样索引元组（若为 None 则全量使用所有历史帧）。
      frame_output_dim: Output dimension of per-frame CNN encoder / 单帧 CNN 编码特征维度。
      conv_out_channels: Number of output channels for temporal 1D convolution / 1D 时序卷积输出通道数。
      conv_kernel_size: Kernel size for temporal 1D convolution / 1D 卷积核大小。
      latent_dim: Final latent dimension after temporal fusion / 最终输出的时空潜特征维度。
      activation: Activation function name / 激活函数名称。
      grid_size: Raycast grid dimensions (height, width) / 栅格点阵高宽。
    """
    super().__init__()
    self.input_dim = input_dim
    self.history_length = history_length
    self.latent_dim = latent_dim
    self.grid_size = grid_size

    # Sparse frame sampling: if frame_indices provided, only process those frames
    # 稀疏采样索引处理：支持负数索引转换
    if frame_indices is not None:
      self.frame_indices = tuple(
        idx if idx >= 0 else history_length + idx for idx in frame_indices
      )
      self.num_sampled_frames = len(self.frame_indices)
    else:
      self.frame_indices = None
      self.num_sampled_frames = history_length

    act = get_activation(activation)

    # Per-frame CNN encoder (shared across all frames)
    # 单帧 CNN 编码器（所有时间帧共享参数权重）
    self.frame_encoder = RaycastFrameEncoder(
      input_dim=input_dim,
      output_dim=frame_output_dim,
      activation=activation,
      grid_size=grid_size,
    )

    # 1D convolution for temporal aggregation
    # Input: [B, T_sampled, frame_output_dim] -> permute to [B, frame_output_dim, T_sampled]
    # Output: [B, conv_out_channels, T']
    # With kernel_size=k, stride=1: T' = T_sampled - k + 1
    # 1D 卷积层：在时间维度上聚合动态滑窗特征
    conv_output_length = self.num_sampled_frames - conv_kernel_size + 1
    self.temporal_conv = nn.Sequential(
      nn.Conv1d(
        in_channels=frame_output_dim,
        out_channels=conv_out_channels,
        kernel_size=conv_kernel_size,
        stride=1,
      ),
      act,
    )

    # MLP to fuse temporal features into final latent
    # 汇聚全连接层：将展开的时序特征向量投射至最终的潜空间维度
    fusion_input_dim = conv_out_channels * conv_output_length
    self.fusion_mlp = nn.Sequential(
      nn.Linear(fusion_input_dim, latent_dim),
      act,
    )

    if frame_indices is not None:
      print(
        f"StackedRaycastEncoder: grid={grid_size}, history={history_length}, "
        f"sparse_frames={self.frame_indices} ({self.num_sampled_frames} frames), "
        f"frame_out={frame_output_dim}, conv_out={conv_out_channels}, "
        f"conv_length={conv_output_length}, latent={latent_dim}"
      )
    else:
      print(
        f"StackedRaycastEncoder: grid={grid_size}, history={history_length}, "
        f"frame_out={frame_output_dim}, conv_out={conv_out_channels}, "
        f"conv_length={conv_output_length}, latent={latent_dim}"
      )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Encode stacked raycast history with optional sparse sampling.

    对堆叠的时序光线测距张量执行时空特征提取。

    Args:
      x: Stacked raycast history of shape [batch_size, history_length * input_dim]
         (flattened) or [batch_size, history_length, input_dim].
         时序输入张量（扁平二维或三维形状）。

    Returns:
      Encoded latent of shape [batch_size, latent_dim] / 聚合后的隐层特征 [B, latent_dim]。
    """
    batch_size = x.shape[0]

    # Handle flattened input (from observation manager with flatten_history_dim=True)
    # 处理由观测管理器打平后的输入形状：[B, T * D] -> [B, T, D]
    if x.dim() == 2:
      x = x.view(batch_size, self.history_length, self.input_dim)

    # Apply sparse frame sampling if configured
    # 执行稀疏帧切片提取
    if self.frame_indices is not None:
      # Select only the specified frames: [B, T_full, D] -> [B, T_sparse, D]
      x = x[:, self.frame_indices, :]

    # Encode each sampled frame independently: [B, T_sparse, D] -> [B*T_sparse, D]
    # 批次合并，并发通过权值共享的单帧 CNN
    x_flat = x.reshape(batch_size * self.num_sampled_frames, self.input_dim)
    frame_features = self.frame_encoder(x_flat)
    # Reshape back: [B*T_sparse, D_frame] -> [B, T_sparse, D_frame]
    frame_features = frame_features.view(batch_size, self.num_sampled_frames, -1)

    # Temporal convolution: [B, T_sparse, D_frame] -> [B, D_frame, T_sparse] -> [B, C_out, T']
    # 调整通道与时间轴：[B, 特征通道, 时间步] 并执行 1D 卷积
    frame_features = frame_features.permute(0, 2, 1)  # [B, D_frame, T_sparse]
    temporal_features = self.temporal_conv(frame_features)  # [B, C_out, T']

    # Flatten and fuse: [B, C_out, T'] -> [B, C_out * T'] -> [B, latent]
    # 扁平化并经由融合 MLP 映射至目标潜特征
    temporal_features = temporal_features.flatten(1)
    latent = self.fusion_mlp(temporal_features)

    return latent


class ActorCriticRaycast(nn.Module):
  """Raycast-aware model compatible with rsl_rl >= 5.0 MLPModel interface.

  支持光线投射感知融合的 Actor-Critic 模型架构，兼容 rsl_rl >= 5.0 MLPModel 接口标准。

  Each instance handles a single role ("actor" or "critic"). Observations are
  separated into:
  - raycast groups: Processed through a StackedRaycastEncoder (CNN + temporal conv)
  - base groups: Concatenated and optionally normalized
  每个模型实例单独负责单一角色 ("actor" 或 "critic")。观测输入被动态拆分为两大部分：
  1. 光线测距组（Raycast Groups）：送入时空编码器（CNN + 1D Conv + MLP）提取紧凑障碍物几何嵌入。
  2. 基础本体感觉组（Base Groups）：关节、角速度、重力投影等，执行运行均值/方差在线归一化。

  The encoded raycast features are concatenated with base observations before
  passing through the role's MLP head.
  编码后的光线特征与归一化本体感觉在通道维拼接，最终送入全连接策略头或价值头 MLP。

  Supports multiple raycast observation groups (e.g. forward, left, right).
  When ``share_raycast_encoder=True`` (default), all groups are processed by
  a single shared CNN encoder. When ``False``, each group gets its own
  independent encoder, allowing direction-specific feature extraction.
  支持多方向光线投射组（例如正前方、左向、右向）：
  - 当 ``share_raycast_encoder=True``：所有方向共享同一个 CNN 编码器。
  - 当 ``share_raycast_encoder=False``：每个方向拥有专属编码器，捕捉不同视角的特化避障几何表征。
  """

  is_recurrent: bool = False

  def __init__(
    self,
    obs: dict[str, torch.Tensor],
    obs_groups: dict[str, list[str] | tuple[str, ...]],
    obs_set: str,  # "actor" or "critic"
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict | None = None,
    # Raycast encoder config
    raycast_obs_name: str | tuple[str, ...] = "raycast",
    raycast_history_length: int = 3,
    raycast_frame_indices: tuple[int, ...] | None = None,
    raycast_grid_size: tuple[int, int] = (8, 8),
    raycast_frame_output_dim: int = 32,
    raycast_conv_out_channels: int = 16,
    raycast_conv_kernel_size: int = 2,
    raycast_latent_dim: int = 32,
    share_raycast_encoder: bool = True,
    **kwargs,
  ):
    """Initialize ActorCriticRaycast network.

    初始化支持光线感知编码的 Actor-Critic 实例。

    Args:
      obs: Sample observations dictionary for shape inference / 示例观测字典（用于推断张量维度）。
      obs_groups: Mapping of role to observation group names / 角色到观测键列表的映射字典。
      obs_set: Role identifier, either "actor" or "critic" / 当前实例角色标识。
      output_dim: Action dimension (actor) or 1 (critic) / 输出维度（Actor 为动作维数，Critic 为 1）。
      hidden_dims: Hidden layer sizes for the MLP head / MLP 主干网络隐层尺寸序列。
      activation: Activation name / 激活函数名。
      obs_normalization: Whether to normalize base observations / 是否启用本体观测在线归一化。
      distribution_cfg: Configuration dictionary for action distribution (actor only) / 动作分布配置。
      raycast_obs_name: Name(s) of raycast observation groups / 光线投射观测组名称或元组。
      raycast_history_length: Number of stacked frames in raycast input / 测距时序堆叠历史帧数。
      raycast_frame_indices: Optional sparse sampling indices / 稀疏采样帧索引。
      raycast_grid_size: 2D grid dimensions (height, width) / 测距阵列网格尺寸。
      raycast_frame_output_dim: Per-frame CNN output dimension / 单帧 CNN 特征维度。
      conv_out_channels: Temporal conv channels / 时序卷积输出通道数。
      conv_kernel_size: Temporal conv kernel size / 时序卷积核大小。
      latent_dim: Output latent dimension per raycast group / 每个测距组的潜特征维度。
      share_raycast_encoder: Whether to share encoder across raycast groups / 是否跨方向共享编码器。
    """
    if kwargs:
      print(
        "ActorCriticRaycast.__init__ got unexpected arguments, which will be ignored: "
        + str(list(kwargs.keys()))
      )
    super().__init__()

    self.obs_set = obs_set
    self.obs_groups_all = obs_groups
    self.my_groups: list[str] | tuple[str, ...] = obs_groups[obs_set]

    # Normalize raycast_obs_name to a tuple for uniform handling
    # 标准化光线感知观测名称为元组
    if isinstance(raycast_obs_name, str):
      self.raycast_obs_names: tuple[str, ...] = (raycast_obs_name,)
    else:
      self.raycast_obs_names = tuple(raycast_obs_name)
    self.raycast_obs_names_set = set(self.raycast_obs_names)
    self.raycast_history_length = raycast_history_length

    # Determine which raycast groups are in this role's observation set
    # 筛选属于当前角色 (actor/critic) 的光线测距键
    self.my_raycast_names = [
      name for name in self.raycast_obs_names if name in self.my_groups
    ]
    self.has_raycast = len(self.my_raycast_names) > 0

    # Calculate observation dimensions
    # 计算并校验各观测张量的特征维度
    total_obs_dim = 0
    total_raycast_dim = 0
    raycast_raw_dim = 0

    for obs_group in self.my_groups:
      obs_tensor = obs[obs_group]
      assert len(obs_tensor.shape) == 2, (
        f"Only 1D observations supported, got shape {obs_tensor.shape} for '{obs_group}'."
      )
      total_obs_dim += obs_tensor.shape[-1]
      if obs_group in self.raycast_obs_names_set:
        rc_dim = obs_tensor.shape[-1]
        rc_raw = rc_dim // raycast_history_length
        if raycast_raw_dim == 0:
          raycast_raw_dim = rc_raw
        else:
          assert rc_raw == raycast_raw_dim, (
            f"All raycast groups must have same raw dim, got {rc_raw} for '{obs_group}' "
            f"but expected {raycast_raw_dim}"
          )
        total_raycast_dim += rc_dim

    # Store per-group dimensions for ONNX export (flat tensor splitting).
    # 记录各观测组的张量切片长度，用于后续 ONNX 导出时的打平张量逆向重构
    self._obs_group_dims: dict[str, int] = {}
    for obs_group in self.my_groups:
      self._obs_group_dims[obs_group] = obs[obs_group].shape[-1]

    base_obs_dim = total_obs_dim - total_raycast_dim
    self.obs_dim = total_obs_dim  # Required by rsl_rl interface

    # Observation normalization (only for base obs, not raycast)
    # 仅对本体感觉基础观测进行均值-方差在线归一化，测距点云保持原始几何度量
    self.obs_normalization = obs_normalization
    if obs_normalization:
      self.obs_normalizer = EmpiricalNormalization(base_obs_dim)
    else:
      self.obs_normalizer = nn.Identity()

    # Raycast encoder (only if this role uses raycast observations)
    # 构造光线时空编码器（仅在当前角色需要感知测距输入时创建）
    self.share_raycast_encoder = share_raycast_encoder
    if self.has_raycast:

      def _make_encoder() -> StackedRaycastEncoder:
        return StackedRaycastEncoder(
          input_dim=raycast_raw_dim,
          history_length=raycast_history_length,
          frame_indices=raycast_frame_indices,
          frame_output_dim=raycast_frame_output_dim,
          conv_out_channels=raycast_conv_out_channels,
          conv_kernel_size=raycast_conv_kernel_size,
          latent_dim=raycast_latent_dim,
          activation=activation,
          grid_size=raycast_grid_size,
        )

      if share_raycast_encoder:
        self.raycast_encoder = _make_encoder()
      else:
        self.raycast_encoders = nn.ModuleDict(
          {name: _make_encoder() for name in self.my_raycast_names}
        )
      total_raycast_latent = raycast_latent_dim * len(self.my_raycast_names)
      mlp_input_dim = base_obs_dim + total_raycast_latent
    else:
      mlp_input_dim = base_obs_dim

    # Distribution (actor only)
    # 初始化动作概率分布模块（仅适用于 Actor 策略网络）
    if distribution_cfg is not None:
      from rsl_rl.utils import resolve_callable

      dist_class: type[Distribution] = resolve_callable(
        distribution_cfg.pop("class_name")
      )  # type: ignore[assignment]
      self.distribution: Distribution | None = dist_class(
        output_dim, **distribution_cfg
      )
      mlp_output_dim = self.distribution.input_dim
    else:
      self.distribution = None
      mlp_output_dim = output_dim

    # MLP head / 主干全连接层
    self.mlp = MLP(mlp_input_dim, mlp_output_dim, list(hidden_dims), activation)

    # Initialize distribution-specific MLP weights
    # 初始化特定动作分布的输出层权重
    if self.distribution is not None:
      self.distribution.init_mlp_weights(self.mlp)

    print(
      f"ActorCriticRaycast [{obs_set}]: input={mlp_input_dim} "
      f"(base={base_obs_dim}"
      + (
        f" + raycast_latent={raycast_latent_dim}x{len(self.my_raycast_names)}"
        f" [{'shared' if share_raycast_encoder else 'independent'}]"
        if self.has_raycast
        else ""
      )
      + f"), output={output_dim}, MLP={self.mlp}"
    )

  def _split_obs(
    self, obs: dict[str, torch.Tensor]
  ) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Split observations into base and raycast components.

    将观测字典分离为基础本体张量与光线测距张量列表。

    Args:
      obs: Observation dictionary / 观测字典。

    Returns:
      tuple: (拼接后的本体张量 base_obs, 光线张量列表 raycast_obs_list)。
    """
    base_parts: list[torch.Tensor] = []
    raycast_obs_list: list[torch.Tensor] = []

    for obs_group in self.my_groups:
      if obs_group in self.raycast_obs_names_set:
        raycast_obs_list.append(obs[obs_group])
      else:
        base_parts.append(obs[obs_group])

    base_obs = torch.cat(base_parts, dim=-1) if base_parts else torch.empty(0)
    return base_obs, raycast_obs_list

  def get_latent(
    self,
    obs: dict[str, torch.Tensor],
    masks: torch.Tensor | None = None,
    hidden_state: object = None,
  ) -> torch.Tensor:
    """Build model latent: normalized base obs + encoded raycast.

    构建多模态融合特征向量：对基础观测归一化并与编码后的光线特征拼接。

    Args:
      obs: Observations dictionary.
      masks: Optional recurrent sequence masks (unused for MLP).
      hidden_state: Optional RNN hidden state (unused).

    Returns:
      torch.Tensor: Concatenated latent vector ready for MLP head.
    """
    base_obs, raycast_obs_list = self._split_obs(obs)
    base_normalized = self.obs_normalizer(base_obs)

    if self.has_raycast and raycast_obs_list:
      if self.share_raycast_encoder:
        latents = [self.raycast_encoder(rc) for rc in raycast_obs_list]
      else:
        latents = [
          self.raycast_encoders[name](rc)
          for name, rc in zip(self.my_raycast_names, raycast_obs_list, strict=True)
        ]
      raycast_latent = torch.cat(latents, dim=-1)
      return torch.cat([base_normalized, raycast_latent], dim=-1)
    return base_normalized

  def forward(
    self,
    obs: dict[str, torch.Tensor],
    masks: torch.Tensor | None = None,
    hidden_state: object = None,
    stochastic_output: bool = False,
  ) -> torch.Tensor:
    """Forward pass compatible with rsl_rl MLPModel interface.

    网络前向推理传播：兼容 rsl_rl MLPModel 标准接口。

    Args:
      obs: Observations dictionary / 观测字典。
      masks: Sequence masks / 时序掩码（MLP架构下不使用）。
      hidden_state: Hidden state / 隐状态（非循环网络下不使用）。
      stochastic_output: Whether to sample from distribution / 是否随机采样（训练时为 True，评估为 False）。

    Returns:
      torch.Tensor: Actions (for actor) or state values (for critic).
    """
    latent = self.get_latent(obs, masks, hidden_state)
    mlp_output = self.mlp(latent)

    if self.distribution is not None:
      if stochastic_output:
        self.distribution.update(mlp_output)
        return self.distribution.sample()
      return self.distribution.deterministic_output(mlp_output)
    return mlp_output

  # --- rsl_rl MLPModel interface / rsl_rl 接口规范方法 ---

  def reset(
    self, dones: torch.Tensor | None = None, hidden_state: object = None
  ) -> None:
    """Reset hidden states on episode termination (no-op for feedforward MLP)."""
    pass

  def get_hidden_state(self) -> None:
    """Get current recurrent hidden states (None for feedforward model)."""
    return None

  def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
    """Detach recurrent hidden states from computational graph (no-op for MLP)."""
    pass

  @property
  def output_mean(self) -> torch.Tensor:
    """Mean of the current action distribution / 当前动作分布的均值向量。"""
    assert self.distribution is not None
    return self.distribution.mean

  @property
  def output_std(self) -> torch.Tensor:
    """Standard deviation of the current action distribution / 当前动作分布的标准差。"""
    assert self.distribution is not None
    return self.distribution.std

  @property
  def output_entropy(self) -> torch.Tensor:
    """Information entropy of the current action distribution / 动作分布的信息熵。"""
    assert self.distribution is not None
    return self.distribution.entropy

  @property
  def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
    """Parameters parameterizing the action distribution (e.g. mean, std) / 分布参数元组。"""
    assert self.distribution is not None
    return self.distribution.params

  def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
    """Compute log-likelihood of actions under current distribution / 计算动作对数概率。"""
    assert self.distribution is not None
    return self.distribution.log_prob(outputs)

  def get_kl_divergence(
    self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]
  ) -> torch.Tensor:
    """Compute KL divergence between old and updated action distributions / 计算新旧分布间的 KL 散度。"""
    assert self.distribution is not None
    return self.distribution.kl_divergence(old_params, new_params)

  def update_normalization(self, obs: dict[str, torch.Tensor]) -> None:
    """Update observation-normalization statistics.

    更新本体感觉观测的均值与方差在线统计数据（利用 Welford 增量算法）。
    """
    if self.obs_normalization:
      base_obs, _ = self._split_obs(obs)
      self.obs_normalizer.update(base_obs)  # type: ignore[union-attr]

  def as_onnx(self, verbose: bool = False) -> nn.Module:
    """Return a version of the model compatible with ONNX export.

    构建并返回专用于 ONNX 图导出的包装模块（支持单一扁平张量输入与确定性动作输出）。
    """
    return _OnnxActorCriticRaycast(self, verbose)

  def _get_latent_dim(self) -> int:
    """Return the latent dimensionality consumed by the MLP head.

    返回送入 MLP 头部的潜特征向量维度大小。
    """
    return self.mlp[0].in_features  # type: ignore[union-attr]


class _OnnxActorCriticRaycast(nn.Module):
  """ONNX-exportable wrapper for ActorCriticRaycast.

  ActorCriticRaycast 模型的 ONNX 导出包装器。

  Accepts a single flat observation tensor (all groups concatenated in order)
  and returns deterministic actions.
  接收单一的扁平观测张量（所有观测组按顺序拼接），并在内部自动切片、特征提取与融合，
  输出确定性的控制动作，满足 C++ / TensorRT 实机推理要求。
  """

  is_recurrent: bool = False

  def __init__(self, model: ActorCriticRaycast, verbose: bool) -> None:
    """Initialize ONNX exporter wrapper with cloned model sub-modules.

    利用深拷贝克隆原始模型中的子模块，冻结并隔离训练期结构。
    """
    super().__init__()
    self.verbose = verbose
    self.obs_groups = list(model.my_groups)
    self.obs_group_dims = dict(model._obs_group_dims)
    self.input_size = model.obs_dim
    self.raycast_obs_names_set = model.raycast_obs_names_set
    self.has_raycast = model.has_raycast
    self._share_raycast_encoder = model.share_raycast_encoder
    self._my_raycast_names = list(model.my_raycast_names)

    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    if self.has_raycast:
      if self._share_raycast_encoder:
        self.raycast_encoder = copy.deepcopy(model.raycast_encoder)
      else:
        self.raycast_encoders = copy.deepcopy(model.raycast_encoders)
    self.mlp = copy.deepcopy(model.mlp)
    if model.distribution is not None:
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """ONNX forward inference graph.

    ONNX 前向计算图：
    1. 依据预存的切片长度，将输入的单一连续大张量分割为本体观测与多路光线点阵。
    2. 对本体观测执行均值方差归一化。
    3. 各路光线点阵分别通过 CNN / 1D-Conv 时空编码器。
    4. 拼接所有特征后输入 MLP，输出确定性机器人关节位移目标。
    """
    # Split flat tensor back into per-group slices
    # 步骤 1：按组切分扁平张量
    base_parts: list[torch.Tensor] = []
    raycast_obs_list: list[torch.Tensor] = []
    offset = 0
    for group in self.obs_groups:
      dim = self.obs_group_dims[group]
      obs_slice = x[:, offset : offset + dim]
      offset += dim
      if group in self.raycast_obs_names_set:
        raycast_obs_list.append(obs_slice)
      else:
        base_parts.append(obs_slice)

    # 步骤 2：本体观测归一化
    base_obs = torch.cat(base_parts, dim=-1)
    base_normalized = self.obs_normalizer(base_obs)

    # 步骤 3：光线感知特征编码与时空融合
    if self.has_raycast and raycast_obs_list:
      if self._share_raycast_encoder:
        latents = [self.raycast_encoder(rc) for rc in raycast_obs_list]
      else:
        latents = [
          self.raycast_encoders[name](rc)
          for name, rc in zip(self._my_raycast_names, raycast_obs_list, strict=True)
        ]
      raycast_latent = torch.cat(latents, dim=-1)
      combined = torch.cat([base_normalized, raycast_latent], dim=-1)
    else:
      combined = base_normalized

    # 步骤 4：主干 MLP 映射与确定性动作输出
    out = self.mlp(combined)
    return self.deterministic_output(out)

  def get_dummy_inputs(self) -> tuple[torch.Tensor]:
    """Generate dummy input tensor for torch.onnx.export graph tracing."""
    return (torch.zeros(1, self.input_size),)

  @property
  def input_names(self) -> list[str]:
    """ONNX model input node name."""
    return ["obs"]

  @property
  def output_names(self) -> list[str]:
    """ONNX model output node name."""
    return ["actions"]
