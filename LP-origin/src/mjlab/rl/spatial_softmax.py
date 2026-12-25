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

"""CNN with a spatial softmax layer for visual feature extraction.

空间 Softmax 视觉特征提取模块。
通过将卷积特征图转换为二维空间连续期望坐标（Soft-Argmax），保留图像中障碍物或地标的关键几何位置信息：
$$w_{cij} = \frac{\exp(f_{cij} / T)}{\sum_{i', j'} \exp(f_{ci'j'} / T)}, \quad \hat{x}_c = \sum_{i, j} w_{cij} x_{ij}, \quad \hat{y}_c = \sum_{i, j} w_{cij} y_{ij}$$
相比传统全局平均池化 (Global Average Pooling) 或直接全连接展平，能有效避免空间几何结构信息的丢失，
特别适用于导航避障 (Obstacle Avoidance) 与视觉伺服策略网络。
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from rsl_rl.models.cnn_model import CNNModel
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import CNN
from tensordict import TensorDict


class SpatialSoftmax(nn.Module):
  """Spatial soft-argmax over feature maps.

  特征图空间可微 Soft-Argmax 层。
  给定输入特征图 $(B, C, H, W)$，对每个通道在空间维度 $(H, W)$ 上进行归一化 Softmax，
  计算在归一化坐标网格 $[-1, 1]$ 上的加权空间期望坐标 $(\hat{x}, \hat{y})$，
  输出形状为 $(B, C \times 2)$ 的连续关键点坐标向量。

  Args:
    height: Height of the input feature maps. / 输入特征图的高度 H。
    width: Width of the input feature maps. / 输入特征图的宽度 W。
    temperature: Temperature for the spatial softmax. Lower values produce sharper
      distributions. / 空间 Softmax 温度系数 T。较低的值使特征响应分布更尖锐。
  """

  def __init__(self, height: int, width: int, temperature: float = 1.0) -> None:
    super().__init__()
    # Create normalised coordinate grids in [-1, 1] / 构建在 [-1, 1] 区间均匀分布的归一化空间坐标网格
    pos_x, pos_y = torch.meshgrid(
      torch.linspace(-1.0, 1.0, height),
      torch.linspace(-1.0, 1.0, width),
      indexing="ij",
    )
    # Register as buffers so they move with the module's device / 注册为不需要梯度的不可训练缓冲区，自动跟随设备迁移
    self.register_buffer("pos_x", pos_x.reshape(1, 1, -1))
    self.register_buffer("pos_y", pos_y.reshape(1, 1, -1))
    self.temperature = temperature

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Compute spatial soft-argmax.

    执行前向空间 Soft-Argmax 计算。

    Args:
      x: Feature maps of shape ``(B, C, H, W)``. / 输入卷积特征图，形状为 (B, C, H, W)。

    Returns:
      Keypoint coordinates of shape ``(B, C * 2)``. / 空间关键点坐标，形状为 (B, C * 2)。
    """
    B, C, H, W = x.shape
    # Flatten spatial dims: (B, C, H*W) / 展平二维空间像素为一维序列
    features = x.reshape(B, C, -1)
    # Spatial softmax / 空间归一化概率分布计算
    weights = torch.softmax(features / self.temperature, dim=-1)
    # Expected coordinates / 加权求和获取各通道的连续期望坐标
    pos_x: torch.Tensor = self.pos_x  # type: ignore[assignment]
    pos_y: torch.Tensor = self.pos_y  # type: ignore[assignment]
    expected_x = (weights * pos_x).sum(dim=-1)
    expected_y = (weights * pos_y).sum(dim=-1)
    # Interleave: (B, C*2) / 堆叠交叉排列生成连续平坦向量 (B, C * 2)
    return torch.stack([expected_x, expected_y], dim=-1).reshape(B, C * 2)


class SpatialSoftmaxCNN(nn.Module):
  """CNN encoder with spatial-softmax pooling.

  集成空间 Softmax 池化的卷积特征编码器。
  封装 RSL-RL 库中的标准 ``CNN``（配置为不进行全局池化且不直接展平），
  其输出接入 :class:`SpatialSoftmax` 层。
  对外暴露与标准 ``CNN`` 一致的属性接口：:attr:`output_dim` 与 :attr:`output_channels`。

  Args:
    input_dim: ``(H, W)`` of the input images. / 输入图像分辨率 (H, W)。
    input_channels: Number of input channels. / 输入图像通道数。
    temperature: Temperature for the spatial softmax. / 空间 Softmax 温度系数。
    **cnn_kwargs: Remaining keyword arguments forwarded to ``rsl_rl.modules.CNN``.
                  转发给 RSL-RL CNN 的其它卷积网络超参数。
  """

  def __init__(
    self,
    input_dim: tuple[int, int],
    input_channels: int,
    temperature: float = 1.0,
    **cnn_kwargs: Any,
  ) -> None:
    super().__init__()
    # Override pooling/flatten — spatial softmax replaces these
    # 移除默认的全局池化与展平参数，由后续 SpatialSoftmax 层接管
    cnn_kwargs.pop("global_pool", None)
    cnn_kwargs.pop("flatten", None)
    self.cnn = CNN(
      input_dim=input_dim,
      input_channels=input_channels,
      global_pool="none",
      flatten=False,
      **cnn_kwargs,
    )
    # cnn.output_dim is (H, W) when flatten=False
    out_h, out_w = self.cnn.output_dim  # type: ignore[misc]
    num_channels: int = self.cnn.output_channels  # type: ignore[assignment]
    self.spatial_softmax = SpatialSoftmax(out_h, out_w, temperature)
    self._output_dim = num_channels * 2

  @property
  def output_dim(self) -> int:
    """Total flattened output dimension (C * 2). / 展平输出特征向量总维度 (C * 2)。"""
    return self._output_dim

  @property
  def output_channels(self) -> None:
    """Always ``None`` (output is flattened keypoints). / 始终为 None（输出已展平为一维关键点向量）。"""
    return None

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Extract features via CNN and apply spatial softmax.

    通过卷积层提取高维特征并应用空间 Softmax 获取几何关键点。
    """
    features = self.cnn(x)
    return self.spatial_softmax(features)


class SpatialSoftmaxCNNModel(CNNModel):
  """CNN model that uses spatial-softmax pooling.

  基于空间 Softmax 的强化学习 CNN 模型实现类。
  直接替代 RSL-RL 原生的 ``rsl_rl.models.CNNModel``。核心差异在于：
  每个二维视觉输入的卷积编码器均使用 :class:`SpatialSoftmaxCNN` 包装，
  自动从配置字典中提取 ``spatial_softmax_temperature`` 并与本体感知 MLP 进行特征拼接。

  Drop-in replacement for ``rsl_rl.models.CNNModel``. The only difference is that each
  CNN encoder is wrapped with :class:`SpatialSoftmaxCNN` instead of a plain ``CNN``.
  """

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    cnn_cfg: dict[str, dict] | dict[str, Any],
    cnns: nn.ModuleDict | None = None,
    hidden_dims: tuple[int] | list[int] = [256, 256, 256],  # noqa: B006
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict[str, Any] | None = None,
  ) -> None:
    # Separate 1D / 2D observation groups (sets self.obs_groups_2d,
    # obs_dims_2d, obs_channels_2d; returns 1D info for MLPModel).
    # 分离一维状态向量与二维网格/图像观测组
    self._get_obs_dim(obs, obs_groups, obs_set)

    if cnns is not None:
      if set(cnns.keys()) != set(self.obs_groups_2d):
        raise ValueError(
          "The 2D observations must be identical for all models sharing CNN encoders."
        )
      print(
        "Sharing CNN encoders between models, the CNN "
        "configurations of the receiving model are ignored."
      )
      _cnns = cnns
    else:
      # Expand a single flat config to per-group configs
      # 若传入平坦单一配置，则自动广播应用至所有二维观测组
      if not all(isinstance(v, dict) for v in cnn_cfg.values()):
        cnn_cfg = {group: cnn_cfg for group in self.obs_groups_2d}
      assert len(cnn_cfg) == len(self.obs_groups_2d), (
        "The number of CNN configurations must match the "
        "number of 2D observation groups."
      )
      _cnns = {}
      for idx, obs_group in enumerate(self.obs_groups_2d):
        group_cfg = dict(cnn_cfg[obs_group])
        group_cfg.pop("spatial_softmax", None)
        temperature = group_cfg.pop("spatial_softmax_temperature", 1.0)
        _cnns[obs_group] = SpatialSoftmaxCNN(
          input_dim=self.obs_dims_2d[idx],
          input_channels=self.obs_channels_2d[idx],
          temperature=temperature,
          **group_cfg,
        )

    self.cnn_latent_dim = 0
    for cnn in _cnns.values():
      if cnn.output_channels is not None:
        raise ValueError(
          "The output of the CNN must be flattened before passing it to the MLP."
        )
      self.cnn_latent_dim += int(cnn.output_dim)  # type: ignore[arg-type]

    # Initialize underlying MLP model for proprioception + visual latents
    # 初始化底层 MLP 模型，将本体感知特征与视觉关键点潜变量拼接后输入
    MLPModel.__init__(
      self,
      obs=obs,
      obs_groups=obs_groups,
      obs_set=obs_set,
      output_dim=output_dim,
      hidden_dims=hidden_dims,
      activation=activation,
      obs_normalization=obs_normalization,
      distribution_cfg=distribution_cfg,
    )

    if isinstance(_cnns, nn.ModuleDict):
      self.cnns = _cnns
    else:
      self.cnns = nn.ModuleDict(_cnns)
