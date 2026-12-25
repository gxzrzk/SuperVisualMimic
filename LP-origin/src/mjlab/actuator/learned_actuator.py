"""Learned neural network actuator models for Sim2Real dynamics gap reduction.

基于神经网络 (MLP) 学习的执行器动力学模型（缩小 Sim2Real 差距）：
- ``LearnedMlpActuatorCfg``: 神经网络执行器配置（TorchScript 模型文件路径、位置误差/速度/力矩缩放系数、时序窗口历史长度 history_length）；
- ``LearnedMlpActuator``: 基于历史位置误差 $e_q = q_{des} - q$ 与关节转速 $\dot{q}$，
  通过预训练神经网络推理非线性关节力矩输出，并经过直流电机饱和模型截断。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg
from mjlab.utils.buffers import CircularBuffer

if TYPE_CHECKING:
  from mjlab.entity import Entity


@dataclass(kw_only=True)
class LearnedMlpActuatorCfg(DcMotorActuatorCfg):
  """Configuration for MLP-based learned actuator model.

  基于 MLP 的学习型执行器配置：
  利用从真实物理样机中离线采集的关节指令与时序轨迹数据，训练出映射关节非线性摩擦、
  减速机背隙弹性滞环及传动时滞的神经网络模型（以 TorchScript 格式导出加载）。
  输入为历史滑动窗口内的位置误差与速度序列。
  """

  network_file: str
  """Path to the TorchScript file containing the trained MLP model. / 训练好的 TorchScript 神经网络权重文件路径。"""

  pos_scale: float
  """Scaling factor for joint position error inputs to the network. / 关节位置误差输入网络前的归一化缩放系数。"""

  vel_scale: float
  """Scaling factor for joint velocity inputs to the network. / 关节转速输入网络前的归一化缩放系数。"""

  torque_scale: float
  """Scaling factor for torque outputs from the network. / 网络输出力矩反归一化缩放系数。"""

  input_order: Literal["pos_vel", "vel_pos"] = "pos_vel"
  """Order of inputs to the network ('pos_vel' or 'vel_pos'). / 喂入网络的特征时序拼接顺序。"""

  history_length: int = 3
  """Number of timesteps of history to use as network inputs.

  历史滑动窗口长度：例如 history_length=3 表示输入当前时间步加前 2 个时间步的数据（共 3 帧）。
  """

  # 学习型执行器不使用传统 PD 控制器的刚度与阻尼 / Zero out stiffness & damping
  stiffness: float = 0.0
  damping: float = 0.0

  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> LearnedMlpActuator:
    """Build LearnedMlpActuator instance. / 构建学习型执行器实例。"""
    return LearnedMlpActuator(self, entity, target_ids, target_names)


class LearnedMlpActuator(DcMotorActuator[LearnedMlpActuatorCfg]):
  """MLP-based learned actuator with joint history.

  带关节时序历史特征的多层感知机 (MLP) 学习型执行器：
  内部通过两个循环环形缓冲区 (CircularBuffer) 维护最近 $H$ 步的关节位置误差与速度，
  将其拼接缩放后输入 TorchScript 神经网络计算力矩，
  最后通过父类 ``DcMotorActuator`` 的物理限幅曲线执行力矩饱和截断。
  """

  def __init__(
    self,
    cfg: LearnedMlpActuatorCfg,
    entity: Entity,
    target_ids: list[int],
    target_names: list[str],
  ) -> None:
    super().__init__(cfg, entity, target_ids, target_names)
    self.network: torch.jit.ScriptModule | None = None
    self._pos_error_history: CircularBuffer | None = None
    self._vel_history: CircularBuffer | None = None

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    """Load TorchScript model and initialize circular history buffers.

    编译后初始化：加载 TorchScript 神经网络权重文件并置为 eval 模式，
    同时初始化位置误差与速度的循环滑动缓冲区。
    """
    super().initialize(mj_model, model, data, device)

    # 加载已训练的 TorchScript 模型权重 / Load the trained network
    self.network = torch.jit.load(self.cfg.network_file, map_location=device)
    assert self.network is not None
    self.network.eval()

    # 创建环形时序历史缓存 / Create history buffers
    num_envs = data.nworld

    self._pos_error_history = CircularBuffer(
      max_len=self.cfg.history_length,
      batch_size=num_envs,
      device=device,
    )
    self._vel_history = CircularBuffer(
      max_len=self.cfg.history_length,
      batch_size=num_envs,
      device=device,
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Reset history buffers for specified environments.

    重置指定环境的位置误差与速度时序滑动缓冲区。
    """
    assert self._pos_error_history is not None
    assert self._vel_history is not None

    if env_ids is None:
      self._pos_error_history.reset()
      self._vel_history.reset()
    elif isinstance(env_ids, slice):
      batch_size = self._pos_error_history.batch_size
      indices = list(range(*env_ids.indices(batch_size)))
      self._pos_error_history.reset(indices)
      self._vel_history.reset(indices)
    else:
      self._pos_error_history.reset(env_ids)
      self._vel_history.reset(env_ids)

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    """Compute actuator torques using the learned MLP model.

    根据时序历史通过神经网络推理执行器力矩：
    1. 计算当前位置误差 $e_q = q_{des} - q$，与当前速度 $\dot{q}$ 压入环形历史缓冲区；
    2. 提取最近 $H$ 步时序特征，重组并施加输入缩放比例；
    3. 在推理模式下执行前向传播；
    4. 反归一化力矩并应用直流电机转矩-转速包络截断。

    Args:
      cmd: High-level actuator command containing targets and current state. / 高级控制指令。

    Returns:
      计算得到的关节力矩张量 (num_envs, num_joints)。
    """
    assert self.network is not None
    assert self._pos_error_history is not None
    assert self._vel_history is not None
    assert self._joint_vel_clipped is not None

    # 更新时序滑动缓冲区 / Update history buffers
    pos_error = cmd.position_target - cmd.pos
    self._pos_error_history.append(pos_error)
    self._vel_history.append(cmd.vel)

    # 记录速度用于父类直流电机饱和截断
    self._joint_vel_clipped[:] = cmd.vel

    num_envs = cmd.pos.shape[0]
    num_joints = cmd.pos.shape[1]

    # 提取从当前步到前 (history_length - 1) 步的时序历史
    pos_inputs = [
      self._pos_error_history[lag] for lag in range(self.cfg.history_length)
    ]
    vel_inputs = [self._vel_history[lag] for lag in range(self.cfg.history_length)]

    # 沿特征维堆叠: (num_envs, num_joints, history_length)
    pos_stacked = torch.stack(pos_inputs, dim=2)
    vel_stacked = torch.stack(vel_inputs, dim=2)

    # 展平为网络输入格式: (num_envs * num_joints, num_history_steps)
    pos_flat = pos_stacked.reshape(num_envs * num_joints, -1)
    vel_flat = vel_stacked.reshape(num_envs * num_joints, -1)

    # 按指定顺序拼接并缩放网络输入特征 / Scale and concatenate inputs
    if self.cfg.input_order == "pos_vel":
      network_input = torch.cat(
        [pos_flat * self.cfg.pos_scale, vel_flat * self.cfg.vel_scale], dim=1
      )
    elif self.cfg.input_order == "vel_pos":
      network_input = torch.cat(
        [vel_flat * self.cfg.vel_scale, pos_flat * self.cfg.pos_scale], dim=1
      )
    else:
      raise ValueError(
        f"Invalid input order: {self.cfg.input_order}. Must be 'pos_vel' or 'vel_pos'."
      )

    # 禁用梯度执行神经网络前向推理 / Run network inference
    with torch.inference_mode():
      torques_flat = self.network(network_input)

    # 重塑并反归一化输出力矩 / Reshape and scale output torques
    computed_torques = torques_flat.reshape(num_envs, num_joints)
    computed_torques = computed_torques * self.cfg.torque_scale

    # 应用直流电机转矩-转速特性与持续热限制物理截断 / Clip using DC motor limits
    return self._clip_effort(computed_torques)
