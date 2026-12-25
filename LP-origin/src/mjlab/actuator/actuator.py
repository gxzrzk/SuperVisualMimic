"""Base actuator interface and transmission definitions.

执行器抽象基类与传动机构规范：
- ``TransmissionType``: 传动类型枚举（关节 ``JOINT``、肌腱 ``TENDON``、标记点 ``SITE``）；
- ``ActuatorCfg``: 执行器配置抽象基类（支持正则目标选择、转子电枢惯量 armature、摩擦损耗 frictionloss）；
- ``ActuatorCmd``: 高级控制指令数据容器（包含目标位置/速度/力矩以及当前位姿/速度）；
- ``Actuator``: 执行器核心抽象基类，规范了 MjSpec 注入 (`edit_spec`)、全局/局部控制通道索引映射 (`initialize`)、
  状态指令解包 (`get_command`) 以及底层控制量计算 (`compute`)。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Generic, TypeVar

import mujoco
import mujoco_warp as mjwarp
import torch

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.entity.data import EntityData

ActuatorCfgT = TypeVar("ActuatorCfgT", bound="ActuatorCfg")


class TransmissionType(str, Enum):
  """Transmission types for actuators.

  执行器动力学传动机构类型：
  - ``JOINT``: 旋转或滑动关节驱动；
  - ``TENDON``: 空间传动绳索/肌腱驱动；
  - ``SITE``: 笛卡尔标记点空间力驱动。
  """

  JOINT = "joint"
  TENDON = "tendon"
  SITE = "site"


@dataclass(kw_only=True)
class ActuatorCfg(ABC):
  """Base configuration for an actuator group.

  执行器分组配置抽象基类：
  定义受该执行器组控制的目标集合、传动方式、等效转子电枢惯量与干摩擦力。
  """

  target_names_expr: tuple[str, ...]
  """Targets that are part of this actuator group (names or regex expressions).

  属于该执行器分组的目标名称或正则表达式元组（根据 transmission_type 解释为关节、肌腱或 site 名称）。
  """

  transmission_type: TransmissionType = TransmissionType.JOINT
  """Transmission type. Defaults to JOINT. / 传动机构类型（默认为关节）。"""

  armature: float = 0.0
  """Reflected rotor inertia in kg*m^2.

  折算至关节端的电机转子等效电枢转动惯量 ($I_{rotor} \cdot r_{gear}^2$)。
  """

  frictionloss: float = 0.0
  """Friction loss force limit.

  与负载和速度无关的恒定干摩擦/阻尼力矩上限（库仑摩擦力矩）。
  """

  def __post_init__(self) -> None:
    """Validate physical parameters. / 校验物理量非负性与传动约束。"""
    assert self.armature >= 0.0, "armature must be non-negative."
    assert self.frictionloss >= 0.0, "frictionloss must be non-negative."
    if self.transmission_type == TransmissionType.SITE:
      if self.armature > 0.0 or self.frictionloss > 0.0:
        raise ValueError(
          f"{self.__class__.__name__}: armature and frictionloss are not supported for "
          "SITE transmission type."
        )

  @abstractmethod
  def build(
    self, entity: Entity, target_ids: list[int], target_names: list[str]
  ) -> Actuator:
    """Build actuator runtime instance.

    根据配置构建具体的执行器运行时实例。

    Args:
      entity: Entity this actuator belongs to. / 所属的机器人实体。
      target_ids: Local target indices within the entity. / 实体内部的目标索引列表。
      target_names: Target names corresponding to target_ids. / 对应的目标名称列表。

    Returns:
      Actuator instance. / 执行器实例。
    """
    raise NotImplementedError


@dataclass
class ActuatorCmd:
  """High-level actuator command with targets and current state.

  高级执行器控制指令与实时状态数据容器：
  传递至执行器的 ``compute()`` 方法，用于生成底层关节力矩或控制信号。
  所有张量形状均为 ``(num_envs, num_targets)``。
  """

  position_target: torch.Tensor
  """Desired positions (joint positions, tendon lengths, or site positions). / 期望目标位置/角度。"""
  velocity_target: torch.Tensor
  """Desired velocities (joint velocities, tendon velocities, or site velocities). / 期望目标速度。"""
  effort_target: torch.Tensor
  """Feedforward effort (torques or forces). / 前馈力矩或力。"""
  pos: torch.Tensor
  """Current positions from simulation. / 仿真器当前实际位置/角度。"""
  vel: torch.Tensor
  """Current velocities from simulation. / 仿真器当前实际速度。"""


class Actuator(ABC, Generic[ActuatorCfgT]):
  """Base actuator interface.

  执行器核心抽象基类：
  规范了传动目标映射、底层控制信号计算 (`compute`) 与状态时步更新 (`update`/`reset`)。
  """

  def __init__(
    self,
    cfg: ActuatorCfgT,
    entity: Entity,
    target_ids: list[int],
    target_names: list[str],
  ) -> None:
    """Initialize Actuator. / 初始化执行器。"""
    self.cfg = cfg
    self.entity = entity
    self._target_ids_list = target_ids
    self._target_names = target_names
    self._target_ids: torch.Tensor | None = None
    self._ctrl_ids: torch.Tensor | None = None
    self._global_ctrl_ids: torch.Tensor | None = None
    self._mjs_actuators: list[mujoco.MjsActuator] = []
    self._site_zeros: torch.Tensor | None = None

  @property
  def target_ids(self) -> torch.Tensor:
    """Local indices of targets controlled by this actuator.

    受该执行器控制的目标在实体内部的局部索引张量。
    """
    assert self._target_ids is not None
    return self._target_ids

  @property
  def target_names(self) -> list[str]:
    """Names of targets controlled by this actuator. / 受控目标名称列表。"""
    return self._target_names

  @property
  def transmission_type(self) -> TransmissionType:
    """Transmission type of this actuator. / 执行器传动类型。"""
    return self.cfg.transmission_type

  @property
  def ctrl_ids(self) -> torch.Tensor:
    """Local indices of control inputs within the entity.

    在所属实体控制向量中的局部通道索引。
    """
    assert self._ctrl_ids is not None
    return self._ctrl_ids

  @property
  def global_ctrl_ids(self) -> torch.Tensor:
    """Global indices of control inputs in the compiled MuJoCo model.

    在全局 MuJoCo 模型原生 ``data.ctrl`` 缓冲区中的全局索引。
    """
    assert self._global_ctrl_ids is not None
    return self._global_ctrl_ids

  @abstractmethod
  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    """Edit the MjSpec to add actuators before compilation.

    在模型编译前向实体的 MjSpec 中插入执行器元素：
    子类在此方法中配置电动机类型、增益比例以及物理限幅。
    """
    raise NotImplementedError

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    """Initialize the actuator after model compilation.

    模型编译后初始化：建立全局/局部控制索引张量，分配 SITE 传动的常量零张量。
    """
    del mj_model, model  # Unused.
    self._target_ids = torch.tensor(
      self._target_ids_list, dtype=torch.long, device=device
    )
    global_ctrl_ids_list = [act.id for act in self._mjs_actuators]
    self._global_ctrl_ids = torch.tensor(
      global_ctrl_ids_list, dtype=torch.long, device=device
    )
    entity_ctrl_ids = self.entity.indexing.ctrl_ids
    global_to_local = {gid.item(): i for i, gid in enumerate(entity_ctrl_ids)}
    self._ctrl_ids = torch.tensor(
      [global_to_local[gid] for gid in global_ctrl_ids_list],
      dtype=torch.long,
      device=device,
    )

    # 预分配零张量避免运行时分配 / Pre-allocate zeros for SITE transmission
    if self.transmission_type == TransmissionType.SITE:
      nenvs = data.nworld
      ntargets = len(self._target_ids_list)
      self._site_zeros = torch.zeros((nenvs, ntargets), device=device)

  def get_command(self, data: EntityData) -> ActuatorCmd:
    """Extract command data for this actuator from entity data.

    从实体综合状态数据中提取当前执行器分组所需的目标与反馈值。
    """
    if self.transmission_type == TransmissionType.JOINT:
      return ActuatorCmd(
        position_target=data.joint_pos_target[:, self.target_ids],
        velocity_target=data.joint_vel_target[:, self.target_ids],
        effort_target=data.joint_effort_target[:, self.target_ids],
        pos=data.joint_pos[:, self.target_ids],
        vel=data.joint_vel[:, self.target_ids],
      )
    elif self.transmission_type == TransmissionType.TENDON:
      return ActuatorCmd(
        position_target=data.tendon_len_target[:, self.target_ids],
        velocity_target=data.tendon_vel_target[:, self.target_ids],
        effort_target=data.tendon_effort_target[:, self.target_ids],
        pos=data.tendon_len[:, self.target_ids],
        vel=data.tendon_vel[:, self.target_ids],
      )
    elif self.transmission_type == TransmissionType.SITE:
      assert self._site_zeros is not None
      return ActuatorCmd(
        position_target=self._site_zeros,
        velocity_target=self._site_zeros,
        effort_target=data.site_effort_target[:, self.target_ids],
        pos=self._site_zeros,
        vel=self._site_zeros,
      )
    else:
      raise ValueError(f"Unknown transmission type: {self.transmission_type}")

  @abstractmethod
  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    """Compute low-level actuator control signal from high-level commands.

    根据高级控制指令与关节物理反馈计算输入到 MuJoCo 底层的实际控制信号：
    形状为 ``(num_envs, num_actuators)``。
    """
    raise NotImplementedError

  # Optional methods. / 可选重载生命周期方法

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Reset actuator state for specified environments.

    重置指定环境的执行器内部状态（如滤波历史、时滞队列等）。
    """
    del env_ids  # Unused in base.

  def update(self, dt: float) -> None:
    """Update actuator state after a simulation step.

    物理仿真推进一步后的后处理（如更新内部一阶电机滤波器或网络步长）。
    """
    del dt  # Unused in base.
