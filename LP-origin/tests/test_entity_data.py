r"""Tests for EntityData / 实体数据（EntityData）测试.

本测试模块验证实体数据缓冲区（EntityData）的核心交互与坐标变换机制：
- 根节点速度读写的世界坐标系回环一致性（World Frame Roundtrip）；
- 根节点角速度的世界坐标系与局部刚体坐标系之间的精确转换：
  $$\boldsymbol{\omega}_b = \mathbf{q}^{-1} \boldsymbol{\omega}_w \mathbf{q}$$
- 基于当前动力学广义坐标 `qpos` 变换速度（避免依赖未 forward 的过期 `xquat` 缓存）；
- 前向动力学推进 `sim.forward()` 对感知数据属性的时序同步必要性；
- 各类物理状态张量维度（Pose, Velocity, COM 等）的形状合规性；
- 目标指令缓冲区（joint/tendon targets）在全量或指定环境索引下的清零重置（`clear_state`）。
"""

import mujoco
import pytest
import torch
from conftest import get_test_device

from mjlab.entity import Entity, EntityCfg
from mjlab.sim.sim import Simulation, SimulationCfg

FLOATING_BASE_XML = """
<mujoco>
  <worldbody>
    <body name="object" pos="0 0 1">
      <freejoint name="free_joint"/>
      <geom name="object_geom" type="box" size="0.1 0.1 0.1" rgba="0.3 0.3 0.8 1" mass="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture(scope="module")
def device():
  """Test device fixture / 测试设备 Fixture."""
  return get_test_device()


def create_floating_base_entity():
  """Create a floating-base entity.
  
  创建带有自由度铰链的浮动基座实体。
  """
  cfg = EntityCfg(spec_fn=lambda: mujoco.MjSpec.from_string(FLOATING_BASE_XML))
  return Entity(cfg)


def initialize_entity_with_sim(entity, device, num_envs=1):
  """Initialize an entity with a simulation.
  
  编译模型并初始化多环境仿真与实体数据结构。
  """
  model = entity.compile()
  sim_cfg = SimulationCfg()
  sim = Simulation(num_envs=num_envs, cfg=sim_cfg, model=model, device=device)
  entity.initialize(model, sim.model, sim.data, device)
  return entity, sim


def test_root_velocity_world_frame_roundtrip(device):
  """Test reading and writing root velocity is a no-op (world frame).

  Verifies that the API is consistent: if you write a velocity, read it
  back, and write it again, you get the same result. This ensures no
  unintended transformations happen in the read/write cycle.

  测试世界坐标系下根节点速度的读写回环一致性，确保写入与重读无额外漂移或转换误差。
  """
  entity = create_floating_base_entity()
  entity, sim = initialize_entity_with_sim(entity, device)

  pose = torch.tensor([0.0, 0.0, 1.0, 0.6, 0.2, 0.3, 0.7141], device=device).unsqueeze(
    0
  )
  entity.write_root_link_pose_to_sim(pose)

  vel_w = torch.tensor([1.0, 0.5, 0.0, 0.0, 0.3, 0.1], device=device).unsqueeze(0)
  entity.write_root_link_velocity_to_sim(vel_w)
  sim.forward()

  vel_w_read = entity.data.root_link_vel_w.clone()
  assert torch.allclose(vel_w_read, vel_w, atol=1e-4)

  # Write back read velocity and forward / 写回读取的速度并推进仿真
  entity.write_root_link_velocity_to_sim(vel_w_read)
  sim.forward()
  vel_w_after = entity.data.root_link_vel_w

  assert torch.allclose(vel_w_after, vel_w_read, atol=1e-4)


def test_root_velocity_frame_conversion(device):
  r"""Test angular velocity converts from world to body frame internally.

  The API accepts angular velocity in world frame, but MuJoCo's qvel
  stores it in body frame. This test verifies the conversion happens
  correctly by checking qvel directly.

  测试根节点角速度坐标系转换：API 接收世界系角速度 $\boldsymbol{\omega}_w$，
  内部自动通过逆四元数转换为刚体局部坐标系 $\boldsymbol{\omega}_b = \mathbf{q}^* \boldsymbol{\omega}_w \mathbf{q}$ 写入 MuJoCo qvel。
  """
  from mjlab.utils.lab_api.math import (
    quat_apply_inverse,
  )

  entity = create_floating_base_entity()
  entity, sim = initialize_entity_with_sim(entity, device)

  quat_w = torch.tensor([0.6, 0.2, 0.3, 0.7141], device=device).unsqueeze(0)
  pose = torch.cat([torch.zeros(1, 3, device=device), quat_w], dim=-1)
  entity.write_root_link_pose_to_sim(pose)

  lin_vel_w = torch.tensor([1.0, 0.5, 0.2], device=device).unsqueeze(0)
  ang_vel_w = torch.tensor([0.1, 0.2, 0.3], device=device).unsqueeze(0)
  vel_w = torch.cat([lin_vel_w, ang_vel_w], dim=-1)
  entity.write_root_link_velocity_to_sim(vel_w)

  v_slice = entity.data.indexing.free_joint_v_adr
  qvel = sim.data.qvel[:, v_slice]

  # Linear velocity is in world frame / 线速度直接存储于 qvel
  assert torch.allclose(qvel[:, :3], lin_vel_w, atol=1e-5)

  # Angular velocity is converted to body frame / 角速度转换为局部坐标系存储于 qvel
  expected_ang_vel_b = quat_apply_inverse(quat_w, ang_vel_w)
  assert torch.allclose(qvel[:, 3:], expected_ang_vel_b, atol=1e-5)


def test_write_velocity_uses_qpos_not_xquat(device):
  """Test write_root_velocity uses qpos (not stale xquat).

  Writing pose then velocity without forward() must work. This would fail
  if write_root_velocity used xquat (stale) instead of qpos (current).

  测试写入根速度时直接从当前 qpos 读取位姿四元数，避免在未调用 forward() 前使用过期的 xquat 缓存。
  """
  entity = create_floating_base_entity()
  entity, sim = initialize_entity_with_sim(entity, device)

  initial_pose = torch.tensor(
    [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], device=device
  ).unsqueeze(0)
  entity.write_root_link_pose_to_sim(initial_pose)
  sim.forward()  # xquat now has identity orientation / xquat 当前为单位四元数

  # Write different orientation without forward() - xquat stale, qpos current
  # 写入新的朝向但暂不调用 forward()：此时 xquat 过期但 qpos 处于最新状态
  new_pose = torch.tensor(
    [0.0, 0.0, 1.0, 0.707, 0.0, 0.707, 0.0], device=device
  ).unsqueeze(0)
  vel_w = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=device).unsqueeze(0)

  entity.write_root_link_pose_to_sim(new_pose)
  entity.write_root_link_velocity_to_sim(vel_w)

  sim.forward()
  vel_w_read = entity.data.root_link_vel_w

  assert torch.allclose(vel_w_read, vel_w, atol=1e-4)


def test_read_requires_forward_to_be_current(device):
  """Test read properties are stale until forward() is called.

  Demonstrates why event order matters and why forward() is needed
  between writes and reads.

  测试属性读取在调用 forward() 之前保持旧状态，展示前向动力学计算在读写交互中的同步作用。
  """
  entity = create_floating_base_entity()
  entity, sim = initialize_entity_with_sim(entity, device)

  sim.forward()
  initial_pose = entity.data.root_link_pose_w.clone()

  new_pose = torch.tensor(
    [1.0, 2.0, 3.0, 0.707, 0.0, 0.707, 0.0], device=device
  ).unsqueeze(0)
  entity.write_root_link_pose_to_sim(new_pose)

  # Read without forward returns stale pose / 未 forward 前读取到的仍为旧位姿
  stale_pose = entity.data.root_link_pose_w
  assert torch.allclose(stale_pose, initial_pose, atol=1e-5)

  # Calling forward synchronizes kinematics / forward 调用后完成正向运动学计算并同步最新位姿
  sim.forward()
  current_pose = entity.data.root_link_pose_w
  assert torch.allclose(current_pose, new_pose, atol=1e-4)
  assert not torch.allclose(current_pose, initial_pose, atol=1e-4)


@pytest.mark.parametrize(
  "property_name,expected_shape",
  [
    # Root properties / 根节点属性张量
    ("root_link_pose_w", (1, 7)),
    ("root_link_pos_w", (1, 3)),
    ("root_link_quat_w", (1, 4)),
    ("root_link_vel_w", (1, 6)),
    ("root_link_lin_vel_w", (1, 3)),
    ("root_link_ang_vel_w", (1, 3)),
    ("root_com_pose_w", (1, 7)),
    ("root_com_pos_w", (1, 3)),
    ("root_com_quat_w", (1, 4)),
    ("root_com_vel_w", (1, 6)),
    ("root_com_lin_vel_w", (1, 3)),
    ("root_com_ang_vel_w", (1, 3)),
    # Body properties (we only have 1 body in this test) / 刚体属性张量
    ("body_link_pose_w", (1, 1, 7)),
    ("body_link_pos_w", (1, 1, 3)),
    ("body_link_quat_w", (1, 1, 4)),
    ("body_link_vel_w", (1, 1, 6)),
    ("body_com_pose_w", (1, 1, 7)),
    ("body_com_vel_w", (1, 1, 6)),
  ],
)
def test_entity_data_properties_accessible(device, property_name, expected_shape):
  """Test that all EntityData properties can be accessed without errors.
  
  参数化测试 EntityData 中所有根节点与刚体属性的张量维度正确性与可访问性。
  """
  entity = create_floating_base_entity()
  entity, sim = initialize_entity_with_sim(entity, device)

  sim.forward()

  value = getattr(entity.data, property_name)
  assert value.shape == expected_shape, f"{property_name} has unexpected shape"


def test_entity_data_reset_clears_all_targets(device):
  """Test that EntityData.clear_state() zeros out all target buffers.
  
  测试 EntityData.clear_state() 能够将关节与腱绳的所有目标控制缓冲区全量清零。
  """
  from pathlib import Path

  from mjlab.actuator.actuator import TransmissionType
  from mjlab.actuator.builtin_actuator import BuiltinMotorActuatorCfg
  from mjlab.entity import EntityArticulationInfoCfg

  xml_path = Path(__file__).parent / "fixtures" / "tendon_finger.xml"

  cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_file(str(xml_path)),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        BuiltinMotorActuatorCfg(
          target_names_expr=("finger_tendon",),
          transmission_type=TransmissionType.TENDON,
          effort_limit=10.0,
        ),
      )
    ),
  )
  entity = Entity(cfg)
  entity, sim = initialize_entity_with_sim(entity, device, num_envs=4)

  # Fill targets with non-zero values / 填充非零测试数据
  entity.data.joint_pos_target[:] = 1.0
  entity.data.joint_vel_target[:] = 2.0
  entity.data.joint_effort_target[:] = 3.0
  entity.data.tendon_len_target[:] = 4.0
  entity.data.tendon_vel_target[:] = 5.0
  entity.data.tendon_effort_target[:] = 6.0

  # Clear all states / 清除全部环境状态
  entity.data.clear_state()

  # Verify all are zeroed / 验证全量归零
  assert torch.all(entity.data.joint_pos_target == 0.0)
  assert torch.all(entity.data.joint_vel_target == 0.0)
  assert torch.all(entity.data.joint_effort_target == 0.0)
  assert torch.all(entity.data.tendon_len_target == 0.0)
  assert torch.all(entity.data.tendon_vel_target == 0.0)
  assert torch.all(entity.data.tendon_effort_target == 0.0)


def test_entity_data_reset_partial_envs(device):
  """Test that EntityData.clear_state() can reset specific environments.
  
  测试 EntityData.clear_state(env_ids) 仅对指定环境索引切片执行清零，其余环境保持原状。
  """
  from pathlib import Path

  from mjlab.actuator.actuator import TransmissionType
  from mjlab.actuator.builtin_actuator import BuiltinMotorActuatorCfg
  from mjlab.entity import EntityArticulationInfoCfg

  xml_path = Path(__file__).parent / "fixtures" / "tendon_finger.xml"

  cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_file(str(xml_path)),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        BuiltinMotorActuatorCfg(
          target_names_expr=("finger_tendon",),
          transmission_type=TransmissionType.TENDON,
          effort_limit=10.0,
        ),
      )
    ),
  )
  entity = Entity(cfg)
  entity, sim = initialize_entity_with_sim(entity, device, num_envs=4)

  entity.data.tendon_len_target[:] = 7.0
  entity.data.tendon_vel_target[:] = 8.0
  entity.data.tendon_effort_target[:] = 9.0

  # Reset only environments 1 and 3 / 仅重置环境 1 和 3
  env_ids = torch.tensor([1, 3], device=device)
  entity.data.clear_state(env_ids)

  # Check envs 0 and 2 retained values, 1 and 3 are zeroed
  # 验证环境 0 和 2 保留原值，环境 1 和 3 成功归零
  assert torch.all(entity.data.tendon_len_target[0] == 7.0)
  assert torch.all(entity.data.tendon_len_target[1] == 0.0)
  assert torch.all(entity.data.tendon_len_target[2] == 7.0)
  assert torch.all(entity.data.tendon_len_target[3] == 0.0)

  assert torch.all(entity.data.tendon_vel_target[0] == 8.0)
  assert torch.all(entity.data.tendon_vel_target[1] == 0.0)
  assert torch.all(entity.data.tendon_vel_target[2] == 8.0)
  assert torch.all(entity.data.tendon_vel_target[3] == 0.0)

  assert torch.all(entity.data.tendon_effort_target[0] == 9.0)
  assert torch.all(entity.data.tendon_effort_target[1] == 0.0)
  assert torch.all(entity.data.tendon_effort_target[2] == 9.0)
  assert torch.all(entity.data.tendon_effort_target[3] == 0.0)
