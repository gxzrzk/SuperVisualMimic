r"""Tests for DC motor actuator torque-speed curve (直流电机执行器扭矩-转速特性曲线测试).

本测试模块验证直流电机执行器（DcMotorActuator）的机电动力学限制曲线：
1. 堵转扭矩（Stall torque）：速度为零时输出完整饱和扭矩 $\tau_{\text{sat}}$。
2. 极限转速扭矩（Zero torque at max velocity）：转速达到最大转速限制 $\dot{q}_{\text{max}}$ 时反电动势抵消输出，驱动扭矩降为 0。
3. 线性扭矩-转速外特性曲线（Linear torque-speed curve）：
   $$\tau_{\text{curve}}(\dot{q}) = \tau_{\text{sat}} \left(1 - \frac{|\dot{q}|}{\dot{q}_{\text{max}}}\right)$$
4. 连续输出力矩限制（effort_limit）截断与转折拐点转速（corner velocity）过渡：
   $$\dot{q}_{\text{corner}} = \dot{q}_{\text{max}} \left(1 - \frac{\tau_{\text{limit}}}{\tau_{\text{sat}}}\right)$$
5. 负向转速对称性与参数非法告警校验（effort_limit 为 inf 或超过饱和扭矩时的 UserWarning 警告）。
"""

import pytest
import torch
from conftest import (
  create_entity_with_actuator,
  get_test_device,
  initialize_entity,
  load_fixture_xml,
)

from mjlab.actuator import DcMotorActuatorCfg


@pytest.fixture(scope="module")
def device():
  """返回测试张量运行设备（CPU 或 CUDA）。"""
  return get_test_device()


@pytest.fixture(scope="module")
def robot_xml():
  """加载浮动基座机器人测试 XML 描述。"""
  return load_fixture_xml("floating_base_articulated")


def test_dc_motor_stall_torque(device, robot_xml):
  """DC motor produces full saturation_effort at zero velocity.
  
  验证直流电机在零速度下的堵转扭矩表现：当位置误差足够大时，输出力矩等于饱和力矩 saturation_effort。
  """
  kp = 100.0
  kd = 10.0
  saturation_effort = 20.0
  velocity_limit = 30.0

  entity = create_entity_with_actuator(
    robot_xml,
    DcMotorActuatorCfg(
      target_names_expr=("joint.*",),
      effort_limit=saturation_effort,  # Set to saturation to not constrain.
      stiffness=kp,
      damping=kd,
      saturation_effort=saturation_effort,
      velocity_limit=velocity_limit,
    ),
  )

  entity, sim = initialize_entity(entity, device)

  # Zero velocity, large position error to produce high PD torque (零速，大位置误差).
  joint_pos = torch.tensor([[0.0]], device=device)
  joint_vel = torch.tensor([[0.0]], device=device)
  entity.write_joint_state_to_sim(joint_pos, joint_vel)

  # Set target to produce positive torque demand >> saturation_effort.
  entity.set_joint_position_target(torch.tensor([[2.0]], device=device))
  entity.set_joint_velocity_target(torch.zeros(1, 1, device=device))
  entity.set_joint_effort_target(torch.zeros(1, 1, device=device))
  entity.write_data_to_sim()

  # At zero velocity, should be clipped to saturation_effort (截断至饱和力矩).
  ctrl = sim.data.ctrl[0]
  assert torch.allclose(ctrl, torch.tensor([saturation_effort], device=device))


def test_dc_motor_zero_torque_at_max_velocity(device, robot_xml):
  """DC motor produces zero torque at maximum velocity.
  
  验证直流电机在极限转速下的输出：当关节转速达到 velocity_limit 时，输出扭矩衰减为 0。
  """
  kp = 100.0
  kd = 0.0
  saturation_effort = 20.0
  velocity_limit = 30.0

  entity = create_entity_with_actuator(
    robot_xml,
    DcMotorActuatorCfg(
      target_names_expr=("joint.*",),
      effort_limit=saturation_effort,  # Set to saturation to not constrain.
      stiffness=kp,
      damping=kd,
      saturation_effort=saturation_effort,
      velocity_limit=velocity_limit,
    ),
  )

  entity, sim = initialize_entity(entity, device)

  # At max velocity, large position error to produce high PD torque (达到极限转速).
  joint_pos = torch.tensor([[0.0]], device=device)
  joint_vel = torch.tensor([[velocity_limit]], device=device)
  entity.write_joint_state_to_sim(joint_pos, joint_vel)

  # Set target to produce positive torque demand >> saturation_effort.
  entity.set_joint_position_target(torch.tensor([[2.0]], device=device))
  entity.set_joint_velocity_target(torch.zeros(1, 1, device=device))
  entity.set_joint_effort_target(torch.zeros(1, 1, device=device))
  entity.write_data_to_sim()

  # At max velocity, should produce zero torque (输出力矩应归零).
  ctrl = sim.data.ctrl[0]
  assert torch.allclose(ctrl, torch.tensor([0.0], device=device), atol=1e-5)


def test_dc_motor_linear_torque_speed_curve(device, robot_xml):
  """DC motor torque varies linearly between zero and max velocity.
  
  验证转速-扭矩线性插值：当转速达到极限的一半时，最大可用扭矩线性降为 saturation_effort * 0.5。
  """
  kp = 100.0
  kd = 0.0
  saturation_effort = 20.0
  velocity_limit = 30.0

  entity = create_entity_with_actuator(
    robot_xml,
    DcMotorActuatorCfg(
      target_names_expr=("joint.*",),
      effort_limit=saturation_effort,  # Set to saturation to not constrain.
      stiffness=kp,
      damping=kd,
      saturation_effort=saturation_effort,
      velocity_limit=velocity_limit,
    ),
  )

  entity, sim = initialize_entity(entity, device)

  # Test at half max velocity: should produce half saturation_effort.
  joint_pos = torch.tensor([[0.0]], device=device)
  joint_vel = torch.tensor([[velocity_limit / 2.0]], device=device)
  entity.write_joint_state_to_sim(joint_pos, joint_vel)

  # Large position error to produce high PD torque.
  entity.set_joint_position_target(torch.tensor([[2.0]], device=device))
  entity.set_joint_velocity_target(torch.zeros(1, 1, device=device))
  entity.set_joint_effort_target(torch.zeros(1, 1, device=device))
  entity.write_data_to_sim()

  # At half velocity, should produce half saturation_effort.
  ctrl = sim.data.ctrl[0]
  expected = saturation_effort * 0.5
  assert torch.allclose(ctrl, torch.tensor([expected], device=device), rtol=1e-4)


def test_dc_motor_effort_limit_constrains_output(device, robot_xml):
  """Continuous effort_limit constrains output below saturation_effort.
  
  验证额定连续工作力矩约束（effort_limit）：即使转速允许更大输出，输出仍被硬截断在 effort_limit 以内。
  """
  kp = 100.0
  kd = 0.0
  saturation_effort = 20.0
  effort_limit = 5.0
  velocity_limit = 30.0

  entity = create_entity_with_actuator(
    robot_xml,
    DcMotorActuatorCfg(
      target_names_expr=("joint.*",),
      effort_limit=effort_limit,
      stiffness=kp,
      damping=kd,
      saturation_effort=saturation_effort,
      velocity_limit=velocity_limit,
    ),
  )

  entity, sim = initialize_entity(entity, device)

  # Zero velocity: would produce saturation_effort without effort_limit.
  joint_pos = torch.tensor([[0.0]], device=device)
  joint_vel = torch.tensor([[0.0]], device=device)
  entity.write_joint_state_to_sim(joint_pos, joint_vel)

  # Large position error to produce high PD torque.
  entity.set_joint_position_target(torch.tensor([[2.0]], device=device))
  entity.set_joint_velocity_target(torch.zeros(1, 1, device=device))
  entity.set_joint_effort_target(torch.zeros(1, 1, device=device))
  entity.write_data_to_sim()

  # Should be clamped to effort_limit, not saturation_effort.
  ctrl = sim.data.ctrl[0]
  assert torch.allclose(ctrl, torch.tensor([effort_limit], device=device))


def test_dc_motor_negative_velocity_behavior(device, robot_xml):
  """DC motor handles negative velocities symmetrically.
  
  验证负向转速和负向力矩需求下的动力学曲线对称性。
  """
  kp = 100.0
  kd = 0.0
  saturation_effort = 20.0
  velocity_limit = 30.0

  entity = create_entity_with_actuator(
    robot_xml,
    DcMotorActuatorCfg(
      target_names_expr=("joint.*",),
      effort_limit=saturation_effort,  # Set to saturation to not constrain
      stiffness=kp,
      damping=kd,
      saturation_effort=saturation_effort,
      velocity_limit=velocity_limit,
    ),
  )

  entity, sim = initialize_entity(entity, device)

  # Negative velocity, target produces negative torque demand (负转速与负扭矩需求).
  joint_pos = torch.tensor([[0.0]], device=device)
  joint_vel = torch.tensor([[-velocity_limit / 2.0]], device=device)
  entity.write_joint_state_to_sim(joint_pos, joint_vel)

  # Set target to produce negative torque demand.
  entity.set_joint_position_target(torch.tensor([[-2.0]], device=device))
  entity.set_joint_velocity_target(torch.zeros(1, 1, device=device))
  entity.set_joint_effort_target(torch.zeros(1, 1, device=device))
  entity.write_data_to_sim()

  # Should produce -half saturation_effort.
  ctrl = sim.data.ctrl[0]
  expected = -saturation_effort * 0.5
  assert torch.allclose(ctrl, torch.tensor([expected], device=device), rtol=1e-4)


def test_dc_motor_corner_velocity_transition(device, robot_xml):
  """DC motor transitions correctly at corner velocity where curves intersect.
  
  验证转折拐点转速（vel_corner）过渡点特性：在该转速下，电机特性衰减线恰好与额定力矩限制交汇。
  """
  kp = 100.0
  kd = 0.0
  saturation_effort = 20.0
  effort_limit = 10.0
  velocity_limit = 30.0

  entity = create_entity_with_actuator(
    robot_xml,
    DcMotorActuatorCfg(
      target_names_expr=("joint.*",),
      effort_limit=effort_limit,
      stiffness=kp,
      damping=kd,
      saturation_effort=saturation_effort,
      velocity_limit=velocity_limit,
    ),
  )

  entity, sim = initialize_entity(entity, device)

  # Corner velocity: where torque-speed curve intersects effort_limit.
  # vel_corner = velocity_limit * (1 - effort_limit / saturation_effort)
  vel_corner = velocity_limit * (1.0 - effort_limit / saturation_effort)

  joint_pos = torch.tensor([[0.0]], device=device)
  joint_vel = torch.tensor([[vel_corner]], device=device)
  entity.write_joint_state_to_sim(joint_pos, joint_vel)

  # Large position error to produce high PD torque.
  entity.set_joint_position_target(torch.tensor([[2.0]], device=device))
  entity.set_joint_velocity_target(torch.zeros(1, 1, device=device))
  entity.set_joint_effort_target(torch.zeros(1, 1, device=device))
  entity.write_data_to_sim()

  # At corner velocity, should produce exactly effort_limit.
  ctrl = sim.data.ctrl[0]
  assert torch.allclose(ctrl, torch.tensor([effort_limit], device=device), rtol=1e-4)


def test_dc_motor_warns_when_effort_limit_is_inf():
  """DcMotorActuatorCfg warns when effort_limit is inf.
  
  验证配置合法性检查：当 effort_limit 设置为无穷大 inf 时产生警告。
  """
  import warnings

  # inf triggers both warnings (is inf + exceeds saturation), so catch both.
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    DcMotorActuatorCfg(
      target_names_expr=("joint.*",),
      stiffness=100.0,
      damping=10.0,
      saturation_effort=20.0,
      velocity_limit=30.0,
      # effort_limit intentionally not set (defaults to inf).
    )
    # Should trigger the "is inf" warning.
    assert len(w) >= 1
    assert any("effort_limit is set to inf" in str(warning.message) for warning in w)


def test_dc_motor_warns_when_effort_limit_exceeds_saturation():
  """DcMotorActuatorCfg warns when effort_limit > saturation_effort.
  
  验证配置合法性检查：当 effort_limit 超过 saturation_effort 时触发 UserWarning 警告。
  """
  with pytest.warns(UserWarning, match="effort_limit.*exceeds saturation_effort"):
    DcMotorActuatorCfg(
      target_names_expr=("joint.*",),
      stiffness=100.0,
      damping=10.0,
      saturation_effort=20.0,
      velocity_limit=30.0,
      effort_limit=25.0,  # > saturation_effort.
    )
