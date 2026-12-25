r"""Tests for PD actuator equivalence / PD 执行器动力学等价性与特性测试.

本测试模块验证纯软件计算的理想 PD 执行器（IdealPdActuator）与 MuJoCo 底层原生位置执行器（BuiltinPositionActuator）的动力学等价性：
- 静态位置误差响应一致性：在零转速静止状态下输出相同的驱动力矩（`qfrc_actuator`）：
  $$\tau = K_p (q_{des} - q)$$
- 动态阻尼力矩一致性：在非零关节速度下阻尼响应完全等价：
  $$\tau = K_p (q_{des} - q) + K_d (\dot{q}_{des} - \dot{q})$$
- 前馈力矩补偿（Feedforward Effort）：验证前馈力矩 $\tau_{ff}$ 线性叠加至 PD 输出；
- 力矩饱和截断（Effort Clamping）：验证计算输出严格限幅在 $[-\tau_{limit}, \tau_{limit}]$ 物理极限区间内。
"""

import pytest
import torch
from conftest import (
  create_entity_with_actuator,
  get_test_device,
  initialize_entity,
  load_fixture_xml,
)

from mjlab.actuator import BuiltinPositionActuatorCfg, IdealPdActuatorCfg


@pytest.fixture(scope="module")
def device():
  """Test device fixture / 测试设备 Fixture."""
  return get_test_device()


@pytest.fixture(scope="module")
def robot_xml():
  """Fixture providing robot XML / 提供机械臂/关节机器人 XML 模型."""
  return load_fixture_xml("floating_base_articulated")


def test_ideal_pd_matches_builtin_at_rest(device, robot_xml):
  r"""IdealPd and BuiltinPd produce equivalent actuator forces (qfrc_actuator).
  
  测试静止状态下 IdealPd 与 MuJoCo 原生 BuiltinPositionActuator 生成的关节驱动力矩严格一致：
  $\tau = K_p (q_{des} - q)$。
  """
  kp, kv = 80.0, 10.0

  ideal_entity = create_entity_with_actuator(
    robot_xml,
    IdealPdActuatorCfg(
      target_names_expr=("joint.*",), effort_limit=100.0, stiffness=kp, damping=kv
    ),
  )
  builtin_entity = create_entity_with_actuator(
    robot_xml,
    BuiltinPositionActuatorCfg(
      target_names_expr=("joint.*",), effort_limit=100.0, stiffness=kp, damping=kv
    ),
  )

  ideal_entity, ideal_sim = initialize_entity(ideal_entity, device)
  builtin_entity, builtin_sim = initialize_entity(builtin_entity, device)

  # Initial position and zero velocity / 初始位置偏离与零速度
  joint_pos = torch.tensor([[0.1, -0.05]], device=device)
  joint_vel = torch.tensor([[0.0, 0.0]], device=device)
  ideal_entity.write_joint_state_to_sim(joint_pos, joint_vel)
  builtin_entity.write_joint_state_to_sim(joint_pos, joint_vel)

  # Set position and velocity targets / 设定目标角度与速度
  pos_target = torch.tensor([[0.5, -0.3]], device=device)
  vel_target = torch.tensor([[0.2, -0.1]], device=device)
  ideal_entity.set_joint_position_target(pos_target)
  ideal_entity.set_joint_velocity_target(vel_target)
  ideal_entity.set_joint_effort_target(torch.zeros(1, 2, device=device))
  builtin_entity.set_joint_position_target(pos_target)

  ideal_entity.write_data_to_sim()
  builtin_entity.write_data_to_sim()

  # Compare qfrc_actuator / 提取并对比驱动广义力
  joint_v_adr = ideal_entity.indexing.joint_v_adr
  ideal_qfrc = ideal_sim.data.qfrc_actuator[0, joint_v_adr]
  builtin_qfrc = builtin_sim.data.qfrc_actuator[0, joint_v_adr]

  assert torch.allclose(ideal_qfrc, builtin_qfrc, rtol=1e-4, atol=1e-5)


def test_ideal_pd_matches_builtin_with_velocity(device, robot_xml):
  r"""IdealPd and BuiltinPd produce equivalent damping forces with nonzero vel.
  
  测试存在非零关节角速度时，二者计算所得的综合弹性力与阻尼力矩完全一致：
  $\tau = K_p (q_{des} - q) + K_d (\dot{q}_{des} - \dot{q})$。
  """
  kp, kv = 80.0, 10.0

  ideal_entity = create_entity_with_actuator(
    robot_xml,
    IdealPdActuatorCfg(
      target_names_expr=("joint.*",), effort_limit=100.0, stiffness=kp, damping=kv
    ),
  )
  builtin_entity = create_entity_with_actuator(
    robot_xml,
    BuiltinPositionActuatorCfg(
      target_names_expr=("joint.*",), effort_limit=100.0, stiffness=kp, damping=kv
    ),
  )

  ideal_entity, ideal_sim = initialize_entity(ideal_entity, device)
  builtin_entity, builtin_sim = initialize_entity(builtin_entity, device)

  # Nonzero initial position and velocity / 初始非零位置与非零速度
  joint_pos = torch.tensor([[0.2, -0.1]], device=device)
  joint_vel = torch.tensor([[0.8, -0.5]], device=device)
  ideal_entity.write_joint_state_to_sim(joint_pos, joint_vel)
  builtin_entity.write_joint_state_to_sim(joint_pos, joint_vel)

  pos_target = torch.tensor([[0.5, 0.1]], device=device)
  vel_target = torch.tensor([[0.3, -0.2]], device=device)
  ideal_entity.set_joint_position_target(pos_target)
  ideal_entity.set_joint_velocity_target(vel_target)
  ideal_entity.set_joint_effort_target(torch.zeros(1, 2, device=device))
  builtin_entity.set_joint_position_target(pos_target)

  ideal_entity.write_data_to_sim()
  builtin_entity.write_data_to_sim()

  joint_v_adr = ideal_entity.indexing.joint_v_adr
  ideal_qfrc = ideal_sim.data.qfrc_actuator[0, joint_v_adr]
  builtin_qfrc = builtin_sim.data.qfrc_actuator[0, joint_v_adr]

  assert torch.allclose(ideal_qfrc, builtin_qfrc, rtol=1e-4, atol=1e-5)


def test_ideal_pd_with_feedforward_effort(device, robot_xml):
  r"""IdealPd adds feedforward effort to PD output.
  
  测试前馈力矩 $\tau_{ff}$ 直接叠加到控制输入向量 `ctrl`。
  """
  kp, kv = 50.0, 5.0

  ideal_entity = create_entity_with_actuator(
    robot_xml,
    IdealPdActuatorCfg(
      target_names_expr=("joint.*",), effort_limit=100.0, stiffness=kp, damping=kv
    ),
  )

  ideal_entity, ideal_sim = initialize_entity(ideal_entity, device)

  # Zero error state / 零误差状态
  joint_pos = torch.tensor([[0.5, 0.0]], device=device)
  joint_vel = torch.tensor([[0.0, 0.0]], device=device)
  ideal_entity.write_joint_state_to_sim(joint_pos, joint_vel)

  # Add feedforward torque [2.0, -1.0] / 注入前馈力矩
  ideal_entity.set_joint_position_target(joint_pos)
  ideal_entity.set_joint_velocity_target(joint_vel)
  ideal_entity.set_joint_effort_target(torch.tensor([[2.0, -1.0]], device=device))
  ideal_entity.write_data_to_sim()

  ideal_ctrl = ideal_sim.data.ctrl[0]
  assert torch.allclose(ideal_ctrl, torch.tensor([2.0, -1.0], device=device))


def test_ideal_pd_effort_clamping(device, robot_xml):
  """IdealPd clamps computed torques to [-effort_limit, effort_limit].
  
  测试当 PD 计算力矩超出物理限幅时，输出值被截断至 effort_limit。
  """
  kp, kv = 100.0, 10.0
  effort_limit = 5.0

  ideal_entity = create_entity_with_actuator(
    robot_xml,
    IdealPdActuatorCfg(
      target_names_expr=("joint.*",),
      effort_limit=effort_limit,
      stiffness=kp,
      damping=kv,
    ),
  )

  ideal_entity, ideal_sim = initialize_entity(ideal_entity, device)

  joint_pos = torch.tensor([[0.0, 0.0]], device=device)
  joint_vel = torch.tensor([[0.0, 0.0]], device=device)
  ideal_entity.write_joint_state_to_sim(joint_pos, joint_vel)

  # Request large displacement [1.0, -1.0] -> expected torque 100.0, clipped to 5.0
  # 请求大位移产生 100.0 力矩，验证被截断至 5.0
  ideal_entity.set_joint_position_target(torch.tensor([[1.0, -1.0]], device=device))
  ideal_entity.set_joint_velocity_target(torch.zeros(1, 2, device=device))
  ideal_entity.set_joint_effort_target(torch.zeros(1, 2, device=device))
  ideal_entity.write_data_to_sim()

  ideal_ctrl = ideal_sim.data.ctrl[0]
  assert torch.allclose(
    ideal_ctrl, torch.tensor([effort_limit, -effort_limit], device=device)
  )
