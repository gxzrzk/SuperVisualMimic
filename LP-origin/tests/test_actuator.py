r"""Tests for actuator module (执行器模块测试).

本测试模块验证底层执行器（Actuator）的核心行为：
1. 内置位置执行器（BuiltinPositionActuator）的目标位置写入控制通道 (ctrl)。
2. 理想 PD 执行器（IdealPdActuator）基于显式力矩公式计算控制量：
   $$\tau = k_p (q^* - q) + k_d (\dot{q}^* - \dot{q}) + \tau^*$$
3. 实体重置（Entity.reset）时对关节位置、速度与力矩目标的清零。
4. 模型挂载与前缀解析（Internal attach prefix），验证附带命名空间前缀时的名称匹配机制。
"""

import mujoco
import pytest
import torch
from conftest import (
  create_entity_with_actuator,
  get_test_device,
  initialize_entity,
  load_fixture_xml,
)

from mjlab.actuator import (
  BuiltinMotorActuatorCfg,
  BuiltinPositionActuatorCfg,
  IdealPdActuatorCfg,
  XmlMotorActuatorCfg,
)
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg


@pytest.fixture(scope="module")
def device():
  """返回测试张量运行设备（CPU 或 CUDA）。"""
  return get_test_device()


@pytest.fixture(scope="module")
def robot_xml():
  """加载浮动基座多关节机器人测试 XML 描述。"""
  return load_fixture_xml("floating_base_articulated")


def test_builtin_pd_actuator_compute(device, robot_xml):
  """BuiltinPositionActuator writes position targets to ctrl.
  
  验证 MuJoCo 原生位置执行器（BuiltinPositionActuator）正确将关节目标位置写入 ctrl 控制量数组。
  """
  actuator_cfg = BuiltinPositionActuatorCfg(
    target_names_expr=("joint.*",), stiffness=50.0, damping=5.0
  )
  entity = create_entity_with_actuator(robot_xml, actuator_cfg)
  entity, sim = initialize_entity(entity, device)

  entity.set_joint_position_target(torch.tensor([[0.5, -0.3]], device=device))
  entity.write_data_to_sim()

  ctrl = sim.data.ctrl[0]
  # 验证 ctrl 是否直接对应位置目标值 [0.5, -0.3]
  assert torch.allclose(ctrl, torch.tensor([0.5, -0.3], device=device))


def test_ideal_pd_actuator_compute(device, robot_xml):
  """IdealPdActuator computes torques via explicit PD control.
  
  验证理想 PD 执行器（IdealPdActuator）基于刚度 (kp=50.0) 和阻尼 (kd=5.0) 的力矩显式计算：
  $$\tau = 50.0 \times (0.1 - 0.0) + 5.0 \times (0.0 - 0.0) + 0.0 = 5.0$$
  """
  actuator_cfg = IdealPdActuatorCfg(
    target_names_expr=("joint.*",), effort_limit=100.0, stiffness=50.0, damping=5.0
  )
  entity = create_entity_with_actuator(robot_xml, actuator_cfg)
  entity, sim = initialize_entity(entity, device)

  entity.write_joint_state_to_sim(
    position=torch.tensor([[0.0, 0.0]], device=device),
    velocity=torch.tensor([[0.0, 0.0]], device=device),
  )

  entity.set_joint_position_target(torch.tensor([[0.1, -0.1]], device=device))
  entity.set_joint_velocity_target(torch.tensor([[0.0, 0.0]], device=device))
  entity.set_joint_effort_target(torch.tensor([[0.0, 0.0]], device=device))
  entity.write_data_to_sim()

  ctrl = sim.data.ctrl[0]
  # 期望控制力矩为 [5.0, -5.0]
  assert torch.allclose(ctrl, torch.tensor([5.0, -5.0], device=device))


def test_targets_cleared_on_reset(device, robot_xml):
  """Entity.reset() zeros all targets.
  
  验证在实体复位 (Entity.reset) 时，关节目标值缓存（位置、速度、力矩）均被彻底清零。
  """
  actuator_cfg = BuiltinPositionActuatorCfg(
    target_names_expr=("joint.*",), stiffness=50.0, damping=5.0
  )
  entity = create_entity_with_actuator(robot_xml, actuator_cfg)
  entity, sim = initialize_entity(entity, device)

  entity.set_joint_position_target(torch.tensor([[0.5, -0.3]], device=device))
  entity.write_data_to_sim()

  assert not torch.allclose(
    entity.data.joint_pos_target, torch.zeros(1, 2, device=device)
  )

  entity.reset()

  # 检查所有控制目标已归零
  assert torch.allclose(entity.data.joint_pos_target, torch.zeros(1, 2, device=device))
  assert torch.allclose(entity.data.joint_vel_target, torch.zeros(1, 2, device=device))
  assert torch.allclose(
    entity.data.joint_effort_target, torch.zeros(1, 2, device=device)
  )


# ---------------------------------------------------------------------------
# Internal attach prefix tests (issue #709)
# 内部挂载前缀支持测试
# ---------------------------------------------------------------------------


def _make_arm_spec() -> mujoco.MjSpec:
  """Helper: single-joint arm with a motor actuator.
  
  辅助函数：构建单关节机械臂及其电机执行器的 MjSpec 模型。
  """
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="link")
  body.add_joint(name="elbow", type=mujoco.mjtJoint.mjJNT_HINGE)
  body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.1, 0, 0])
  act = spec.add_actuator(name="motor_elbow", target="elbow")
  act.trntype = mujoco.mjtTrn.mjTRN_JOINT
  act.gainprm[:] = [1] + [0] * 9
  return spec


def _prefixed_entity_spec() -> mujoco.MjSpec:
  """Entity spec that composes a sub-model via internal attach.
  
  实体模型构建：通过 root.attach 将子模型以带前缀 'arm/' 挂载到根模型上。
  """
  root = mujoco.MjSpec()
  root.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01])
  frame = root.worldbody.add_frame()
  root.attach(_make_arm_spec(), prefix="arm/", frame=frame)
  return root


def test_builtin_actuator_with_internal_attach_prefix(device):
  """Builtin actuator resolves joints through internal attach prefix.
  
  验证内置执行器能够穿透内部 attach 前缀正确解析关节名称（对外保持无前缀剥离状态）。
  """
  cfg = EntityCfg(
    spec_fn=_prefixed_entity_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=(
        BuiltinMotorActuatorCfg(target_names_expr=("elbow",), effort_limit=100.0),
      )
    ),
  )
  entity = Entity(cfg)

  # User-facing names should be stripped (面向用户的名称应自动剥离挂载前缀).
  assert entity.joint_names == ("elbow",)

  entity, _ = initialize_entity(entity, device)

  assert len(entity.actuators) == 1
  assert entity.actuators[0].target_names == ["elbow"]


def test_xml_actuator_with_internal_attach_prefix(device):
  """XML actuator matches targets through internal attach prefix.
  
  验证基于 XML 定义的原生执行器同样能够正确匹配带内部 attach 前缀的目标。
  """
  cfg = EntityCfg(
    spec_fn=_prefixed_entity_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=(XmlMotorActuatorCfg(target_names_expr=("elbow",)),)
    ),
  )
  entity = Entity(cfg)
  entity, sim = initialize_entity(entity, device)

  assert len(entity.actuators) == 1
  assert entity.actuators[0].target_names == ["elbow"]
