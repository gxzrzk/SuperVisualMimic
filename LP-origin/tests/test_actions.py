r"""Tests for actions (动作项测试模块).

本模块验证各类底层动作项（BaseAction 及其派生类）的处理与作用逻辑：
1. 线性变换与偏置映射 ($a_{\text{processed}} = a_{\text{raw}} \cdot \text{scale} + \text{offset}$)。
2. 环境局部重置机制（针对特定 env_ids 清零历史动作缓冲）。
3. 关节、肌腱与位点空间的目标赋值映射（验证对 JointPosition, TendonLength/Vel/Effort, SiteEffort 的赋值正确性）。
"""

from pathlib import Path
from unittest.mock import Mock

import mujoco
import pytest
import torch
from conftest import get_test_device, load_fixture_xml

from mjlab.actuator.actuator import TransmissionType
from mjlab.actuator.builtin_actuator import BuiltinMotorActuatorCfg
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import (
  JointPositionActionCfg,
  SiteEffortActionCfg,
  TendonEffortActionCfg,
  TendonLengthActionCfg,
  TendonVelocityActionCfg,
)
from mjlab.sim.sim import Simulation, SimulationCfg


@pytest.fixture
def device():
  """返回测试张量运行设备（CPU 或 CUDA）。"""
  return get_test_device()


@pytest.fixture
def fixtures_dir():
  """返回 XML 测试资产夹路径。"""
  return Path(__file__).parent / "fixtures"


def make_entity(xml_or_path, target_expr, transmission_type, device, from_file=False):
  """Create and initialize entity.
  
  创建并初始化测试所需的实体对象（Entity）。
  
  Args:
    xml_or_path: XML 字符串或文件路径。
    target_expr: 执行机构目标名称匹配表达式。
    transmission_type: 传动类型 (JOINT / TENDON / SITE)。
    device: PyTorch 设备。
    from_file: 是否从磁盘文件加载。
    
  Returns:
    已编译并绑定到仿真的 Entity 实例。
  """

  def spec_fn():
    if from_file:
      return mujoco.MjSpec.from_file(str(xml_or_path))
    return mujoco.MjSpec.from_string(xml_or_path)

  cfg = EntityCfg(
    spec_fn=spec_fn,
    articulation=EntityArticulationInfoCfg(
      actuators=(
        BuiltinMotorActuatorCfg(
          target_names_expr=target_expr,
          transmission_type=transmission_type,
          effort_limit=10.0,
        ),
      )
    ),
  )
  entity = Entity(cfg)
  model = entity.compile()
  sim = Simulation(num_envs=4, cfg=SimulationCfg(), model=model, device=device)
  entity.initialize(model, sim.model, sim.data, device)
  return entity


def make_env(entity, name, device):
  """Create mock environment.
  
  构建用于隔离测试 Action 的轻量 Mock 环境对象。
  """
  env = Mock(spec=ManagerBasedRlEnv)
  env.num_envs = 4
  env.device = device
  env.scene = {name: entity}
  return env


def test_base_action_applies_scale_and_offset(fixtures_dir, device):
  """BaseAction: processed = raw * scale + offset.
  
  验证动作项的线性变换逻辑：检查缩放因子 (scale) 与偏移量 (offset) 的逐元素运算。
  """
  entity = make_entity(
    fixtures_dir / "tendon_finger.xml",
    ("finger_tendon",),
    TransmissionType.TENDON,
    device,
    from_file=True,
  )
  env = make_env(entity, "finger", device)

  cfg = TendonLengthActionCfg(
    entity_name="finger",
    actuator_names=("finger_tendon",),
    scale=2.0,
    offset=0.5,
  )
  action = cfg.build(env)

  raw = torch.tensor([[1.0], [2.0], [3.0], [4.0]], device=device)
  action.process_actions(raw)

  # 验证 a_processed == a_raw * 2.0 + 0.5
  assert torch.allclose(action._processed_actions, raw * 2.0 + 0.5)


def test_base_action_reset_zeros_specific_envs(fixtures_dir, device):
  """BaseAction.reset() zeros raw_action for specified env_ids only.
  
  验证重置机制的选择性：仅清零指定 env_ids 的历史动作，保持其余未重置环境的动作张量不变。
  """
  entity = make_entity(
    fixtures_dir / "tendon_finger.xml",
    ("finger_tendon",),
    TransmissionType.TENDON,
    device,
    from_file=True,
  )
  env = make_env(entity, "finger", device)

  cfg = TendonLengthActionCfg(entity_name="finger", actuator_names=("finger_tendon",))
  action = cfg.build(env)

  action.process_actions(torch.ones(4, 1, device=device))
  # 仅重置环境 0 和 2
  action.reset(env_ids=torch.tensor([0, 2], device=device))

  # 环境 0 和 2 应被清零
  assert torch.all(action.raw_action[[0, 2]] == 0.0)
  # 环境 1 和 3 应维持原有输入 1.0
  assert torch.all(action.raw_action[[1, 3]] == 1.0)


@pytest.mark.parametrize(
  "cfg_cls,target_attr,fixture,target_expr,transmission,entity_name",
  [
    # Joints: 关节空间位置控制测试.
    (
      JointPositionActionCfg,
      "joint_pos_target",
      "floating_base_articulated",
      ("joint.*",),
      TransmissionType.JOINT,
      "robot",
    ),
    # Tendons: 肌腱长度、速度、力控制测试.
    (
      TendonLengthActionCfg,
      "tendon_len_target",
      "tendon_finger.xml",
      ("finger_tendon",),
      TransmissionType.TENDON,
      "finger",
    ),
    (
      TendonVelocityActionCfg,
      "tendon_vel_target",
      "tendon_finger.xml",
      ("finger_tendon",),
      TransmissionType.TENDON,
      "finger",
    ),
    (
      TendonEffortActionCfg,
      "tendon_effort_target",
      "tendon_finger.xml",
      ("finger_tendon",),
      TransmissionType.TENDON,
      "finger",
    ),
    # Sites: 局部参考点推力控制测试 (如四旋翼旋翼推力).
    (
      SiteEffortActionCfg,
      "site_effort_target",
      "quadcopter.xml",
      ("rotor_.*",),
      TransmissionType.SITE,
      "drone",
    ),
  ],
)
def test_action_sets_entity_target(
  fixtures_dir,
  device,
  cfg_cls,
  target_attr,
  fixture,
  target_expr,
  transmission,
  entity_name,
):
  """Each action type writes to correct entity.data field.
  
  验证每种特定类型的动作项在调用 apply_actions() 时，能够正确地将其处理后的指令写入
  实体数据缓存 (entity.data) 中对应的目标属性字段（如 joint_pos_target 等）。
  """
  if fixture.endswith(".xml"):
    entity = make_entity(
      fixtures_dir / fixture, target_expr, transmission, device, from_file=True
    )
  else:
    entity = make_entity(
      load_fixture_xml(fixture), target_expr, transmission, device, from_file=False
    )

  env = make_env(entity, entity_name, device)
  cfg = cfg_cls(entity_name=entity_name, actuator_names=target_expr)
  action = cfg.build(env)

  target = torch.arange(4 * action.action_dim, device=device, dtype=torch.float32)
  target = target.reshape(4, action.action_dim) * 0.1

  action.process_actions(target)
  action.apply_actions()

  entity_target = getattr(entity.data, target_attr)
  assert torch.allclose(entity_target, target)
