r"""Tests for delayed actuators (带延迟执行器测试).

本测试模块验证强化学习 Sim2Real 关键组件 —— 延迟执行器包装器（DelayedActuator）：
1. 原生执行器与理想 PD 执行器（Builtin / Ideal PD）的目标延迟回放：
   $$\tau_t = k_p (q^*_{t - \text{lag}} - q_t) + k_d (\dot{q}^*_{t - \text{lag}} - \dot{q}_t) + \tau^*_{t - \text{lag}}$$
2. 多控制目标（位置、速度、力矩）并行独立延迟缓冲（Multi-target DelayBuffers）。
3. 动态配置延迟阶数（set_lags）：
   - 支持全环境设置与子集环境设置（subset of envs）
   - 自动截断约束至合法范围 $[min\_lag, max\_lag]$
   - 延迟保持概率（hold_prob）对重采样的抑制作用
4. 环境重置（reset）时对内部延迟缓冲区的对应清空。
"""

import mujoco
import pytest
import torch
from conftest import get_test_device, load_fixture_xml

from mjlab.actuator import (
  BuiltinPositionActuatorCfg,
  DelayedActuator,
  DelayedActuatorCfg,
  IdealPdActuatorCfg,
)
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.sim.sim import Simulation, SimulationCfg

ROBOT_XML = load_fixture_xml("floating_base_articulated")


@pytest.fixture(scope="module")
def device():
  """返回测试张量运行设备（CPU 或 CUDA）。"""
  return get_test_device()


def create_entity_with_delayed_builtin(delay_min_lag=0, delay_max_lag=3):
  """辅助函数：创建配置了延迟原生位置执行器的测试实体。"""
  cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(ROBOT_XML),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        DelayedActuatorCfg(
          base_cfg=BuiltinPositionActuatorCfg(
            target_names_expr=("joint.*",),
            effort_limit=100.0,
            stiffness=80.0,
            damping=10.0,
          ),
          delay_target="position",
          delay_min_lag=delay_min_lag,
          delay_max_lag=delay_max_lag,
        ),
      )
    ),
  )
  return Entity(cfg)


def create_entity_with_delayed_ideal(delay_min_lag=0, delay_max_lag=3):
  """辅助函数：创建配置了延迟理想 PD 执行器的测试实体。"""
  cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(ROBOT_XML),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        DelayedActuatorCfg(
          base_cfg=IdealPdActuatorCfg(
            target_names_expr=("joint.*",),
            effort_limit=100.0,
            stiffness=80.0,
            damping=10.0,
          ),
          delay_target="position",
          delay_min_lag=delay_min_lag,
          delay_max_lag=delay_max_lag,
        ),
      )
    ),
  )
  return Entity(cfg)


def initialize_entity(entity, device, num_envs=1):
  """辅助函数：编译实体并在指定环境中初始化 Simulation。"""
  model = entity.compile()
  sim_cfg = SimulationCfg()
  sim = Simulation(num_envs=num_envs, cfg=sim_cfg, model=model, device=device)
  entity.initialize(model, sim.model, sim.data, device)
  return entity, sim


def test_delayed_builtin_applies_constant_delay(device):
  """Test that delayed builtin actuator delays position targets.
  
  验证延迟原生执行器按设定延迟回放位置目标：在 lag=2 连续写入 3 步后，输出应为步 0 的目标值。
  """
  entity = create_entity_with_delayed_builtin(delay_min_lag=2, delay_max_lag=2)
  entity, sim = initialize_entity(entity, device)

  # Set position targets for 3 steps (连续写入 3 步目标).
  targets = [
    torch.tensor([[0.1, 0.2]], device=device),
    torch.tensor([[0.3, 0.4]], device=device),
    torch.tensor([[0.5, 0.6]], device=device),
  ]

  joint_vel = torch.zeros(1, 2, device=device)

  for target in targets:
    entity.set_joint_position_target(target)
    entity.set_joint_velocity_target(joint_vel)
    entity.set_joint_effort_target(torch.zeros(1, 2, device=device))
    entity.write_data_to_sim()

  # After 3 steps with lag=2, the output should be the target from step 0.
  ctrl = sim.data.ctrl[0]
  # With constant lag=2, after 3 appends, we expect target from step 0 (回放步 0 的目标 [0.1, 0.2]).
  assert torch.allclose(ctrl, targets[0][0], atol=1e-5)


def test_delayed_ideal_applies_delay(device):
  """Test that delayed ideal actuator delays position targets.
  
  验证延迟理想 PD 执行器在计算关节驱动力矩时使用延迟目标：
  $$\tau = 80.0 \times [0.1, 0.2] + 0 = [8.0, 16.0]$$
  """
  entity = create_entity_with_delayed_ideal(delay_min_lag=2, delay_max_lag=2)
  entity, sim = initialize_entity(entity, device)

  joint_pos = torch.zeros(1, 2, device=device)
  joint_vel = torch.zeros(1, 2, device=device)
  entity.write_joint_state_to_sim(joint_pos, joint_vel)

  # Set position targets for 3 steps.
  targets = [
    torch.tensor([[0.1, 0.2]], device=device),
    torch.tensor([[0.3, 0.4]], device=device),
    torch.tensor([[0.5, 0.6]], device=device),
  ]

  for target in targets:
    entity.set_joint_position_target(target)
    entity.set_joint_velocity_target(joint_vel)
    entity.set_joint_effort_target(torch.zeros(1, 2, device=device))
    entity.write_data_to_sim()
    sim.forward()  # Compute actuator forces

  # The computed torque should use the delayed target from step 0.
  joint_v_adr = entity.indexing.joint_v_adr
  qfrc = sim.data.qfrc_actuator[0, joint_v_adr]

  # Expected torque: kp * (delayed_target - joint_pos) + kd * (0 - joint_vel) + 0
  # = 80.0 * targets[0] + 0 = 80.0 * [0.1, 0.2]
  expected_torque = 80.0 * targets[0][0]
  assert torch.allclose(qfrc, expected_torque, atol=1e-4)


def test_delayed_actuator_reset(device):
  """Test that reset clears the delay buffer.
  
  验证实体重置（Entity.reset）时，对应环境的内部延迟缓冲区被同步重置。
  """
  entity = create_entity_with_delayed_builtin(delay_min_lag=1, delay_max_lag=3)
  entity, _ = initialize_entity(entity, device, num_envs=2)

  # Set some targets to fill the buffer.
  entity.set_joint_position_target(torch.ones(2, 2, device=device) * 0.5)
  entity.set_joint_velocity_target(torch.zeros(2, 2, device=device))
  entity.set_joint_effort_target(torch.zeros(2, 2, device=device))
  entity.write_data_to_sim()

  # Reset env 0 (仅重置环境 0).
  entity.reset(torch.tensor([0], device=device))

  # Check that delay buffer was reset for env 0.
  actuator = entity.actuators[0]
  assert isinstance(actuator, DelayedActuator)
  assert len(actuator._delay_buffers) > 0
  delay_buffer = next(iter(actuator._delay_buffers.values()))
  assert delay_buffer.current_lags[0] == 0


def test_delayed_actuator_multi_target(device):
  """Test that multiple targets can be delayed simultaneously.
  
  验证多个目标（position, velocity, effort）可同时独立配置延迟，且在 PD 控制回路中各自应用延迟值：
  $$\tau = 80 \times 0.1 + 10 \times 0.01 = 8.1$$
  """
  cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(ROBOT_XML),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        DelayedActuatorCfg(
          base_cfg=IdealPdActuatorCfg(
            target_names_expr=("joint.*",),
            effort_limit=100.0,
            stiffness=80.0,
            damping=10.0,
          ),
          delay_target=("position", "velocity", "effort"),
          delay_min_lag=2,
          delay_max_lag=2,
        ),
      )
    ),
  )

  entity = Entity(cfg)
  model = entity.compile()
  sim_cfg = SimulationCfg()
  sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
  entity.initialize(model, sim.model, sim.data, device)

  actuator = entity.actuators[0]
  assert isinstance(actuator, DelayedActuator)
  # Should have 3 delay buffers (one for each target).
  assert len(actuator._delay_buffers) == 3
  assert "position" in actuator._delay_buffers
  assert "velocity" in actuator._delay_buffers
  assert "effort" in actuator._delay_buffers

  # Initialize joints at zero.
  joint_pos = torch.zeros(1, 2, device=device)
  joint_vel = torch.zeros(1, 2, device=device)
  entity.write_joint_state_to_sim(joint_pos, joint_vel)

  # Set different targets over 3 steps.
  targets = [
    (
      torch.tensor([[0.1, 0.2]], device=device),
      torch.tensor([[0.01, 0.02]], device=device),
    ),
    (
      torch.tensor([[0.3, 0.4]], device=device),
      torch.tensor([[0.03, 0.04]], device=device),
    ),
    (
      torch.tensor([[0.5, 0.6]], device=device),
      torch.tensor([[0.05, 0.06]], device=device),
    ),
  ]

  for pos_target, vel_target in targets:
    entity.set_joint_position_target(pos_target)
    entity.set_joint_velocity_target(vel_target)
    entity.set_joint_effort_target(torch.zeros(1, 2, device=device))
    entity.write_data_to_sim()

  # After 3 steps with lag=2, the delayed targets should be from step 0.
  # Position: [0.1, 0.2], Velocity: [0.01, 0.02]
  # Expected torque: Kp*(0.1 - 0) + Kd*(0.01 - 0) = 80*0.1 + 10*0.01 = 8.1.
  ctrl_ids = actuator.global_ctrl_ids
  ctrl = sim.data.ctrl[0, ctrl_ids]
  # [80*0.1 + 10*0.01, 80*0.2 + 10*0.02]
  expected = torch.tensor([8.1, 16.2], device=device)
  assert torch.allclose(ctrl, expected, atol=1e-4)


def test_delayed_actuator_set_lags(device):
  """Test that set_lags sets lag values on all delay buffers.
  
  验证 set_lags 接口对所有环境的全量延迟显式设置。
  """
  entity = create_entity_with_delayed_builtin(delay_min_lag=0, delay_max_lag=5)
  entity, _ = initialize_entity(entity, device, num_envs=4)

  actuator = entity.actuators[0]
  assert isinstance(actuator, DelayedActuator)

  # Set lags for all environments.
  lags = torch.tensor([1, 2, 3, 4], device=device)
  actuator.set_lags(lags)

  # Check that lags were set.
  buffer = actuator._delay_buffers["position"]
  assert torch.equal(buffer.current_lags, lags)


def test_delayed_actuator_set_lags_subset(device):
  """Test that set_lags can set lag values for a subset of environments.
  
  验证 set_lags 接口指定 env_ids 针对环境子集进行局部更新。
  """
  entity = create_entity_with_delayed_builtin(delay_min_lag=0, delay_max_lag=5)
  entity, _ = initialize_entity(entity, device, num_envs=4)

  actuator = entity.actuators[0]
  assert isinstance(actuator, DelayedActuator)

  # Set lags for envs 1 and 3 only.
  env_ids = torch.tensor([1, 3], device=device)
  lags = torch.tensor([4, 5], device=device)
  actuator.set_lags(lags, env_ids)

  # Check that only specified envs were updated.
  buffer = actuator._delay_buffers["position"]
  assert buffer.current_lags[0] == 0  # Unchanged (initial value)
  assert buffer.current_lags[1] == 4
  assert buffer.current_lags[2] == 0  # Unchanged
  assert buffer.current_lags[3] == 5


def test_delayed_actuator_set_lags_clamps_to_range(device):
  """Test that set_lags clamps values to the configured lag range.
  
  验证 set_lags 显式传入的值自动截断在合法配置区间 $[min\_lag, max\_lag]$ 之内。
  """
  entity = create_entity_with_delayed_builtin(delay_min_lag=1, delay_max_lag=3)
  entity, _ = initialize_entity(entity, device, num_envs=2)

  actuator = entity.actuators[0]
  assert isinstance(actuator, DelayedActuator)

  # Try to set lags outside the valid range.
  lags = torch.tensor([0, 10], device=device)  # 0 < min_lag, 10 > max_lag
  actuator.set_lags(lags)

  # Lags should be clamped to [1, 3].
  buffer = actuator._delay_buffers["position"]
  assert buffer.current_lags[0] == 1  # Clamped from 0
  assert buffer.current_lags[1] == 3  # Clamped from 10


def test_delayed_actuator_set_lags_affects_delay(device):
  """Test that setting lags actually changes the delay behavior.
  
  验证显式设置的延迟真实作用于仿真控制通道输出。
  """
  # Use hold_prob=1.0 to prevent automatic lag resampling.
  cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(ROBOT_XML),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        DelayedActuatorCfg(
          base_cfg=BuiltinPositionActuatorCfg(
            target_names_expr=("joint.*",),
            effort_limit=100.0,
            stiffness=80.0,
            damping=10.0,
          ),
          delay_target="position",
          delay_min_lag=0,
          delay_max_lag=5,
          delay_hold_prob=1.0,  # Prevent automatic resampling
        ),
      )
    ),
  )
  entity = Entity(cfg)
  entity, sim = initialize_entity(entity, device, num_envs=1)

  actuator = entity.actuators[0]
  assert isinstance(actuator, DelayedActuator)

  # Set lag to 1.
  actuator.set_lags(torch.tensor([1], device=device))

  # Fill the buffer with known targets.
  targets = [
    torch.tensor([[0.1, 0.2]], device=device),
    torch.tensor([[0.3, 0.4]], device=device),
    torch.tensor([[0.5, 0.6]], device=device),
  ]

  for target in targets:
    entity.set_joint_position_target(target)
    entity.set_joint_velocity_target(torch.zeros(1, 2, device=device))
    entity.set_joint_effort_target(torch.zeros(1, 2, device=device))
    entity.write_data_to_sim()

  # With lag=1, after 3 steps, ctrl should use target from step 1 (index 1).
  ctrl = sim.data.ctrl[0]
  assert torch.allclose(ctrl, targets[1][0], atol=1e-5)


def test_delayed_actuator_set_lags_overwritten_without_hold_prob(device):
  """Test that set_lags gets overwritten when delay_hold_prob < 1.0.
  
  验证若 delay_hold_prob < 1.0，显式设置的 lag 会在下一次计算时按照既定规则重采样覆盖。
  """
  # Use min_lag=max_lag=2 so resampling always produces 2.
  cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(ROBOT_XML),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        DelayedActuatorCfg(
          base_cfg=BuiltinPositionActuatorCfg(
            target_names_expr=("joint.*",),
            effort_limit=100.0,
            stiffness=80.0,
            damping=10.0,
          ),
          delay_target="position",
          delay_min_lag=2,
          delay_max_lag=2,
          delay_hold_prob=0.0,  # Always resample
        ),
      )
    ),
  )
  entity = Entity(cfg)
  entity, sim = initialize_entity(entity, device, num_envs=1)

  actuator = entity.actuators[0]
  assert isinstance(actuator, DelayedActuator)
  buffer = actuator._delay_buffers["position"]

  # Set lag to 2 (the only valid value, so set_lags won't clamp it).
  actuator.set_lags(torch.tensor([2], device=device))
  assert buffer.current_lags[0] == 2

  # Now manually set _current_lags to 0 to simulate "we want 0".
  # This bypasses clamping to test the resampling behavior.
  buffer._current_lags[0] = 0
  assert buffer.current_lags[0] == 0

  # After compute, with hold_prob=0.0, it resamples to [min_lag, max_lag] = 2.
  entity.set_joint_position_target(torch.zeros(1, 2, device=device))
  entity.set_joint_velocity_target(torch.zeros(1, 2, device=device))
  entity.set_joint_effort_target(torch.zeros(1, 2, device=device))
  entity.write_data_to_sim()

  # Lag should have been resampled back to 2.
  assert buffer.current_lags[0] == 2


def test_delayed_actuator_set_lags_multi_target(device):
  """Test that set_lags sets lags on all delay buffers for multi-target actuator.
  
  验证多目标延迟执行器上调用 set_lags 时，位置与速度等所有内部 DelayBuffer 同步更新。
  """
  cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(ROBOT_XML),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        DelayedActuatorCfg(
          base_cfg=IdealPdActuatorCfg(
            target_names_expr=("joint.*",),
            stiffness=80.0,
            damping=10.0,
          ),
          delay_target=("position", "velocity"),
          delay_min_lag=0,
          delay_max_lag=5,
        ),
      )
    ),
  )

  entity = Entity(cfg)
  model = entity.compile()
  sim_cfg = SimulationCfg()
  sim = Simulation(num_envs=2, cfg=sim_cfg, model=model, device=device)
  entity.initialize(model, sim.model, sim.data, device)

  actuator = entity.actuators[0]
  assert isinstance(actuator, DelayedActuator)

  # Set lags - should apply to both position and velocity buffers.
  lags = torch.tensor([2, 3], device=device)
  actuator.set_lags(lags)

  # Both buffers should have the same lags.
  assert torch.equal(actuator._delay_buffers["position"].current_lags, lags)
  assert torch.equal(actuator._delay_buffers["velocity"].current_lags, lags)
