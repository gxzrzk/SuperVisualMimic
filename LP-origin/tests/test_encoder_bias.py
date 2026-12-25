r"""Tests for encoder bias simulation (关节编码器零点偏置仿真测试).

在机器人 Sim2Real 迁移中，电机编码器安装与标定存在零点偏置偏差（Encoder Bias $b$）：
1. 状态观测空间（Observations）：
   策略网络感知带偏置的关节读数：
   $$q_{\text{obs}} = q_{\text{true}} + b$$
2. 动作控制空间（Actions）：
   策略输出的期望位置指令在下发到底层仿真/驱动器前扣除偏置量：
   $$q^*_{\text{sim}} = q^*_{\text{cmd}} - b$$
3. 动力学物理量保真：
   关节实际物理限位与接触碰撞仅取决于真实位置 $q_{\text{true}}$；关节速度不受常数偏置影响（$\frac{d}{dt} b = 0$）。
4. 闭环物理等价性验证与启动事件（startup event）随机化采样测试。
"""

from collections.abc import Callable
from functools import partial

import mujoco
import pytest
import torch
from conftest import get_test_device

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg

# =============================================================================
# Test fixtures and helpers (测试夹具与轻量滑块模型)
# =============================================================================

SLIDING_MASS_XML = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <body name="mass" pos="0 0 0">
      <joint name="slide" type="slide" axis="1 0 0" range="-1 1" limited="true"/>
      <geom name="mass_geom" type="sphere" size="0.1" mass="1.0"/>
    </body>
  </worldbody>
  <sensor>
    <jointpos name="slide_pos" joint="slide"/>
  </sensor>
</mujoco>
"""


def _make_robot_cfg():
  """辅助函数：创建滑块实体配置。"""
  return EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(SLIDING_MASS_XML),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        BuiltinPositionActuatorCfg(
          target_names_expr=(".*",), stiffness=1000.0, damping=100.0
        ),
      )
    ),
  )


def _make_env_cfg(
  obs_func: Callable | None = None,
  num_envs: int = 2,
  events: dict | None = None,
) -> ManagerBasedRlEnvCfg:
  """辅助函数：构建带观测与动作映射的强化学习测试环境配置。"""
  if obs_func is None:
    obs_func = partial(mdp.joint_pos_rel, biased=True)
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=num_envs,
      extent=1.0,
      entities={"robot": _make_robot_cfg()},
    ),
    observations={
      "actor": ObservationGroupCfg(
        terms={"obs": ObservationTermCfg(func=obs_func)},
      ),
    },
    actions={
      "joint_pos": mdp.JointPositionActionCfg(
        entity_name="robot", actuator_names=(".*",), scale=1.0
      )
    },
    events=events or {},
    sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.002, iterations=1)),
    decimation=1,
    episode_length_s=10.0,
  )


@pytest.fixture(scope="module")
def device():
  """返回测试张量运行设备（CPU 或 CUDA）。"""
  return get_test_device()


# =============================================================================
# EntityData.encoder_bias field tests (实体数据缓存字段测试)
# =============================================================================


def test_encoder_bias_initialized_to_zero(device):
  """encoder_bias should be zeros with shape (num_envs, num_joints).
  
  验证 encoder_bias 初始化全为 0 且维度为 (num_envs, num_joints)。
  """
  env = ManagerBasedRlEnv(cfg=_make_env_cfg(num_envs=4), device=device)
  env.reset()

  robot = env.scene["robot"]
  assert robot.data.encoder_bias.shape == (4, 1)
  assert (robot.data.encoder_bias == 0).all()

  env.close()


def test_encoder_bias_can_be_set_per_env(device):
  """encoder_bias can be set differently per environment.
  
  验证每个并行环境可以独立设置不同的编码器零点偏置。
  """
  env = ManagerBasedRlEnv(cfg=_make_env_cfg(), device=device)
  env.reset()

  robot = env.scene["robot"]
  robot.data.encoder_bias[0, 0] = 0.1
  robot.data.encoder_bias[1, 0] = -0.2

  assert robot.data.encoder_bias[0, 0].item() == pytest.approx(0.1)
  assert robot.data.encoder_bias[1, 0].item() == pytest.approx(-0.2)

  env.close()


def test_joint_pos_biased_equals_joint_pos_plus_bias(device):
  """joint_pos_biased property should return joint_pos + encoder_bias.
  
  验证 joint_pos_biased 属性计算公式严格为：
  $$q_{\text{biased}} = q_{\text{true}} + b_{\text{encoder}}$$
  """
  env = ManagerBasedRlEnv(cfg=_make_env_cfg(), device=device)
  env.reset()

  robot = env.scene["robot"]
  robot.data.encoder_bias[:, 0] = 0.25

  torch.testing.assert_close(
    robot.data.joint_pos_biased, robot.data.joint_pos + robot.data.encoder_bias
  )

  env.close()


# =============================================================================
# Observation tests (观测项偏置影响测试)
# =============================================================================


def test_joint_pos_rel_includes_encoder_bias(device):
  """joint_pos_rel observation should include encoder_bias.
  
  验证相对关节位置观测项（joint_pos_rel）在开启 biased=True 时包含编码器偏置。
  """
  env = ManagerBasedRlEnv(cfg=_make_env_cfg(), device=device)
  env.reset()

  robot = env.scene["robot"]
  bias = 0.5

  obs_before = env.observation_manager.compute()["actor"]
  assert isinstance(obs_before, torch.Tensor)
  obs_before = obs_before.clone()
  robot.data.encoder_bias[:, 0] = bias
  env.observation_manager._obs_buffer = None  # Invalidate cache (清除观测缓存).
  obs_after = env.observation_manager.compute()["actor"]

  # Observation should increase by bias amount (观测值应精确增加偏置量).
  torch.testing.assert_close(obs_after, obs_before + bias, atol=1e-5, rtol=0)

  env.close()


def test_joint_vel_rel_ignores_encoder_bias(device):
  """joint_vel_rel should NOT include encoder_bias (bias is constant, d/dt = 0).
  
  验证关节速度观测不受偏置影响：由于偏置为恒定静态量，其时间导数为零。
  """
  env = ManagerBasedRlEnv(cfg=_make_env_cfg(obs_func=mdp.joint_vel_rel), device=device)
  env.reset()

  robot = env.scene["robot"]

  obs_before = env.observation_manager.compute()["actor"]
  assert isinstance(obs_before, torch.Tensor)
  obs_before = obs_before.clone()
  robot.data.encoder_bias[:, 0] = 0.5
  env.observation_manager._obs_buffer = None
  obs_after = env.observation_manager.compute()["actor"]

  torch.testing.assert_close(obs_before, obs_after, atol=1e-6, rtol=0)

  env.close()


# =============================================================================
# Action tests (动作项偏置补偿测试)
# =============================================================================


def test_position_action_subtracts_encoder_bias(device):
  """JointPositionAction should subtract encoder_bias from commands.
  
  验证 JointPositionAction 在向仿真写入控制目标时自动扣除偏置：$q^* = a_{\text{cmd}} - b$。
  """
  env = ManagerBasedRlEnv(cfg=_make_env_cfg(), device=device)
  env.reset()

  robot = env.scene["robot"]
  robot.data.encoder_bias[0, 0] = 0.0
  robot.data.encoder_bias[1, 0] = 0.3

  # Same command to both envs (对两个环境发送相同的控制指令 0.5).
  env.step(torch.tensor([[0.5], [0.5]], device=device))

  # Actual targets should differ by bias (环境 0 为 0.5，环境 1 为 0.5 - 0.3 = 0.2).
  assert robot.data.joint_pos_target[0, 0].item() == pytest.approx(0.5, abs=1e-5)
  assert robot.data.joint_pos_target[1, 0].item() == pytest.approx(0.2, abs=1e-5)

  env.close()


# =============================================================================
# End-to-end consistency test (端到端物理等价性测试)
# =============================================================================


def test_bias_compensation_produces_identical_physical_behavior(device):
  """Envs with different biases should have identical physics when compensated.

  If env0 has bias=0 and env1 has bias=0.3, and we want both to reach physical
  position 0.4, we command:
    - env0: 0.4 (in encoder frame)
    - env1: 0.7 (in encoder frame, which becomes 0.4 after bias subtraction)

  Both should reach the same physical position. Their observations should differ
  by the bias amount.
  
  端到端验证：针对同一物理目标位置 0.4，通过在编码器坐标系中加上各自偏置下发动作，
  两环境最终收敛到完全一致的真实物理位置，而观测读数差恰为两环境的偏置之差。
  """
  env = ManagerBasedRlEnv(cfg=_make_env_cfg(), device=device)
  env.reset()

  robot = env.scene["robot"]
  bias_env0, bias_env1 = 0.0, 0.3
  robot.data.encoder_bias[0, 0] = bias_env0
  robot.data.encoder_bias[1, 0] = bias_env1

  # Command same physical target via encoder frame (通过编码器系指令控制相同物理目标).
  target_physical = 0.4
  action = torch.tensor(
    [[target_physical + bias_env0], [target_physical + bias_env1]], device=device
  )

  for _ in range(100):
    env.step(action)

  # Physical positions should match (物理实际位置严格相等).
  pos_env0 = robot.data.joint_pos[0, 0].item()
  pos_env1 = robot.data.joint_pos[1, 0].item()
  assert pos_env0 == pytest.approx(pos_env1, abs=1e-4)

  # Observations should differ by bias (观测值差值严格等于偏置差).
  env.observation_manager._obs_buffer = None
  obs = env.observation_manager.compute()["actor"]
  assert isinstance(obs, torch.Tensor)
  obs_diff = obs[1, 0].item() - obs[0, 0].item()
  assert obs_diff == pytest.approx(bias_env1 - bias_env0, abs=1e-4)

  env.close()


# =============================================================================
# Event randomization test (事件随机化重置测试)
# =============================================================================


def test_randomize_encoder_bias_event(device):
  """randomize_encoder_bias should sample values within specified range.
  
  验证通过 EventTermCfg 注册的 mdp.dr.encoder_bias 事件项在启动时能将偏置均匀采样至指定范围 [-0.1, 0.1]。
  """
  env_cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=100,
      extent=10.0,
      entities={"robot": _make_robot_cfg()},
    ),
    observations={
      "actor": ObservationGroupCfg(
        terms={"obs": ObservationTermCfg(func=partial(mdp.joint_pos_rel, biased=True))},
      ),
    },
    actions={
      "joint_pos": mdp.JointPositionActionCfg(
        entity_name="robot", actuator_names=(".*",), scale=1.0
      )
    },
    events={
      "randomize_bias": EventTermCfg(
        func=mdp.dr.encoder_bias,
        mode="startup",
        params={"bias_range": (-0.1, 0.1), "asset_cfg": SceneEntityCfg("robot")},
      )
    },
    sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.002, iterations=1)),
    decimation=1,
    episode_length_s=10.0,
  )

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env.reset()

  biases = env.scene["robot"].data.encoder_bias[:, 0]
  assert (biases >= -0.1).all() and (biases <= 0.1).all()
  assert biases.std() > 0.01  # Not all identical (验证多环境样本具有随机多样性).

  env.close()
