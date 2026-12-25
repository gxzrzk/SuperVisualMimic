"""Tests for manager config immutability / 管理器配置不可变性测试.

Managers should not mutate the original config objects passed to them.
This allows the same config to be reused across multiple manager instantiations.

本测试模块验证强化学习管理器（ObservationManager, RewardManager 等）对其输入配置对象的不可变性（Immutability）：
- 保持类引用原貌：配置中的 `func` 为类时，管理器内部实例化不可修改原始配置中的类对象为实例对象；
- 多观测组共享项独立性：策略（Policy）与评价器（Critic）组共享同一项配置时，各自独立维护历史步数（`history_length`）等私有状态；
- `get_term_cfg` 返回解析后配置（包含具体类实例），而 `manager.cfg` 与原始配置对象保持未解析的原始元类型；
- 参数结构深度保护：配置参数字典中的 `SceneEntityCfg` 经名字解析映射为索引列表后，原始配置中的 `joint_ids` 等切片保持不受污染。
"""

import inspect
from unittest.mock import Mock

import mujoco
import pytest
import torch
from conftest import get_test_device

from mjlab.entity import Entity, EntityCfg
from mjlab.managers.observation_manager import (
  ObservationGroupCfg,
  ObservationManager,
  ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardManager, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sim.sim import Simulation, SimulationCfg


@pytest.fixture
def device():
  """Test device fixture / 测试设备 Fixture."""
  return get_test_device()


@pytest.fixture
def mock_env(device):
  """Mock environment fixture / Mock 环境 Fixture."""
  env = Mock()
  env.num_envs = 2
  env.device = device
  env.step_dt = 0.02
  env.max_episode_length_s = 10.0
  env.scene = {}
  return env


class ClassObsTerm:
  """Class-based observation term that triggers func mutation.
  
  基于类实现的观测计算项（用于测试管理器是否会错误篡改原始类对象配置）。
  """

  def __init__(self, cfg, env):
    self.device = env.device

  def __call__(self, env):
    return torch.zeros((env.num_envs, 3), device=self.device)


class ClassRewardTerm:
  """Class-based reward term that triggers func mutation.
  
  基于类实现的奖励计算项。
  """

  def __init__(self, cfg, env):
    self.device = env.device

  def __call__(self, env):
    return torch.ones(env.num_envs, device=self.device)


def test_manager_preserves_class_func(mock_env):
  """Managers should not mutate class-based func to instance.

  When term_cfg.func is a class, _resolve_common_term_cfg instantiates it.
  Without copying term_cfg first, this mutates the original config.

  测试当配置项 func 为未实例化的类时，管理器内部解析不能破坏原始配置中的类属性。
  """
  term_cfg = ObservationTermCfg(func=ClassObsTerm, params={})

  assert inspect.isclass(term_cfg.func), "precondition: func should be a class"

  cfg = {"actor": ObservationGroupCfg(terms={"obs1": term_cfg})}
  _ = ObservationManager(cfg, mock_env)

  assert inspect.isclass(term_cfg.func), "func was mutated from class to instance"


def test_observation_shared_terms_between_groups(mock_env):
  """Terms shared between policy and critic groups get independent settings.
  
  测试策略组与评价器组复用相同观测项配置时，各自独立管理历史时序堆叠（如 Actor 5 步，Critic 无堆叠）。
  """
  term_cfg = ObservationTermCfg(func=ClassObsTerm, params={})

  cfg = {
    "actor": ObservationGroupCfg(terms={"obs": term_cfg}, history_length=5),
    "critic": ObservationGroupCfg(terms={"obs": term_cfg}),  # no history
  }

  manager = ObservationManager(cfg, mock_env)

  policy_obs = manager.compute()["actor"]
  critic_obs = manager.compute()["critic"]

  # Policy has history (5 * 3 = 15), critic doesn't (3)
  # Actor 包含 5 步历史（5 * 3 = 15 通道），Critic 不包含历史（3 通道）
  assert isinstance(policy_obs, torch.Tensor)
  assert isinstance(critic_obs, torch.Tensor)
  assert policy_obs.shape[1] == 15  # 3 features * 5 history
  assert critic_obs.shape[1] == 3  # 3 features, no history


def test_get_term_cfg_returns_resolved_config(mock_env):
  """get_term_cfg should return resolved config with func as instance.
  
  测试 get_term_cfg 查询返回包含已实例化 callable 对象的解析后副本，而原始配置及 manager.cfg 依然为类对象。
  """
  term_cfg = ObservationTermCfg(func=ClassObsTerm, params={})

  # Original config has func as a class
  assert inspect.isclass(term_cfg.func), "precondition: func should be a class"

  cfg = {"actor": ObservationGroupCfg(terms={"obs1": term_cfg})}
  manager = ObservationManager(cfg, mock_env)

  # Original config should remain unchanged
  assert inspect.isclass(term_cfg.func), "original config should not be mutated"
  assert inspect.isclass(manager.cfg["actor"].terms["obs1"].func), (
    "manager.cfg should preserve original class"
  )

  # Resolved config should have func as an instance
  resolved_cfg = manager.get_term_cfg("actor", "obs1")
  assert not inspect.isclass(resolved_cfg.func), (
    "get_term_cfg should return resolved config with func as instance"
  )
  assert isinstance(resolved_cfg.func, ClassObsTerm), (
    f"Expected ClassObsTerm instance, got {type(resolved_cfg.func)}"
  )


def test_scene_entity_cfg_in_params_not_mutated(device):
  """SceneEntityCfg in params should not be mutated when resolved.
  
  测试配置 params 字典中嵌套的 SceneEntityCfg 在名称解析并填充 joint_ids 索引后，原始传入对象的属性不被原位篡改。
  """
  # NOTE: 2 joints so selecting one won't optimize to slice(None).
  xml = """
  <mujoco>
    <worldbody>
      <body name="body1" pos="0 0 1">
        <joint name="joint1" type="hinge" axis="0 0 1"/>
        <geom type="sphere" size="0.1" mass="1"/>
        <body name="body2" pos="0.2 0 0">
          <joint name="joint2" type="hinge" axis="0 0 1"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
      </body>
    </worldbody>
  </mujoco>
  """
  entity_cfg = EntityCfg(spec_fn=lambda: mujoco.MjSpec.from_string(xml))
  entity = Entity(entity_cfg)
  model = entity.compile()

  sim = Simulation(num_envs=2, cfg=SimulationCfg(), model=model, device=device)
  entity.initialize(model, sim.model, sim.data, device)

  env = Mock()
  env.num_envs = 2
  env.device = device
  env.max_episode_length_s = 10.0
  env.scene = {"robot": entity}

  # Select only joint1 --> joint_ids will mutate from slice(None) to [0]
  # 仅选定 joint1：未解析前 joint_ids 为 slice(None)，解析后应在副本上变为 [0]
  asset_cfg = SceneEntityCfg(name="robot", joint_names=("joint1",))
  original_joint_ids = asset_cfg.joint_ids  # slice(None) before resolve

  def reward_func(env, asset_cfg):
    del asset_cfg  # Unused
    return torch.ones(env.num_envs, device=env.device)

  term_cfg = RewardTermCfg(
    func=reward_func, params={"asset_cfg": asset_cfg}, weight=1.0
  )

  _ = RewardManager({"reward1": term_cfg}, env)

  assert asset_cfg.joint_ids == original_joint_ids, (
    f"SceneEntityCfg.joint_ids was mutated from {original_joint_ids} to "
    f"{asset_cfg.joint_ids}"
  )
