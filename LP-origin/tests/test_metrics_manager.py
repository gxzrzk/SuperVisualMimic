"""Tests for metrics manager functionality / 训练指标管理器（MetricsManager）测试.

本测试模块验证指标管理器（MetricsManager）在强化学习训练过程中的统计监控行为：
- 回合平均指标与重置（Episode Averages & Reset）：支持在部分环境终止时计算该环境子集的步均平均值并清零计数；
- 提前终止与多环境步长解耦：针对各并行环境不同存活步数（Variable Episode Length），精确基于各自的累计步数计算步均指标；
- 基于类的状态化指标项（Class-based Metric）：验证重置信号在具体环境索引切片（`env_ids`）上的准确定向分发；
- 空对象模式（NullMetricsManager）：在无需监控时提供轻量化且不抛异常的接口实现；
- 配置项过滤机制：支持安全跳过配置字典中值为 `None` 的无效项。
"""

from unittest.mock import Mock

import pytest
import torch

from mjlab.managers.metrics_manager import (
  MetricsManager,
  MetricsTermCfg,
  NullMetricsManager,
)


class SimpleTestMetric:
  """A class-based metric that tracks state.
  
  基于类实现并维护内部状态的测试指标项。
  """

  def __init__(self, cfg: MetricsTermCfg, env):
    self.call_count = torch.zeros(env.num_envs, device=env.device)

  def __call__(self, env, **kwargs):
    self.call_count += 1
    return torch.ones(env.num_envs, device=env.device) * 0.5

  def reset(self, env_ids: torch.Tensor | None = None, env=None):
    if env_ids is not None and len(env_ids) > 0:
      self.call_count[env_ids] = 0


@pytest.fixture
def mock_env():
  """Mock environment fixture / Mock 环境 Fixture."""
  env = Mock()
  env.num_envs = 4
  env.device = "cpu"
  env.scene = {"robot": Mock()}
  return env


def test_episode_averages_and_reset(mock_env):
  """Compute for N steps, reset a subset, verify averages and zeroing.
  
  测试连续推进 N 步后，重置指定子集环境，验证计算所得的回合平均指标及累计和的精准清零。
  """
  cfg = {
    "term": MetricsTermCfg(
      func=lambda env: torch.ones(env.num_envs, device=env.device) * 0.5,
      params={},
    )
  }
  manager = MetricsManager(cfg, mock_env)

  for _ in range(10):
    manager.compute()

  info = manager.reset(env_ids=torch.tensor([0, 1]))

  # Each env: sum=5.0, count=10, avg=0.5. Mean across 2 reset envs = 0.5
  # 各环境单步累加和为 5.0，步数 10，均值 0.5；重置环境的批次均值为 0.5
  assert info["Episode_Metrics/term"].item() == pytest.approx(0.5)
  # Reset envs zeroed; non-reset envs untouched / 已重置环境清零，未重置环境保持原状
  assert manager._episode_sums["term"][0] == 0.0
  assert manager._step_count[0] == 0
  assert manager._episode_sums["term"][2] == pytest.approx(5.0)
  assert manager._step_count[2] == 10


def test_early_termination_uses_per_env_step_count(mock_env):
  """Envs with different episode lengths get correct per-step averages.
  
  测试不同环境由于提前终止导致回合长度不一时，步均指标依据各自环境的实际运行步数正确归一化。
  """
  step = [0]

  def step_dependent_metric(env):
    step[0] += 1
    return torch.full((env.num_envs,), float(step[0]), device=env.device)

  cfg = {"m": MetricsTermCfg(func=step_dependent_metric, params={})}
  manager = MetricsManager(cfg, mock_env)

  # 4 steps for all envs: values are 1, 2, 3, 4
  # 全体环境前 4 步累加：值分别为 1, 2, 3, 4
  for _ in range(4):
    manager.compute()
  # Env 0: sum=10, count=4. Reset it (env 1 keeps accumulating)
  # 环境 0: sum=10, 步数=4，触发重置（环境 1 保持继续累加）
  manager.reset(env_ids=torch.tensor([0]))

  # 2 more steps: values are 5, 6 / 额外推进 2 步，值分别为 5, 6
  for _ in range(2):
    manager.compute()
  # Env 0: sum=11, count=2, avg=5.5
  # Env 1: sum=21, count=6, avg=3.5
  info = manager.reset(env_ids=torch.tensor([0, 1]))
  # Mean of [5.5, 3.5] = 4.5
  assert info["Episode_Metrics/m"].item() == pytest.approx(4.5)


def test_class_based_metric_reset_targets_correct_envs(mock_env):
  """Class-based term's reset() is called with the correct env_ids.
  
  测试基于类的状态化指标在调用 reset 时，仅在指定的 env_ids 对应的局部状态上清零。
  """
  cfg = {"term": MetricsTermCfg(func=SimpleTestMetric, params={})}
  manager = MetricsManager(cfg, mock_env)
  term = manager._class_term_cfgs[0].func

  for _ in range(10):
    manager.compute()

  # Reset envs 0 and 2 / 仅重置环境 0 和 2
  manager.reset(env_ids=torch.tensor([0, 2]))

  assert term.call_count[0] == 0
  assert term.call_count[1] == 10
  assert term.call_count[2] == 0
  assert term.call_count[3] == 10


def test_null_metrics_manager(mock_env):
  """NullMetricsManager doesn't crash and returns empty dict on reset.
  
  测试空指标管理器（NullMetricsManager）能够安全调用 compute 与 reset 并返回空字典。
  """
  manager = NullMetricsManager()
  manager.compute()
  assert manager.reset(env_ids=torch.tensor([0])) == {}


def test_none_terms_are_skipped(mock_env):
  """None terms in config are skipped without error.
  
  测试配置字典中被显式设为 None 的指标项被自动忽略且不报错。
  """
  cfg: dict[str, MetricsTermCfg | None] = {
    "valid": MetricsTermCfg(
      func=lambda env: torch.ones(env.num_envs, device=env.device),
      params={},
    ),
    "skipped": None,
  }
  manager = MetricsManager(cfg, mock_env)  # type: ignore[arg-type]
  assert manager._term_names == ["valid"]
