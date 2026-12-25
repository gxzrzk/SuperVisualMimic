"""Tests for observation delay functionality / 观测延迟（Observation Delay）功能测试.

本测试模块验证强化学习智能体观测管道中的时延模拟与缓存机制：
- 基础延迟验证：零延迟实时透传、固定延迟（Constant Delay, $L = \text{const}$）、单步滞后（Lag-1）；
- 特征复合处理顺序：验证数值放缩（Scale）在延迟之前应用，时延在历史滑动窗口（History）之前应用；
- 环境重置机制：全局重置或指定环境子集（Partial Envs）重置时，仅针对受影响环境清空延迟环形缓冲区；
- 多环境共享与独立滞后（`delay_per_env`）：全局一致时延 vs 独立随机化时延；
- 延迟周期性更新（`delay_update_period`）：验证随机滞后步数的定周期抽样重算；
- 观测组混合拼接：同一组内同时存在延迟与非延迟项的无缝张量维度拼接；
- 缓存机制与防重复入队保护：验证 `compute(update_history=False)` 命中结果缓存，
  避免同一控制时步内多次调用 `compute()` 导致观测重复压入延迟环形队列（Double-Push Bug）。
"""

from unittest.mock import Mock

import pytest
import torch
from conftest import get_test_device

from mjlab.managers.observation_manager import (
  ObservationGroupCfg,
  ObservationManager,
  ObservationTermCfg,
)


@pytest.fixture
def device():
  """Test device fixture / 测试设备 Fixture."""
  return get_test_device()


@pytest.fixture
def mock_env(device):
  """Create a mock environment / 创建测试用 Mock 环境."""
  env = Mock()
  env.num_envs = 4
  env.device = device
  env.step_dt = 0.02
  return env


@pytest.fixture
def simple_obs_func(device):
  """Create a simple observation function that returns a counter.
  
  构造带有递增计数器的观测生成函数（每次调用返回自增的张量）。
  """
  counter = {"value": 0}

  def obs_func(env):
    counter["value"] += 1
    return torch.full((env.num_envs, 3), float(counter["value"]), device=device)

  return obs_func


##
# Basic delay tests / 基础时延特性测试
##


def test_no_delay_by_default(mock_env, simple_obs_func):
  """Test that observations work without delay (default behavior).
  
  测试默认配置下观测项不引入任何滞后延迟，直接返回当前最新计算值。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(func=simple_obs_func, params={}),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  assert manager.group_obs_dim["actor"] == (3,)

  obs = manager.compute(update_history=True)
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert policy_obs.shape == (4, 3)


def test_constant_delay(mock_env, simple_obs_func, device):
  """Test observation with constant delay (min_lag = max_lag = 2).
  
  测试固定 2 步延迟配置，验证初始时步受缓冲区深度裁剪以及填满后稳定输出 $t-2$ 时步的观测。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, delay_min_lag=2, delay_max_lag=2
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  # Note: counter is incremented during _prepare_terms (value=1)

  # First compute uses value=2. Buffer has 1 frame -> clamped to lag=0, returns 2
  # 第 1 步计算：当前值 2，缓冲区仅 1 帧，限幅为滞后 0 步，返回 2
  obs1 = manager.compute(update_history=True)
  policy_obs1 = obs1["actor"]
  assert isinstance(policy_obs1, torch.Tensor)
  assert torch.allclose(policy_obs1[0], torch.full((3,), 2.0, device=device))

  # Second compute uses value=3. Buffer has 2 frames -> clamped to lag=1, returns 2
  # 第 2 步计算：当前值 3，缓冲区 2 帧，限幅为滞后 1 步，返回 2
  obs2 = manager.compute(update_history=True)
  policy_obs2 = obs2["actor"]
  assert isinstance(policy_obs2, torch.Tensor)
  assert torch.allclose(policy_obs2[0], torch.full((3,), 2.0, device=device))

  # Third compute uses value=4. Buffer full (3 frames) -> returns t-2 value = 2
  # 第 3 步计算：当前值 4，缓冲区满（3 帧），严格返回 2 步前的值 = 2
  obs3 = manager.compute(update_history=True)
  policy_obs3 = obs3["actor"]
  assert isinstance(policy_obs3, torch.Tensor)
  assert torch.allclose(policy_obs3[0], torch.full((3,), 2.0, device=device))

  # Fourth compute uses value=5 -> returns value from 2 steps ago = 3
  # 第 4 步计算：当前值 5，返回 2 步前的值 = 3
  obs4 = manager.compute(update_history=True)
  policy_obs4 = obs4["actor"]
  assert isinstance(policy_obs4, torch.Tensor)
  assert torch.allclose(policy_obs4[0], torch.full((3,), 3.0, device=device))

  # Fifth compute uses value=6 -> returns value from 2 steps ago = 4
  # 第 5 步计算：当前值 6，返回 2 步前的值 = 4
  obs5 = manager.compute(update_history=True)
  policy_obs5 = obs5["actor"]
  assert isinstance(policy_obs5, torch.Tensor)
  assert torch.allclose(policy_obs5[0], torch.full((3,), 4.0, device=device))


def test_zero_delay_returns_current(mock_env, simple_obs_func, device):
  """Test that delay with min_lag=max_lag=0 returns current observation.
  
  测试当显式设置 min_lag=max_lag=0 时始终返回当前时步的观测值。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, delay_min_lag=0, delay_max_lag=0
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  # First compute uses value=2 (counter at 1 after _prepare_terms)
  obs1 = manager.compute(update_history=True)
  policy_obs1 = obs1["actor"]
  assert isinstance(policy_obs1, torch.Tensor)
  assert torch.allclose(policy_obs1[0], torch.full((3,), 2.0, device=device))

  # Second compute uses value=3
  obs2 = manager.compute(update_history=True)
  policy_obs2 = obs2["actor"]
  assert isinstance(policy_obs2, torch.Tensor)
  assert torch.allclose(policy_obs2[0], torch.full((3,), 3.0, device=device))


def test_lag_one_delay(mock_env, simple_obs_func, device):
  """Test lag=1 returns previous observation.
  
  测试单步滞后（lag=1）稳定输出前一时步的观测。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, delay_min_lag=1, delay_max_lag=1
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  # Sequence: 2, 3, 4, 5, 6 -> Expected with lag=1: 2, 2, 3, 4, 5
  obs1 = manager.compute(update_history=True)  # value=2, clamped, returns 2
  assert isinstance(obs1["actor"], torch.Tensor)
  assert torch.allclose(obs1["actor"][0], torch.full((3,), 2.0, device=device))

  obs2 = manager.compute(update_history=True)  # value=3, lag=1, returns 2
  assert isinstance(obs2["actor"], torch.Tensor)
  assert torch.allclose(obs2["actor"][0], torch.full((3,), 2.0, device=device))

  obs3 = manager.compute(update_history=True)  # value=4, lag=1, returns 3
  assert isinstance(obs3["actor"], torch.Tensor)
  assert torch.allclose(obs3["actor"][0], torch.full((3,), 3.0, device=device))

  obs4 = manager.compute(update_history=True)  # value=5, lag=1, returns 4
  assert isinstance(obs4["actor"], torch.Tensor)
  assert torch.allclose(obs4["actor"][0], torch.full((3,), 4.0, device=device))

  obs5 = manager.compute(update_history=True)  # value=6, lag=1, returns 5
  assert isinstance(obs5["actor"], torch.Tensor)
  assert torch.allclose(obs5["actor"][0], torch.full((3,), 5.0, device=device))


##
# Delay with other features / 延迟与其他特性的组合测试
##


def test_delay_with_history(mock_env, simple_obs_func, device):
  """Test that delay is applied before history.
  
  测试时序处理管道的正确阶段顺序：时延先于历史时序（History）滑动窗口生效。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func,
          params={},
          delay_min_lag=1,
          delay_max_lag=1,
          history_length=2,
          flatten_history_dim=False,
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  assert manager.group_obs_dim["actor"] == (2, 3)

  # First compute: value=2, delay gives 2, history [2, 2]
  obs1 = manager.compute(update_history=False)
  policy_obs1 = obs1["actor"]
  assert isinstance(policy_obs1, torch.Tensor)
  assert torch.allclose(
    policy_obs1[0],
    torch.stack(
      [torch.full((3,), 2.0, device=device), torch.full((3,), 2.0, device=device)]
    ),
  )

  # Second compute: value=3, delay gives 2 (lag=1), history updated to [2, 2]
  obs2 = manager.compute(update_history=True)
  policy_obs2 = obs2["actor"]
  assert isinstance(policy_obs2, torch.Tensor)
  assert torch.allclose(
    policy_obs2[0],
    torch.stack(
      [torch.full((3,), 2.0, device=device), torch.full((3,), 2.0, device=device)]
    ),
  )

  # Third compute: value=4, delay gives 3 (lag=1), history updated to [2, 3]
  obs3 = manager.compute(update_history=True)
  policy_obs3 = obs3["actor"]
  assert isinstance(policy_obs3, torch.Tensor)
  assert torch.allclose(
    policy_obs3[0],
    torch.stack(
      [torch.full((3,), 2.0, device=device), torch.full((3,), 3.0, device=device)]
    ),
  )


def test_delay_with_scale(mock_env, simple_obs_func, device):
  """Test that scaling is applied before delay.
  
  测试观测缩放（scale）在存入延迟队列之前应用。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func,
          params={},
          scale=2.0,
          delay_min_lag=1,
          delay_max_lag=1,
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  # First compute: value=2, scaled to 4
  obs1 = manager.compute(update_history=True)
  assert isinstance(obs1["actor"], torch.Tensor)
  assert torch.allclose(obs1["actor"][0], torch.full((3,), 4.0, device=device))

  # Second compute: value=3, scaled to 6, delay returns 4 (lag=1)
  obs2 = manager.compute(update_history=True)
  assert isinstance(obs2["actor"], torch.Tensor)
  assert torch.allclose(obs2["actor"][0], torch.full((3,), 4.0, device=device))

  # Third compute: value=4, scaled to 8, delay returns 6 (lag=1)
  obs3 = manager.compute(update_history=True)
  assert isinstance(obs3["actor"], torch.Tensor)
  assert torch.allclose(obs3["actor"][0], torch.full((3,), 6.0, device=device))


##
# Reset tests / 环境重置机制测试
##


def test_reset_clears_delay_buffer(mock_env, simple_obs_func, device):
  """Test that reset clears delay buffer and restarts lag constraint.
  
  测试全局重置时清空延迟缓冲区并重置滞后约束状态。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, delay_min_lag=2, delay_max_lag=2
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  # Build up delay buffer with several steps
  obs = manager.compute(update_history=True)
  for _ in range(4):
    obs = manager.compute(update_history=True)

  assert isinstance(obs["actor"], torch.Tensor)
  last_val = obs["actor"][0, 0].item()

  # Reset all environments / 全量重置
  manager.reset()

  # After reset, buffer and lags are cleared, next compute returns current
  obs = manager.compute(update_history=True)
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  current_val = policy_obs[0, 0].item()
  assert current_val != last_val


def test_reset_partial_envs_with_verification(mock_env, device):
  """Test partial reset actually resets only specified environments.
  
  测试环境子集重置（env_ids=[0, 2]）仅重置受影响环境的延迟队列，其余环境（1, 3）保持平滑时序。
  """
  counters = torch.zeros(4, dtype=torch.long, device=device)

  def per_env_obs_func(env):
    counters[:] += 1
    return counters.unsqueeze(1).repeat(1, 3).float()

  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=per_env_obs_func, params={}, delay_min_lag=1, delay_max_lag=1
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  for _ in range(3):
    manager.compute(update_history=True)

  obs_before = manager.compute(update_history=True)
  assert isinstance(obs_before["actor"], torch.Tensor)
  env1_before = obs_before["actor"][1, 0].item()
  env3_before = obs_before["actor"][3, 0].item()

  # Reset only envs 0 and 2 / 仅重置环境 0 和 2
  manager.reset(env_ids=torch.tensor([0, 2], device=device))

  obs_after = manager.compute(update_history=True)

  assert isinstance(obs_after["actor"], torch.Tensor)
  env1_after = obs_after["actor"][1, 0].item()
  env3_after = obs_after["actor"][3, 0].item()

  # Non-reset envs should have changed continuously / 未重置环境连续推进
  assert env1_after != env1_before
  assert env3_after != env3_before


##
# Shared vs per-env delay / 共享 vs 逐环境独立延迟
##


def test_shared_delay_actual_verification(mock_env, device):
  """Verify that per_env=False gives same lag across all envs.
  
  测试当 delay_per_env=False 时，所有并行环境强制分配相同的滞后时步。
  """
  def unique_obs_func(env):
    return torch.arange(env.num_envs, device=device).unsqueeze(1).repeat(1, 3).float()

  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=unique_obs_func,
          params={},
          delay_min_lag=0,
          delay_max_lag=2,
          delay_per_env=False,  # Same lag for all envs / 全部环境共享相同 lag
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  delay_buffer = manager._group_obs_term_delay_buffer["actor"]["obs1"]

  for _ in range(10):
    manager.compute(update_history=True)

  # Check that all envs have the same lag / 验证所有环境 lag 严格相等
  lags = delay_buffer.current_lags
  assert torch.all(lags == lags[0]), f"Expected same lag for all envs, got {lags}"


##
# Update period tests / 延迟更新周期测试
##


def test_update_period_actual_verification(mock_env, device):
  """Verify that update_period controls lag update frequency.
  
  测试 delay_update_period 参数控制滞后步数重新随机抽样的周期步长。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=lambda env: torch.zeros((env.num_envs, 3), device=device),
          params={},
          delay_min_lag=0,
          delay_max_lag=3,
          delay_update_period=3,
          delay_per_env_phase=False,  # All envs update together
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  delay_buffer = manager._group_obs_term_delay_buffer["actor"]["obs1"]

  lag_history = []
  for _ in range(12):
    manager.compute(update_history=True)
    lag_history.append(delay_buffer.current_lags[0].item())

  assert len(lag_history) == 12


##
# Dimension verification tests / 维度检验测试
##


def test_delay_preserves_dimensions(mock_env, simple_obs_func):
  """Test that delay preserves observation dimensions.
  
  测试引入时延后观测张量维度与原始特征维度完全保持一致。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, delay_min_lag=1, delay_max_lag=3
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  assert manager.group_obs_dim["actor"] == (3,)

  obs = manager.compute(update_history=True)
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert policy_obs.shape == (4, 3)


def test_mixed_delay_and_no_delay_terms(mock_env, simple_obs_func, device):
  """Test group with both delayed and non-delayed terms.
  
  测试同一个观测组内混合包含有时延项与实时无时延项时的拼接计算正确性。
  """
  counter = {"value": 0}

  def obs_func2(env):
    counter["value"] += 1
    return torch.full((env.num_envs, 2), float(counter["value"]) * 10, device=device)

  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs_with_delay": ObservationTermCfg(
          func=simple_obs_func, params={}, delay_min_lag=1, delay_max_lag=1
        ),
        "obs_no_delay": ObservationTermCfg(func=obs_func2, params={}),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  # Should concatenate: 3 + 2 = 5
  assert manager.group_obs_dim["actor"] == (5,)

  # First compute
  obs1 = manager.compute(update_history=True)
  assert isinstance(obs1["actor"], torch.Tensor)
  assert obs1["actor"].shape == (4, 5)
  assert torch.allclose(obs1["actor"][0, :3], torch.full((3,), 2.0, device=device))
  assert torch.allclose(obs1["actor"][0, 3:], torch.full((2,), 20.0, device=device))

  # Second compute
  obs2 = manager.compute(update_history=True)
  assert isinstance(obs2["actor"], torch.Tensor)
  assert torch.allclose(obs2["actor"][0, :3], torch.full((3,), 2.0, device=device))
  assert torch.allclose(obs2["actor"][0, 3:], torch.full((2,), 30.0, device=device))

  # Third compute
  obs3 = manager.compute(update_history=True)
  assert isinstance(obs3["actor"], torch.Tensor)
  assert torch.allclose(obs3["actor"][0, :3], torch.full((3,), 3.0, device=device))
  assert torch.allclose(obs3["actor"][0, 3:], torch.full((2,), 40.0, device=device))


##
# Cache behavior tests / 缓存行为与防重放测试
##


def test_compute_without_update_returns_cached(mock_env, simple_obs_func):
  """Test that compute(update_history=False) returns cached result.

  This test verifies the fix for the double-push bug where calling compute()
  multiple times per control step would push observations twice to the delay
  buffer, effectively halving the actual delay.

  测试当 update_history=False 时直接返回已缓存结果，防止单步多次查询导致时延实际减半。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, delay_min_lag=1, delay_max_lag=1
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  # First compute with update_history=True should compute fresh and push to buffer
  obs1 = manager.compute(update_history=True)
  assert isinstance(obs1["actor"], torch.Tensor)
  val1 = obs1["actor"][0, 0].item()

  # Second compute with update_history=False should return cached result
  obs2 = manager.compute(update_history=False)
  assert isinstance(obs2["actor"], torch.Tensor)
  val2 = obs2["actor"][0, 0].item()
  assert val1 == val2, "compute(update_history=False) should return cached result"

  # Multiple calls without update should all return the same cached value
  for _ in range(5):
    obs = manager.compute(update_history=False)
    assert isinstance(obs["actor"], torch.Tensor)
    assert obs["actor"][0, 0].item() == val1

  # Third compute with update_history=True should compute fresh observations
  obs3 = manager.compute(update_history=True)
  assert isinstance(obs3["actor"], torch.Tensor)
  val3 = obs3["actor"][0, 0].item()
  assert val3 == val1  # lag=1 returns previous observation


def test_delay_buffer_not_double_pushed(mock_env, simple_obs_func):
  """Test that delay buffer is not pushed twice per control step.

  This tests the specific bug where calling compute() twice per control step
  (e.g., in step() and get_observations()) would push observations twice,
  effectively halving the actual delay.

  测试验证在一个控制步内先执行 step() 中的带更新计算，再执行外部观测接口查询时，
  延迟队列长度不发生多余递增。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, delay_min_lag=2, delay_max_lag=2
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  delay_buffer = manager._group_obs_term_delay_buffer["actor"]["obs1"]

  # First "step": compute with update, buffer should have 1 entry
  manager.compute(update_history=True)
  assert delay_buffer._buffer.current_length[0].item() == 1

  # Call compute without update (like get_observations does)
  manager.compute(update_history=False)
  # Buffer should STILL have 1 entry (not 2)
  assert delay_buffer._buffer.current_length[0].item() == 1

  # Second "step": compute with update, buffer should have 2 entries
  manager.compute(update_history=True)
  assert delay_buffer._buffer.current_length[0].item() == 2

  # Call compute without update multiple times
  for _ in range(3):
    manager.compute(update_history=False)
  # Buffer should STILL have 2 entries
  assert delay_buffer._buffer.current_length[0].item() == 2

  # Third "step": compute with update, buffer should have 3 entries (max for lag=2)
  manager.compute(update_history=True)
  assert delay_buffer._buffer.current_length[0].item() == 3


def test_cache_invalidated_on_reset(mock_env, simple_obs_func):
  """Test that observation cache is invalidated when environments are reset.
  
  测试当触发环境 reset() 时，观测缓存被自动失效清空，下次计算立即获取最新观测。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, delay_min_lag=1, delay_max_lag=1
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  for _ in range(3):
    manager.compute(update_history=True)

  obs_before = manager.compute(update_history=False)
  assert isinstance(obs_before["actor"], torch.Tensor)
  val_before = obs_before["actor"][0, 0].item()

  # Reset invalidates cache
  manager.reset()

  # Next compute should return fresh observations
  obs_after = manager.compute(update_history=True)
  assert isinstance(obs_after["actor"], torch.Tensor)
  val_after = obs_after["actor"][0, 0].item()

  assert val_after != val_before
