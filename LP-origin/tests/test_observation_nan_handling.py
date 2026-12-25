"""Tests for observation NaN handling functionality / 观测数值异常（NaN/Inf）处理机制测试.

本测试模块验证强化学习观测管理器对非数值（NaN / Inf）异常的处理策略与防御机制：
- 策略模式（nan_policy）：
  * `disabled`：直接透传不做检查；
  * `sanitize`：静默将 NaN/Inf 修复替换为 0.0；
  * `warn`：记录标准日志告警并修复替换为 0.0；
  * `error`：抛出明确的 ValueError 异常并指示具体异常项与环境索引；
- 逐项检测 vs 终态检测（`nan_check_per_term`）：精准定位故障源项 vs 检查拼接后总张量；
- 非拼接字典输出（`concatenate_terms=False`）下的数值清洗；
- 防污染入队机制：确保非数值在压入时延队列（Delay Buffer）或时序历史队列（History Buffer）之前被提前拦截清洗；
- 算子复合交互：在缩放（Scale）与裁剪（Clip）作用下的数值修复稳定性；
- 负无穷（Negative Infinity, $-\infty$）的同等有效过滤处理。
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


def test_nan_disabled_policy_no_check(mock_env, device):
  """Policy='disabled' should pass through NaNs unchanged.
  
  测试 nan_policy='disabled' 时不进行数值合法性检查，允许 NaN 原始透传。
  """
  def obs_with_nan(env):
    obs = torch.ones((env.num_envs, 3), device=device)
    obs[1, 1] = float("nan")
    return obs

  cfg = {
    "actor": ObservationGroupCfg(
      terms={"obs1": ObservationTermCfg(func=obs_with_nan, params={})},
      nan_policy="disabled",
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert torch.isnan(policy_obs[1, 1])  # NaN should pass through / 保持 NaN


def test_nan_sanitize_policy_silently_fixes(mock_env, device):
  """Policy='sanitize' should zero NaNs without warning.
  
  测试 nan_policy='sanitize' 静默将 NaN 和 Inf 重置置零且不抛出日志警告。
  """
  def obs_with_nan(env):
    obs = torch.ones((env.num_envs, 3), device=device)
    obs[1, 1] = float("nan")
    obs[2, 0] = float("inf")
    return obs

  cfg = {
    "actor": ObservationGroupCfg(
      terms={"obs1": ObservationTermCfg(func=obs_with_nan, params={})},
      nan_policy="sanitize",
      nan_check_per_term=True,
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert not torch.isnan(policy_obs).any()
  assert not torch.isinf(policy_obs).any()
  assert policy_obs[1, 1] == 0.0
  assert policy_obs[2, 0] == 0.0


def test_nan_warn_policy_logs_and_sanitizes(mock_env, device, capsys):
  """Policy='warn' should log warning and sanitize.
  
  测试 nan_policy='warn' 打印包含具体组名和项名的告警日志并完成数据置零修复。
  """
  def obs_with_nan(env):
    obs = torch.ones((env.num_envs, 3), device=device)
    obs[1, 1] = float("nan")
    return obs

  cfg = {
    "actor": ObservationGroupCfg(
      terms={"obs1": ObservationTermCfg(func=obs_with_nan, params={})},
      nan_policy="warn",
      nan_check_per_term=True,
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  captured = capsys.readouterr()
  assert "ObservationManager" in captured.out
  assert "NaN/Inf" in captured.out
  assert "actor/obs1" in captured.out
  assert "Sanitizing" in captured.out

  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert not torch.isnan(policy_obs).any()
  assert policy_obs[1, 1] == 0.0


def test_nan_error_policy_raises(mock_env, device):
  """Policy='error' should raise ValueError with context.
  
  测试 nan_policy='error' 触发时抛出 ValueError 并详细指明出错项与环境 ID。
  """
  def obs_with_nan(env):
    obs = torch.ones((env.num_envs, 3), device=device)
    obs[1, 1] = float("nan")
    return obs

  cfg = {
    "actor": ObservationGroupCfg(
      terms={"obs1": ObservationTermCfg(func=obs_with_nan, params={})},
      nan_policy="error",
      nan_check_per_term=True,
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  with pytest.raises(ValueError) as excinfo:
    manager.compute()

  assert "NaN/Inf detected" in str(excinfo.value)
  assert "actor/obs1" in str(excinfo.value)
  assert "1" in str(excinfo.value)  # Environment ID / 环境编号 1


def test_nan_check_per_term_identifies_source(mock_env, device, capsys):
  """Per-term checking should identify which term has NaN.
  
  测试开启 nan_check_per_term=True 时，仅对存在异常的具体项进行告警输出，正常项不受影响。
  """
  def clean_obs(env):
    return torch.ones((env.num_envs, 3), device=device)

  def obs_with_nan(env):
    obs = torch.ones((env.num_envs, 3), device=device)
    obs[1, 1] = float("nan")
    return obs

  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "clean": ObservationTermCfg(func=clean_obs, params={}),
        "problematic": ObservationTermCfg(func=obs_with_nan, params={}),
      },
      nan_policy="warn",
      nan_check_per_term=True,
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  # Check that only problematic term is logged / 验证仅报错项被日志记录
  captured = capsys.readouterr()
  assert "actor/problematic" in captured.out
  assert "actor/clean" not in captured.out

  # Both terms should be sanitized in output / 最终输出张量无任何 NaN
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert not torch.isnan(policy_obs).any()


def test_nan_check_final_only(mock_env, device, capsys):
  """Final-only checking should check concatenated result.
  
  测试关闭 nan_check_per_term（仅终态检测）时，直接在组级别记录告警而省略逐项细分耗时。
  """
  def obs_with_nan(env):
    obs = torch.ones((env.num_envs, 3), device=device)
    obs[1, 1] = float("nan")
    return obs

  cfg = {
    "actor": ObservationGroupCfg(
      terms={"obs1": ObservationTermCfg(func=obs_with_nan, params={})},
      nan_policy="warn",
      nan_check_per_term=False,  # Check only final result / 仅检查最终拼接张量
      concatenate_terms=True,
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  # Should log group name, not term name / 记录组名 actor 而非项名
  captured = capsys.readouterr()
  assert "actor" in captured.out
  assert "actor/obs1" not in captured.out

  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert not torch.isnan(policy_obs).any()


def test_nan_check_dict_output(mock_env, device):
  """NaN checking should work with non-concatenated dict output.
  
  测试未开启 concatenate_terms（输出为字典结构）时的异常过滤能力。
  """
  def obs_with_nan(env):
    obs = torch.ones((env.num_envs, 3), device=device)
    obs[1, 1] = float("nan")
    return obs

  cfg = {
    "actor": ObservationGroupCfg(
      terms={"obs1": ObservationTermCfg(func=obs_with_nan, params={})},
      nan_policy="sanitize",
      concatenate_terms=False,
      nan_check_per_term=False,
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  policy: dict[str, torch.Tensor] = obs["actor"]  # type: ignore[assignment]
  policy_obs = policy["obs1"]
  assert not torch.isnan(policy_obs).any()
  assert policy_obs[1, 1] == 0.0


def test_nan_before_delay_buffer(mock_env, device):
  """NaN should be sanitized before entering delay buffer.
  
  测试非数值在存入延迟队列（Delay Buffer）之前得到修复，避免污染后续多步历史。
  """
  call_count = [0]

  def obs_with_nan(env):
    obs = torch.ones((env.num_envs, 3), device=device)
    # Only inject NaN on first call / 仅在首步注入 NaN
    if call_count[0] == 0:
      obs[1, 1] = float("nan")
    call_count[0] += 1
    return obs

  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=obs_with_nan,
          params={},
          delay_min_lag=1,
          delay_max_lag=1,  # 1-step delay / 1 步时延
        )
      },
      nan_policy="sanitize",
      nan_check_per_term=True,
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  # First compute: NaN should be sanitized before entering delay buffer
  obs1 = manager.compute(update_history=True)
  obs1_policy = obs1["actor"]
  assert isinstance(obs1_policy, torch.Tensor)
  assert not torch.isnan(obs1_policy).any()

  # Second compute: should get sanitized value from buffer
  obs2 = manager.compute(update_history=True)
  obs2_policy = obs2["actor"]
  assert isinstance(obs2_policy, torch.Tensor)
  assert not torch.isnan(obs2_policy).any()


def test_nan_before_history_buffer(mock_env, device):
  """NaN should be sanitized before entering history buffer.
  
  测试非数值在压入时序滑动队列（History Buffer）之前被提前清洗，保证回溯历史全时段纯净。
  """
  call_count = [0]

  def obs_with_nan(env):
    obs = torch.ones((env.num_envs, 3), device=device)
    # Inject NaN on first call
    if call_count[0] == 0:
      obs[1, 1] = float("nan")
    call_count[0] += 1
    return obs

  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=obs_with_nan, params={}, history_length=3, flatten_history_dim=True
        )
      },
      nan_policy="sanitize",
      nan_check_per_term=True,
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  # First compute: NaN should be sanitized
  obs1 = manager.compute(update_history=True)
  obs1_policy = obs1["actor"]
  assert isinstance(obs1_policy, torch.Tensor)
  assert not torch.isnan(obs1_policy).any()

  # Subsequent computes should also have no NaN from history
  for _ in range(3):
    obs = manager.compute(update_history=True)
    obs_policy = obs["actor"]
    assert isinstance(obs_policy, torch.Tensor)
    assert not torch.isnan(obs_policy).any()


def test_nan_handling_with_multiple_groups(mock_env, device):
  """NaN handling should work independently for multiple groups.
  
  测试多观测组独立设定不同 NaN 处理策略（如 actor 组 sanitize，critic 组 disabled）。
  """
  def obs_with_nan(env):
    obs = torch.ones((env.num_envs, 3), device=device)
    obs[1, 1] = float("nan")
    return obs

  def clean_obs(env):
    return torch.ones((env.num_envs, 3), device=device)

  cfg = {
    "actor": ObservationGroupCfg(
      terms={"obs1": ObservationTermCfg(func=obs_with_nan, params={})},
      nan_policy="sanitize",
    ),
    "critic": ObservationGroupCfg(
      terms={"obs1": ObservationTermCfg(func=clean_obs, params={})},
      nan_policy="disabled",
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert not torch.isnan(policy_obs).any()

  critic_obs = obs["critic"]
  assert isinstance(critic_obs, torch.Tensor)
  assert not torch.isnan(critic_obs).any()


def test_nan_handling_with_scaling(mock_env, device):
  """NaN handling should work correctly with scaling applied.
  
  测试在应用特征缩放（scale）时，NaN 正确置零而合法数值按比例放大/缩小。
  """
  def obs_with_nan(env):
    obs = torch.full((env.num_envs, 3), 2.0, device=device)
    obs[1, 1] = float("nan")
    return obs

  cfg = {
    "actor": ObservationGroupCfg(
      terms={"obs1": ObservationTermCfg(func=obs_with_nan, params={}, scale=0.5)},
      nan_policy="sanitize",
      nan_check_per_term=True,
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  # NaN should be sanitized to 0, other values scaled: 2.0 * 0.5 = 1.0
  assert not torch.isnan(policy_obs).any()
  assert policy_obs[1, 1] == 0.0
  assert policy_obs[0, 0] == 1.0  # Scaled value / 缩放后为 1.0


def test_nan_handling_with_clipping(mock_env, device):
  """NaN handling should work correctly with clipping applied.
  
  测试在应用特征限幅（clip）时，NaN 正确修复且合法数值截断至边界。
  """
  def obs_with_nan(env):
    obs = torch.full((env.num_envs, 3), 10.0, device=device)
    obs[1, 1] = float("nan")
    return obs

  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(func=obs_with_nan, params={}, clip=(-1.0, 1.0))
      },
      nan_policy="sanitize",
      nan_check_per_term=True,
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  # NaN should be sanitized to 0, other values clipped to 1.0
  assert not torch.isnan(policy_obs).any()
  assert policy_obs[1, 1] == 0.0
  assert policy_obs[0, 0] == 1.0  # Clipped value / 裁剪至上限 1.0


def test_negative_inf_handling(mock_env, device):
  """Test that negative infinity is also handled.
  
  测试负无穷大（-inf）被同等作为异常正确过滤并替换为 0.0。
  """
  def obs_with_neginf(env):
    obs = torch.ones((env.num_envs, 3), device=device)
    obs[1, 1] = float("-inf")
    return obs

  cfg = {
    "actor": ObservationGroupCfg(
      terms={"obs1": ObservationTermCfg(func=obs_with_neginf, params={})},
      nan_policy="sanitize",
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert not torch.isinf(policy_obs).any()
  assert policy_obs[1, 1] == 0.0
