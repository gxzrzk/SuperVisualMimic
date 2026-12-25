"""Tests for observation history functionality / 观测历史时序缓冲区（Observation History）测试.

本测试模块验证观测管道中的滑动历史时间窗口（Sliding Temporal History）管理机制：
- 基础历史维度映射：单步透传、展平（`flatten_history_dim=True`）与多维保留（`shape=(num_envs, H, D)`）；
- 时序累积与循环覆盖顺序：验证数据按从旧到新（Oldest to Newest）递增排列：
  $$\mathbf{o}_t = [\mathbf{s}_{t-H+1}, \dots, \mathbf{s}_{t-1}, \mathbf{s}_t]$$
- 组级配置继承覆盖（Group-level overrides Term-level）；
- 重置机制与回填（Backfill）：重置后首次写入将当前帧自复制回填满历史时间槽，杜绝历史状态残留；
- 预处理算子时序：裁剪（Clip）与缩放（Scale）在历史压栈前执行；
- 首步防二次重复写入验证（No Double Append on First Call）；
- 项主序展开（Term-Major Ordering）：验证跨特征项展平时遵循 `[A_t0..A_tH, B_t0..B_tH]` 而非时间交错顺序。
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
  
  构造带自增计数器的测试观测项。
  """
  counter = {"value": 0}

  def obs_func(env):
    counter["value"] += 1
    return torch.full((env.num_envs, 3), float(counter["value"]), device=device)

  return obs_func


# Basic observation history tests / 基础观测历史测试


def test_no_history_by_default(mock_env, simple_obs_func):
  """Test that observations work without history (default behavior).
  
  测试无历史记录（默认行为）时输出维度为特征自身维度 (D,)。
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

  obs = manager.compute()
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert policy_obs.shape == (4, 3)


def test_single_step_history(mock_env, simple_obs_func):
  """Test observation with history_length=1.
  
  测试 history_length=1 场景下的张量形状与数值透传。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(func=simple_obs_func, params={}, history_length=1),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  assert manager.group_obs_dim["actor"] == (3,)

  obs = manager.compute()
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert policy_obs.shape == (4, 3)


def test_multi_step_history_flattened(mock_env, simple_obs_func):
  """Test observation with history_length=3 and flattened.
  
  测试 history_length=3 且开启展平时输出展平的一维张量 (H*D,)。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, history_length=3, flatten_history_dim=True
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  assert manager.group_obs_dim["actor"] == (9,)

  obs = manager.compute()
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert policy_obs.shape == (4, 9)


def test_multi_step_history_not_flattened(mock_env, simple_obs_func):
  """Test observation with history_length=3 and not flattened.
  
  测试未展平模式保留显式的时间步维度 (H, D)。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, history_length=3, flatten_history_dim=False
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  assert manager.group_obs_dim["actor"] == (3, 3)

  obs = manager.compute()
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert policy_obs.shape == (4, 3, 3)


# History accumulation tests / 历史滑动队列累加与时序排列测试


def test_history_accumulates_correctly(mock_env, simple_obs_func):
  """Test that history buffer accumulates observations in correct order.
  
  测试历史张量严格从最旧到最新依次排列，并在缓冲区满后执行环形覆盖。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, history_length=3, flatten_history_dim=False
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  device = mock_env.device

  # First compute uses value=2 and initializes buffer / 初始化缓冲区
  obs = manager.compute(update_history=False)
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert torch.allclose(policy_obs[0], torch.full((3, 3), 2.0, device=device))

  # Update with value=3 -> History: [2, 2, 3] (oldest to newest)
  obs = manager.compute(update_history=True)
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  expected = torch.stack(
    [
      torch.full((3,), 2.0, device=device),
      torch.full((3,), 2.0, device=device),
      torch.full((3,), 3.0, device=device),
    ]
  )
  assert torch.allclose(policy_obs[0], expected)

  # Update with value=4 -> History: [2, 3, 4]
  obs = manager.compute(update_history=True)
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  expected = torch.stack(
    [
      torch.full((3,), 2.0, device=device),
      torch.full((3,), 3.0, device=device),
      torch.full((3,), 4.0, device=device),
    ]
  )
  assert torch.allclose(policy_obs[0], expected)

  # Update with value=5, circular overwrite -> History: [3, 4, 5]
  obs = manager.compute(update_history=True)
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  expected = torch.stack(
    [
      torch.full((3,), 3.0, device=device),
      torch.full((3,), 4.0, device=device),
      torch.full((3,), 5.0, device=device),
    ]
  )
  assert torch.allclose(policy_obs[0], expected)


def test_update_history_false_doesnt_modify_buffer(mock_env, simple_obs_func):
  """Test that update_history=False doesn't modify the buffer.
  
  测试 update_history=False 模式下多次查询不会修改历史队列内容。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, history_length=2, flatten_history_dim=False
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  # Initialize (value=1)
  obs1 = manager.compute(update_history=False)
  policy_obs1 = obs1["actor"]
  assert isinstance(policy_obs1, torch.Tensor)

  # Call without update (value=2, but buffer unchanged)
  obs2 = manager.compute(update_history=False)
  policy_obs2 = obs2["actor"]
  assert isinstance(policy_obs2, torch.Tensor)

  # History should still be [1, 1]
  assert torch.allclose(policy_obs1, policy_obs2)


# Group-level history override tests / 组级配置继承覆盖测试


def test_group_history_overrides_term(mock_env, simple_obs_func):
  """Test group history_length overrides term history_length.
  
  测试在组级别指定 history_length 时自动覆盖其包含的所有 term 项的历史长度。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      history_length=5,  # Group level / 组级指定为 5
      flatten_history_dim=False,
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func,
          params={},
          history_length=2,  # Overridden / 项级指定的 2 被覆盖
        ),
      },
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  assert manager.group_obs_dim["actor"] == (5, 3)

  obs = manager.compute()
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert policy_obs.shape == (4, 5, 3)


# History reset tests / 历史重置与状态回填测试


def test_reset_clears_all_envs(mock_env, simple_obs_func):
  """Test that reset without env_ids clears all environments.
  
  测试无参数全局 reset() 清零所有环境的历史缓冲区。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, history_length=2, flatten_history_dim=False
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  manager.compute(update_history=True)
  manager.compute(update_history=True)

  # Reset all / 全量重置
  manager.reset()

  # Buffer should be zeroed / 缓冲区清零
  obs = manager.compute(update_history=False)
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert torch.allclose(policy_obs, torch.zeros((4, 2, 3), device=mock_env.device))


def test_reset_partial_envs(mock_env, simple_obs_func):
  """Test that reset with specific env_ids only resets those envs.
  
  测试部分环境重置仅清空指定环境的观测历史。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, history_length=3, flatten_history_dim=False
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  manager.compute(update_history=True)
  manager.compute(update_history=True)
  obs_before = manager.compute(update_history=True)
  policy_obs_before = obs_before["actor"]
  assert isinstance(policy_obs_before, torch.Tensor)

  # Reset only envs 0 and 2 / 仅重置环境 0 和 2
  manager.reset(env_ids=torch.tensor([0, 2], device=mock_env.device))

  obs_after = manager.compute(update_history=False)
  policy_obs_after = obs_after["actor"]
  assert isinstance(policy_obs_after, torch.Tensor)

  # Envs 0 and 2 should be reset (zeros), 1 and 3 unchanged
  assert torch.allclose(
    policy_obs_after[0], torch.zeros((3, 3), device=mock_env.device)
  )
  assert torch.allclose(policy_obs_after[1], policy_obs_before[1])
  assert torch.allclose(
    policy_obs_after[2], torch.zeros((3, 3), device=mock_env.device)
  )
  assert torch.allclose(policy_obs_after[3], policy_obs_before[3])


def test_reset_partial_envs_with_backfill(mock_env, simple_obs_func):
  """Test that reset envs get backfilled on next update.
  
  测试被重置的环境在下一次推进时，使用最新观测值自复制回填全部历史窗口。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, history_length=3, flatten_history_dim=False
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  device = mock_env.device

  # Build history: [2, 3, 4] for all envs
  manager.compute(update_history=True)  # value=2
  manager.compute(update_history=True)  # value=3
  manager.compute(update_history=True)  # value=4

  # Reset only envs 0 and 2
  manager.reset(env_ids=torch.tensor([0, 2], device=device))

  # Next update with value=5
  obs = manager.compute(update_history=True)
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)

  # Env 0: [5, 5, 5] (backfilled after reset / 重置后全槽回填最新值)
  expected_env0 = torch.stack(
    [
      torch.full((3,), 5.0, device=device),
      torch.full((3,), 5.0, device=device),
      torch.full((3,), 5.0, device=device),
    ]
  )
  assert torch.allclose(policy_obs[0], expected_env0)

  # Env 1: [3, 4, 5] (continues normally / 未重置环境滑动推进)
  expected_env1 = torch.stack(
    [
      torch.full((3,), 3.0, device=device),
      torch.full((3,), 4.0, device=device),
      torch.full((3,), 5.0, device=device),
    ]
  )
  assert torch.allclose(policy_obs[1], expected_env1)
  assert torch.allclose(policy_obs[2], expected_env0)
  assert torch.allclose(policy_obs[3], expected_env1)


# History with other features tests / 历史与其他算子组合测试


def test_history_with_clip(mock_env, simple_obs_func):
  """Test that clipping is applied before history.
  
  测试数值限幅（Clip）在历史滑动窗口记录前生效。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func,
          params={},
          history_length=2,
          flatten_history_dim=False,
          clip=(-0.5, 0.5),
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  obs = manager.compute(update_history=True)
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert torch.all(policy_obs >= -0.5)
  assert torch.all(policy_obs <= 0.5)


def test_history_with_scale(mock_env, simple_obs_func):
  """Test that scaling is applied before history.
  
  测试缩放因子（Scale）在写入历史缓冲区之前生效。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func,
          params={},
          history_length=2,
          flatten_history_dim=False,
          scale=2.0,
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  device = mock_env.device

  manager.compute(update_history=False)
  obs = manager.compute(update_history=True)
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)

  # History: [4, 6]
  expected = torch.stack(
    [torch.full((3,), 4.0, device=device), torch.full((3,), 6.0, device=device)]
  )
  assert torch.allclose(policy_obs[0], expected)


# Mixed history terms tests / 混合特征项测试


def test_mixed_terms_concatenated(mock_env, simple_obs_func, device):
  """Test group with both history and non-history terms concatenated.
  
  测试带时序历史项与无历史实时项在同一组内的维度拼接计算。
  """
  counter = {"value": 0}

  def obs_func2(env):
    counter["value"] += 1
    return torch.full((env.num_envs, 2), float(counter["value"]) * 10, device=device)

  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs_with_history": ObservationTermCfg(
          func=simple_obs_func, params={}, history_length=2, flatten_history_dim=True
        ),
        "obs_no_history": ObservationTermCfg(func=obs_func2, params={}),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  # (3 * 2) + 2 = 8
  assert manager.group_obs_dim["actor"] == (8,)

  obs = manager.compute()
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  assert policy_obs.shape == (4, 8)


def test_no_double_append_on_first_call(mock_env, simple_obs_func):
  """Test that first call with update_history=True only appends once, not twice.
  
  测试首次调用 update_history=True 时正确初始化并仅执行一次压栈，杜绝指针双步位移。
  """
  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=simple_obs_func, params={}, history_length=3, flatten_history_dim=False
        ),
      }
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  device = mock_env.device

  # First call with update_history=True
  obs = manager.compute(update_history=True)
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)

  expected_first = torch.stack(
    [
      torch.full((3,), 2.0, device=device),
      torch.full((3,), 2.0, device=device),
      torch.full((3,), 2.0, device=device),
    ]
  )
  assert torch.allclose(policy_obs[0], expected_first)

  circular_buffer = manager._group_obs_term_history_buffer["actor"]["obs1"]
  assert circular_buffer._pointer == 0
  assert torch.all(circular_buffer._num_pushes == 1)

  # Second call with update_history=True
  obs = manager.compute(update_history=True)
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)

  expected_second = torch.stack(
    [
      torch.full((3,), 2.0, device=device),
      torch.full((3,), 2.0, device=device),
      torch.full((3,), 3.0, device=device),
    ]
  )
  assert torch.allclose(policy_obs[0], expected_second)

  assert circular_buffer._pointer == 1
  assert torch.all(circular_buffer._num_pushes == 2)


def test_term_major_ordering(mock_env, device):
  """Test that history flattening uses term-major ordering.

  Term-major: [A_t0, A_t1, ..., A_tH-1, B_t0, B_t1, ..., B_tH-1]
  Time-major: [A_t0, B_t0, ..., A_t1, B_t1, ..., A_tH-1, B_tH-1]

  This test verifies mjlab uses term-major ordering.

  测试多项观测历史展平后严格遵循项主序（Term-Major）：
  即先排布项 A 的全时序历史，再排布项 B 的全时序历史，而不是按时间步交错交织。
  """
  def obs_A(env):
    return torch.tensor([[100.0, 101.0]] * env.num_envs, device=device)

  def obs_B(env):
    return torch.tensor([[200.0, 201.0, 202.0]] * env.num_envs, device=device)

  cfg = {
    "actor": ObservationGroupCfg(
      concatenate_terms=True,
      terms={
        "term_A": ObservationTermCfg(
          func=obs_A, params={}, history_length=3, flatten_history_dim=True
        ),
        "term_B": ObservationTermCfg(
          func=obs_B, params={}, history_length=3, flatten_history_dim=True
        ),
      },
    ),
  }

  manager = ObservationManager(cfg, mock_env)

  obs = manager.compute(update_history=False)
  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)

  assert policy_obs.shape == (4, 15)

  result = policy_obs[0].cpu().tolist()

  # Term-major: all A history, then all B history
  # fmt: off
  expected_term_major = [
    100.0, 101.0, 100.0, 101.0, 100.0, 101.0,  # All A history / 项 A 的历史帧
    200.0, 201.0, 202.0, 200.0, 201.0, 202.0, 200.0, 201.0, 202.0,  # All B / 项 B 的历史帧
  ]
  # fmt: on

  # Time-major would interleave: [A_t0, B_t0, A_t1, B_t1, A_t2, B_t2]
  # fmt: off
  expected_time_major = [
    100.0, 101.0, 200.0, 201.0, 202.0,  # Frame t0
    100.0, 101.0, 200.0, 201.0, 202.0,  # Frame t1
    100.0, 101.0, 200.0, 201.0, 202.0,  # Frame t2
  ]
  # fmt: on

  assert result == expected_term_major, f"Expected term-major ordering, got {result}"
  assert result != expected_time_major, "Should not match time-major"
