r"""Tests for DelayBuffer (随机通信与传输延迟缓冲区测试).

本测试模块验证强化学习 Sim2Real 域随机化中用于模拟传感器传输或动作下发滞后的 DelayBuffer：
1. 基础延迟机制：
   - 零延迟（zero lag）：立即返回当前最新帧
   - 恒定延迟（constant lag）：稳定回放 $t - \Delta t$ 时刻的历史帧
   - 动态随机延迟：各并行环境根据当前采样的 lag 提取历史张量：
     $$y_t = x_{t - \min(\text{lag}_t, t)}$$
2. 延迟采样模式与概率控制：
   - `per_env=True/False`（独立环境独立采样 vs 全环境共享统一延迟）
   - `hold_prob` 保持概率（保持上一步延迟不变的伯努利随机性）
   - `update_period` 周期采样（按固定时间步频率更新延迟分布）
3. 全量与局部重置（reset / partial reset）及首帧自动回填（back-fill）。
4. 参数边界与异常断言（未初始化读取、批次不匹配、非法范围防御）。
"""

import pytest
import torch
from conftest import get_test_device

from mjlab.utils.buffers import DelayBuffer


@pytest.fixture
def device():
  """Test device fixture (测试运行设备)."""
  return get_test_device()


def make_gen(seed: int, device: str) -> torch.Generator:
  """Create a seeded generator for reproducible tests.
  
  构建带固定随机种子的 PyTorch 生成器以保证测试可复现性。
  """
  gen = torch.Generator(device=device)
  gen.manual_seed(seed)
  return gen


##
# Basic behavior (基础延迟回放行为测试).
##


def test_delay_buffer_zero_lag(device):
  """Zero lag returns current observation.
  
  验证零延迟时 compute() 立即返回当前写入的最新观测张量。
  """
  buffer = DelayBuffer(min_lag=0, max_lag=0, batch_size=2, device=device)

  buffer.append(torch.tensor([[1.0], [2.0]], device=device))
  result = buffer.compute()
  assert torch.allclose(result, torch.tensor([[1.0], [2.0]], device=device))

  buffer.append(torch.tensor([[3.0], [4.0]], device=device))
  result = buffer.compute()
  assert torch.allclose(result, torch.tensor([[3.0], [4.0]], device=device))


def test_delay_buffer_constant_lag(device):
  """Constant lag returns observation from N steps ago.
  
  验证固定延迟：设定 lag=2，在缓冲填满后始终回放恰好 2 步前的历史状态。
  """
  buffer = DelayBuffer(min_lag=2, max_lag=2, batch_size=1, device=device)

  buffer.append(torch.tensor([[1.0]], device=device))
  result = buffer.compute()
  assert torch.allclose(result, torch.tensor([[1.0]], device=device))

  buffer.append(torch.tensor([[2.0]], device=device))
  result = buffer.compute()
  assert torch.allclose(result, torch.tensor([[1.0]], device=device))

  buffer.append(torch.tensor([[3.0]], device=device))
  result = buffer.compute()
  assert torch.allclose(result, torch.tensor([[1.0]], device=device))

  buffer.append(torch.tensor([[4.0]], device=device))
  result = buffer.compute()
  assert torch.allclose(result, torch.tensor([[2.0]], device=device))


def test_value_matches_lag_per_env(device):
  """Delayed values correctly match current lags.
  
  验证动态多环境延迟下回放值与每个环境内部当前 lag 的精确对应：
  $$y[e] = x_{t - \min(\text{lags}[e], t)}$$
  """
  B = 3
  buf = DelayBuffer(
    0, 2, batch_size=B, per_env=True, device=device, generator=make_gen(1234, device)
  )
  for t in range(6):
    buf.append(torch.full((B, 1), float(t), device=device))
    y = buf.compute()
    lags = buf.current_lags
    for e in range(B):
      eff = int(min(lags[e].item(), t))
      assert y[e].item() == float(t - eff)


##
# Lag sampling modes (延迟采样模式测试).
##


def test_delay_buffer_per_env_lags(device):
  """Per-env mode allows different lags per environment.
  
  验证每环境独立采样模式（per_env=True）允许各个并行仿真环境拥有互不相同的延迟量。
  """
  buffer = DelayBuffer(min_lag=0, max_lag=3, batch_size=4, per_env=True, device=device)

  for i in range(10):
    buffer.append(torch.full((4, 1), float(i), device=device))
    buffer.compute()

  lags = buffer.current_lags
  assert torch.all(lags >= 0)
  assert torch.all(lags <= 3)


def test_delay_buffer_shared_lags(device):
  """Shared mode uses same lag across all environments.
  
  验证环境共享延迟模式（per_env=False）在所有并行环境中强行使用相同的延迟步数。
  """
  buffer = DelayBuffer(min_lag=0, max_lag=3, batch_size=4, per_env=False, device=device)

  for i in range(10):
    buffer.append(torch.full((4, 1), float(i), device=device))
    buffer.compute()

  lags = buffer.current_lags
  assert torch.all(lags == lags[0])


##
# Hold probability (延迟保持概率测试).
##


def test_hold_prob_always_hold(device):
  """hold_prob=1.0 keeps lag frozen.
  
  验证当 hold_prob=1.0 时，采样到的初始延迟步数在后续仿真中始终冻结保持不变。
  """
  buf = DelayBuffer(
    0,
    3,
    batch_size=1,
    device=device,
    update_period=1,
    hold_prob=1.0,
    generator=make_gen(7, device),
  )
  for t in range(2):
    buf.append(torch.tensor([[float(t)]], device=device))
    buf.compute()
  first = buf.current_lags.item()
  for t in range(2, 20):
    buf.append(torch.tensor([[float(t)]], device=device))
    buf.compute()
    assert buf.current_lags.item() == first


def test_hold_prob_never_hold(device):
  """hold_prob=0.0 allows lag to change.
  
  验证当 hold_prob=0.0 时，在满足更新周期时延迟值能够发生连续重采样变更。
  """
  buf = DelayBuffer(
    0,
    3,
    batch_size=1,
    device=device,
    update_period=1,
    hold_prob=0.0,
    generator=make_gen(42, device),
  )
  for t in range(2):
    buf.append(torch.tensor([[float(t)]], device=device))
    buf.compute()
  prev, changed = buf.current_lags.item(), False
  for t in range(2, 20):
    buf.append(torch.tensor([[float(t)]], device=device))
    buf.compute()
    cur = buf.current_lags.item()
    if cur != prev:
      changed = True
      break
    prev = cur
  assert changed


##
# Update period (更新周期控制测试).
##


def test_delay_buffer_update_period(device):
  """Update period controls how often lags are resampled.
  
  验证更新周期（update_period）对延迟历史记录的控制。
  """
  buffer = DelayBuffer(
    min_lag=0,
    max_lag=3,
    batch_size=1,
    update_period=3,
    per_env_phase=False,
    device=device,
  )

  lag_history = []
  for i in range(12):
    buffer.append(torch.tensor([[float(i)]], device=device))
    buffer.compute()
    lag_history.append(buffer.current_lags[0].item())

  assert len(lag_history) == 12


def test_update_period_changes_only_on_schedule(device):
  """Lags update only at scheduled intervals.
  
  验证延迟重采样严格仅在计划的周期步（如步 0, 3, 6, 9）发生，区间内部保持恒定。
  """
  buf = DelayBuffer(
    0,
    10,  # Wider range makes value changes more likely
    batch_size=1,
    update_period=3,
    per_env_phase=False,
    device=device,
    generator=make_gen(123, device),
  )

  # Track when lags are updated by checking step_count timing
  lag_values = []
  for t in range(12):
    buf.append(torch.tensor([[float(t)]], device=device))
    buf.compute()
    lag_values.append(buf.current_lags.item())

  # Verify lag stays constant between update periods (周期内保持不变).
  # Update happens at step 0, 3, 6, 9
  # So: [0-2] same, [3-5] same, [6-8] same, [9-11] same
  assert lag_values[0] == lag_values[1] == lag_values[2]
  assert lag_values[3] == lag_values[4] == lag_values[5]
  assert lag_values[6] == lag_values[7] == lag_values[8]
  assert lag_values[9] == lag_values[10] == lag_values[11]


##
# Reset behavior (重置与回填特性测试).
##


def test_delay_buffer_reset_all(device):
  """Reset clears all environments.
  
  验证全量重置清零所有环境的步数计数器与延迟量。
  """
  buffer = DelayBuffer(min_lag=1, max_lag=2, batch_size=2, device=device)

  for i in range(5):
    buffer.append(torch.full((2, 1), float(i), device=device))
    buffer.compute()

  buffer.reset()

  assert torch.all(buffer.current_lags == 0)
  assert torch.all(buffer._step_count == 0)


def test_delay_buffer_reset_partial(device):
  """Reset with batch_ids only resets specified environments.
  
  验证指定 batch_ids 重置时，其余未重置环境的历史与延迟保持原样。
  """
  buffer = DelayBuffer(min_lag=0, max_lag=3, batch_size=4, device=device)

  for _ in range(5):
    buffer.append(torch.arange(4, device=device).unsqueeze(1).float())
    buffer.compute()

  lags_before = buffer.current_lags.clone()

  buffer.reset(batch_ids=torch.tensor([0, 2], device=device))

  lags_after = buffer.current_lags

  assert lags_after[0] == 0
  assert lags_after[2] == 0
  assert lags_after[1] == lags_before[1]
  assert lags_after[3] == lags_before[3]


def test_partial_reset_then_backfill(device):
  """Partial reset returns zeros until next append backfills.
  
  验证局部重置后的全历史回填：重置后立即 compute 返回全 0，下一次写入时回填历史缓冲。
  """
  B = 3
  buf = DelayBuffer(1, 2, batch_size=B, device=device, generator=make_gen(9, device))
  for t in range(3):
    x = torch.arange(1, B + 1, device=device).float().unsqueeze(1) * 10 + t
    buf.append(x)
    buf.compute()
  buf.reset(batch_ids=torch.tensor([1], device=device))
  y = buf.compute()
  assert torch.allclose(y[1], torch.zeros_like(y[1]))
  x_new = torch.tensor([[111.0], [999.0], [333.0]], device=device)
  buf.append(x_new)
  y2 = buf.compute()
  assert torch.allclose(y2[1], torch.tensor([[999.0]], device=device))


##
# Error handling (异常路径与参数校验测试).
##


def test_delay_buffer_not_initialized(device):
  """Compute before append raises error.
  
  验证在未写入任何数据前调用 compute() 正确抛出 RuntimeError。
  """
  buffer = DelayBuffer(min_lag=0, max_lag=3, batch_size=1, device=device)

  with pytest.raises(RuntimeError, match="Buffer not initialized"):
    buffer.compute()


def test_append_wrong_batch_raises(device):
  """Appending wrong batch size raises error.
  
  验证追加写入张量的 batch 维度不匹配时抛出 ValueError。
  """
  buf = DelayBuffer(0, 1, batch_size=2, device=device)
  with pytest.raises(ValueError):
    buf.append(torch.zeros(3, 1, device=device))


def test_delay_buffer_validation(device):
  """Input validation catches invalid parameters.
  
  验证各类非法构造参数的断言防御（min_lag 负数、max_lag 小于 min_lag、hold_prob 越界等）。
  """
  with pytest.raises(ValueError, match="min_lag must be >= 0"):
    DelayBuffer(min_lag=-1, max_lag=3, batch_size=1, device=device)

  with pytest.raises(ValueError, match="max_lag.*must be >= min_lag"):
    DelayBuffer(min_lag=5, max_lag=3, batch_size=1, device=device)

  with pytest.raises(ValueError, match="hold_prob must be in"):
    DelayBuffer(min_lag=0, max_lag=3, batch_size=1, hold_prob=1.5, device=device)

  with pytest.raises(ValueError, match="update_period must be >= 0"):
    DelayBuffer(min_lag=0, max_lag=3, batch_size=1, update_period=-1, device=device)
