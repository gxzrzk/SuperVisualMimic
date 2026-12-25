"""Tests for observation noise functionality / 观测噪声与信号扰动（Observation Noise）测试.

本测试模块验证在观测空间施加传感器噪声与随机扰动的功能：
- 扰动总开关（`enable_corruption`）：验证关闭时保留纯净观测，开启时执行注入；
- 算子类型测试：
  * 加性偏置（`add`）：$\mathbf{o}_{corrupted} = \mathbf{o} + \boldsymbol{\epsilon}$
  * 乘性缩放（`scale`）：$\mathbf{o}_{corrupted} = \mathbf{o} \odot \boldsymbol{\epsilon}$
  * 强制替换（`abs`）：$\mathbf{o}_{corrupted} = \boldsymbol{\epsilon}$
- 逐维度独立偏置（Per-dimension bias）：支持为不同通道指定独立噪声数值；
- 张量设备缓存机制（`_tensor_cache`）：验证常量噪声张量在 GPU/CPU 上完成一次构建后保持内存地址复用，消除多余显存分配；
- 多观测项差异化噪声配置及其拼接输出。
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
from mjlab.utils.noise.noise_cfg import ConstantNoiseCfg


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


def test_noise_applied_when_corruption_enabled(mock_env, device):
  """Test that noise is applied when enable_corruption=True.
  
  测试当 enable_corruption=True 时成功施加指定噪声。
  """
  def obs_func(env):
    return torch.ones((env.num_envs, 3), device=device)

  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=obs_func,
          params={},
          noise=ConstantNoiseCfg(bias=0.5, operation="add"),
        ),
      },
      enable_corruption=True,
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  # Expect 1.0 + 0.5 = 1.5
  expected = torch.full((4, 3), 1.5, device=device)
  assert torch.allclose(policy_obs, expected)


def test_noise_not_applied_when_corruption_disabled(mock_env, device):
  """Test that noise is NOT applied when enable_corruption=False.
  
  测试当 enable_corruption=False 时跳过噪声计算，输出纯净原始观测。
  """
  def obs_func(env):
    return torch.ones((env.num_envs, 3), device=device)

  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=obs_func,
          params={},
          noise=ConstantNoiseCfg(bias=0.5, operation="add"),
        ),
      },
      enable_corruption=False,
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  # Noise should NOT be applied, expect original value of 1.0
  expected = torch.full((4, 3), 1.0, device=device)
  assert torch.allclose(policy_obs, expected)


def test_noise_add_operation(mock_env, device):
  """Test noise with 'add' operation.
  
  测试加性噪声算子（operation='add'）：$2.0 + 0.3 = 2.3$。
  """
  def obs_func(env):
    return torch.full((env.num_envs, 3), 2.0, device=device)

  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=obs_func,
          params={},
          noise=ConstantNoiseCfg(bias=0.3, operation="add"),
        ),
      },
      enable_corruption=True,
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  expected = torch.full((4, 3), 2.3, device=device)
  assert torch.allclose(policy_obs, expected)


def test_noise_scale_operation(mock_env, device):
  """Test noise with 'scale' operation.
  
  测试乘性噪声算子（operation='scale'）：$2.0 \times 0.5 = 1.0$。
  """
  def obs_func(env):
    return torch.full((env.num_envs, 3), 2.0, device=device)

  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=obs_func,
          params={},
          noise=ConstantNoiseCfg(bias=0.5, operation="scale"),
        ),
      },
      enable_corruption=True,
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  expected = torch.full((4, 3), 1.0, device=device)
  assert torch.allclose(policy_obs, expected)


def test_noise_abs_operation(mock_env, device):
  """Test noise with 'abs' operation (replaces data with bias).
  
  测试绝对替换算子（operation='abs'）：输出直接被替换为偏置设定值 0.7。
  """
  def obs_func(env):
    return torch.full((env.num_envs, 3), 2.0, device=device)

  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=obs_func,
          params={},
          noise=ConstantNoiseCfg(bias=0.7, operation="abs"),
        ),
      },
      enable_corruption=True,
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  expected = torch.full((4, 3), 0.7, device=device)
  assert torch.allclose(policy_obs, expected)


def test_noise_with_per_dimension_bias(mock_env, device):
  """Test noise with per-dimension bias (tuple).
  
  测试不同特征通道分配不同偏置分量：$1.0 + [0.1, 0.2, 0.3] = [1.1, 1.2, 1.3]$。
  """
  def obs_func(env):
    return torch.ones((env.num_envs, 3), device=device)

  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs1": ObservationTermCfg(
          func=obs_func,
          params={},
          noise=ConstantNoiseCfg(bias=(0.1, 0.2, 0.3), operation="add"),
        ),
      },
      enable_corruption=True,
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  expected = torch.tensor([[1.1, 1.2, 1.3]] * 4, device=device)
  assert torch.allclose(policy_obs, expected)


def test_noise_tensor_caching(device):
  """Test that tensor conversion is cached across multiple calls.
  
  测试偏置转换为 PyTorch 张量后的内存指针缓存机制，确保多次 apply 复用相同底层显存对象。
  """
  noise = ConstantNoiseCfg(bias=0.5)
  data = torch.ones((4, 3), device=device)

  # First call should create the tensor / 首次调用创建缓存张量
  result1 = noise.apply(data)

  # Verify the cache was populated and get reference to cached tensor
  device_key = str(result1.device)
  assert device_key in noise._tensor_cache
  assert "bias" in noise._tensor_cache[device_key]
  cached_tensor = noise._tensor_cache[device_key]["bias"]
  cached_data_ptr = cached_tensor.data_ptr()

  # Second call should use the same cached tensor / 第二次调用直接命中缓存
  result2 = noise.apply(data)

  # Verify the cached tensor is the same object (same memory address)
  assert noise._tensor_cache[device_key]["bias"].data_ptr() == cached_data_ptr

  # Both results should be correct
  expected = torch.full((4, 3), 1.5, device=device)
  assert torch.allclose(result1, expected)
  assert torch.allclose(result2, expected)


def test_multiple_terms_with_different_noise(mock_env, device):
  """Test multiple observation terms with different noise configs.
  
  测试包含不同噪声配置的多项观测项在拼接后的复合数值正确性。
  """
  def obs_func_a(env):
    return torch.ones((env.num_envs, 2), device=device)

  def obs_func_b(env):
    return torch.full((env.num_envs, 2), 3.0, device=device)

  cfg = {
    "actor": ObservationGroupCfg(
      terms={
        "obs_a": ObservationTermCfg(
          func=obs_func_a,
          params={},
          noise=ConstantNoiseCfg(bias=0.1, operation="add"),
        ),
        "obs_b": ObservationTermCfg(
          func=obs_func_b,
          params={},
          noise=ConstantNoiseCfg(bias=2.0, operation="scale"),
        ),
      },
      enable_corruption=True,
    ),
  }

  manager = ObservationManager(cfg, mock_env)
  obs = manager.compute()

  policy_obs = obs["actor"]
  assert isinstance(policy_obs, torch.Tensor)
  # obs_a: 1.0 + 0.1 = 1.1
  # obs_b: 3.0 * 2.0 = 6.0
  # Concatenated: [1.1, 1.1, 6.0, 6.0]
  expected = torch.tensor([[1.1, 1.1, 6.0, 6.0]] * 4, device=device)
  assert torch.allclose(policy_obs, expected)
