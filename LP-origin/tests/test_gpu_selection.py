"""Tests for GPU selection utilities / GPU 设备选择与环境变量解析工具测试.

本测试模块验证 GPU 索引解析与环境变量映射工具（`select_gpus`）的功能：
- 环境变量可见性解析：支持依据 `CUDA_VISIBLE_DEVICES` 对逻辑 GPU 索引进行物理设备映射；
- 非连续设备索引映射：正确处理非连续编号（如 "1,3,5"）的顺序重映射；
- 字符格式容错性：自动剔除字符串中的空格与连续逗号造成的空段（如 "0,,2"）；
- 全量选择模式：支持 `"all"` 关键字一键选择所有可用 GPU；
- 用户指定排序保护：保持输入索引列表的顺序一致性；
- CPU 模式回退：当显式传入 `None` 或环境变量为空串时正确返回 CPU 模式 `(None, 0)`。
"""

import os

import pytest

from mjlab.utils.gpu import select_gpus


@pytest.fixture(autouse=True)
def clean_cuda_env():
  """Clean CUDA_VISIBLE_DEVICES before each test.
  
  在每个测试用例执行前后自动隔离与恢复系统的 CUDA_VISIBLE_DEVICES 环境变量。
  """
  original = os.environ.get("CUDA_VISIBLE_DEVICES")
  yield
  # Restore original value after test / 测试结束后还原原始环境变量
  if original is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
  else:
    os.environ["CUDA_VISIBLE_DEVICES"] = original


def test_select_gpus_with_visible_devices_set():
  """Respects CUDA_VISIBLE_DEVICES when selecting GPUs.
  
  测试连续 GPU 环境变量编号下，按逻辑索引正确选择物理 GPU。
  """
  os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

  # Select first two GPUs (indices 0, 1 -> physical GPUs 0, 1)
  # 选择前两块 GPU（逻辑索引 0, 1 映射为物理 GPU 0, 1）
  selected, num = select_gpus([0, 1])
  assert selected == [0, 1]
  assert num == 2


def test_select_gpus_with_non_contiguous_devices():
  """Handles non-contiguous CUDA_VISIBLE_DEVICES correctly.
  
  测试非连续环境变量编号（如 1, 3, 5）下的逻辑索引映射。
  """
  os.environ["CUDA_VISIBLE_DEVICES"] = "1,3,5"

  # Index 0 -> physical GPU 1 / 逻辑索引 0 映射为物理 GPU 1
  selected, num = select_gpus([0])
  assert selected == [1]
  assert num == 1

  # Index 1 -> physical GPU 3 / 逻辑索引 1 映射为物理 GPU 3
  selected, num = select_gpus([1])
  assert selected == [3]
  assert num == 1

  # Indices 0, 2 -> physical GPUs 1, 5 / 逻辑索引 0, 2 映射为物理 GPU 1, 5
  selected, num = select_gpus([0, 2])
  assert selected == [1, 5]
  assert num == 2


def test_select_gpus_all_option():
  """Selects all GPUs when 'all' is specified.
  
  测试指定 'all' 关键字时选择所有可见的 GPU。
  """
  os.environ["CUDA_VISIBLE_DEVICES"] = "2,4,6"

  selected, num = select_gpus("all")
  assert selected == [2, 4, 6]
  assert num == 3


def test_select_gpus_single_gpu():
  """Correctly selects a single GPU.
  
  测试单张 GPU 的选择。
  """
  os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

  selected, num = select_gpus([0])
  assert selected == [0]
  assert num == 1


def test_select_gpus_with_spaces():
  """Handles CUDA_VISIBLE_DEVICES with spaces correctly.
  
  测试包含空白字符的环境变量字符串解析容错。
  """
  os.environ["CUDA_VISIBLE_DEVICES"] = " 0 , 1 , 2 "

  selected, num = select_gpus([1, 2])
  assert selected == [1, 2]
  assert num == 2


def test_select_gpus_empty_segments():
  """Handles empty segments in CUDA_VISIBLE_DEVICES.
  
  测试由于连续逗号导致的空段过滤容错能力。
  """
  # This can happen with malformed environment variables
  os.environ["CUDA_VISIBLE_DEVICES"] = "0,,2"

  selected, num = select_gpus([0, 1])
  assert selected == [0, 2]
  assert num == 2


def test_select_gpus_respects_user_order():
  """Preserves the order specified by the user.
  
  测试保持用户指定的 GPU 顺序（例如逆序输入）。
  """
  os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

  # User requests in reverse order / 用户逆序请求
  selected, num = select_gpus([3, 2, 1, 0])
  assert selected == [3, 2, 1, 0]
  assert num == 4


def test_select_gpus_cpu_mode_explicit():
  """Selects CPU mode when None is specified.
  
  测试显式指定 None 时返回 CPU 运行模式。
  """
  os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

  selected, num = select_gpus(None)
  assert selected is None
  assert num == 0


def test_select_gpus_cpu_mode_empty_cuda_visible_devices():
  """Selects CPU mode when CUDA_VISIBLE_DEVICES is empty.
  
  测试当 CUDA_VISIBLE_DEVICES 为空串时自动降级回退至 CPU 模式。
  """
  os.environ["CUDA_VISIBLE_DEVICES"] = ""

  # Should return CPU mode (None, 0) since no GPUs are visible
  selected, num = select_gpus([0])
  assert selected is None
  assert num == 0
