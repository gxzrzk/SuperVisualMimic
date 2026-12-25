r"""Tests for mjlab.utils.lab_api.math module / 机器人数学运算工具包单元测试.

本测试模块验证 `mjlab.utils.lab_api.math` 中的三维位姿变换数学算子：
- `apply_delta_pose`：验证在零旋转增量 $\Delta \boldsymbol{\theta} = \mathbf{0}$ 与零平移增量 $\Delta \mathbf{p} = \mathbf{0}$ 下，
  输出位姿的数值有限性（Finite / 杜绝除零或 NaN 梯度）及恒等变换保真度：
  $$\mathbf{p}_{target} = \mathbf{p}_{source} + \mathbf{R}(\mathbf{q}_{source}) \Delta \mathbf{p}, \quad \mathbf{q}_{target} = \Delta \mathbf{q} \ast \mathbf{q}_{source}$$
"""

import pytest
import torch
from conftest import get_test_device

from mjlab.utils.lab_api.math import apply_delta_pose


@pytest.fixture
def device():
  """Test device fixture / 测试设备 Fixture."""
  return get_test_device()


def test_apply_delta_pose_zero_rotation_is_finite_and_identity(device):
  r"""Zero rotation delta should return finite values and preserve input pose.
  
  测试当位姿增量 $\Delta \mathbf{T} = [\Delta \mathbf{p}, \Delta \boldsymbol{\theta}] = \mathbf{0}$ 时，
  输出目标位置与姿态四元数数值有界（无 NaN），且与源位姿严格相等。
  """
  source_pos = torch.zeros(2, 3, device=device)
  source_rot = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], device=device)
  delta_pose = torch.zeros(2, 6, device=device)

  target_pos, target_rot = apply_delta_pose(source_pos, source_rot, delta_pose)

  assert torch.isfinite(target_pos).all()
  assert torch.isfinite(target_rot).all()
  assert torch.allclose(target_pos, source_pos)
  assert torch.allclose(target_rot, source_rot)
