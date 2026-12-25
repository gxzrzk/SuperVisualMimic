r"""Tests for asset zoo (机器人资产库编译测试).

本测试模块验证机器人资产库（Asset Zoo，如 Unitree G1 等）中的机器人配置能够成功编译为有效的 MuJoCo 底层物理模型（MjModel）。
"""

import mujoco
import pytest

from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.entity import Entity


@pytest.mark.parametrize(
  "robot_name,robot_cfg_fn",
  [
    ("G1", get_g1_robot_cfg),
  ],
)
def test_robot_compiles_parametrized(robot_name: str, robot_cfg_fn) -> None:
  """Tests that all robots in the asset zoo compile without errors.
  
  参数化验证资产库中所有机器人实体的 MjSpec 能够顺利编译为 mujoco.MjModel 实例。
  """
  robot_cfg = robot_cfg_fn()
  assert isinstance(Entity(robot_cfg).compile(), mujoco.MjModel)
