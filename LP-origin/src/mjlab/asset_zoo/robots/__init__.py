"""Robot configurations and asset definitions.
机器人配置及几何模型资产定义包。

导出 Unitree G1 系列机器人的规格工厂函数与动作缩放比例常量。
"""

from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
  G1_ACTION_SCALE as G1_ACTION_SCALE,
  G1_V5_ACTION_SCALE as G1_V5_ACTION_SCALE,
  G1_V15_ACTION_SCALE as G1_V15_ACTION_SCALE,
  get_active_g1_action_scale as get_active_g1_action_scale,
  get_active_g1_n3_robot_cfg as get_active_g1_n3_robot_cfg,
  get_g1_n3_robot_cfg as get_g1_n3_robot_cfg,
  get_g1_n3_v5_robot_cfg as get_g1_n3_v5_robot_cfg,
  get_g1_n3_v15_robot_cfg as get_g1_n3_v15_robot_cfg,
  get_g1_robot_cfg as get_g1_robot_cfg,
  get_g1_v5_robot_cfg as get_g1_v5_robot_cfg,
)
