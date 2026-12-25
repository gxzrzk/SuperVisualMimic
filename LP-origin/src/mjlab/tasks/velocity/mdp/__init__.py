"""Velocity and navigation MDP terms package.
速度跟踪与目标导航马尔可夫决策过程 (MDP) 管理项组件包。

Exports commands, curriculums, observations, rewards, terminations, and safety terms
for quadruped/humanoid locomotion and navigation tasks.
导出面向四足与双足人形机器人运动控制与自主导航的指令生成器、课程调度项、特征观测项、奖励函数与终止准则。
"""

from mjlab.envs.mdp import *  # noqa: F401, F403

from .circular_goal_command import *  # noqa: F403
from .curriculums import *  # noqa: F403
from .goal_command import *  # noqa: F403
from .keyboard_command import *  # noqa: F403

# NOTE: observations must be imported LAST because it defines functions with the
# same names as some command modules (e.g., reachable_goal_command), and we want
# the functions to take precedence for use in ObservationTermCfg.func
# 注意: observations 必须在最后导入，因为它定义了与某些命令模块同名的观测函数 (如 reachable_goal_command)，
# 确保在 ObservationTermCfg.func 配置中优先解析为函数对象。
from .observations import *  # noqa: F403
from .reachable_goal_command import *  # noqa: F403
from .rewards import *  # noqa: F403
from .terminations import *  # noqa: F403
from .velocity_command import *  # noqa: F403
