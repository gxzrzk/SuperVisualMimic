"""Scene module for composing entities, terrains, and sensors.

场景模块（负责组装实体、地形与多模态感知传感器）：
- ``SceneCfg``: 场景配置声明（实体字典、地形参数、全局传感器）；
- ``Scene``: 场景主控类，驱动多环境空间排布、地形网格组装、传感器初始化与多环境原点计算。
"""

from mjlab.scene.scene import Scene as Scene
from mjlab.scene.scene import SceneCfg as SceneCfg
