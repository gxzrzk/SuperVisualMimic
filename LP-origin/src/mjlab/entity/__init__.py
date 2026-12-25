"""Entity module representing articulate bodies and robots in simulation.

实体与多刚体铰接机器人模块：
- ``EntityData``: 实体状态张量（关节位置/速度/加速度、全局刚体位姿/速度/线角加速度、目标指令缓存）；
- ``Entity``: 机器人实体主类，负责 MjSpec 几何组装、局部索引到全局物理索引映射、控制命令下发与状态同步；
- ``EntityCfg`` / ``EntityArticulationInfoCfg``: 机器人模型资产路径、关节与刚体属性配置；
- ``EntityIndexing``: 实体内部刚体、几何体、关节与控制通道的索引映射器。
"""

from mjlab.entity.data import EntityData as EntityData
from mjlab.entity.entity import Entity as Entity
from mjlab.entity.entity import EntityArticulationInfoCfg as EntityArticulationInfoCfg
from mjlab.entity.entity import EntityCfg as EntityCfg
from mjlab.entity.entity import EntityIndexing as EntityIndexing
