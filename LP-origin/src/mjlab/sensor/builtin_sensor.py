"""Sensors that wrap MuJoCo builtin sensors.

MuJoCo 原生内置物理传感器封装模块：
- 支持 IMU 核心单元（加速度计 ``accelerometer``、陀螺仪 ``gyro``、线速度计 ``velocimeter``）；
- 支持关节与肌腱状态（``jointpos``, ``jointvel``, ``jointactuatorfrc``, ``tendonpos`` 等）；
- 支持空间参考坐标系变换量（``framepos``, ``framequat``, ``framelinvel``, ``frameangvel`` 等）；
- 支持子树动力学（质心位置 ``subtreecom``、线速度 ``subtreelinvel`` 与角动量 ``subtreeangmom``）；
- 提供强类型对象引用 ``ObjRef`` 与自动化场景 MjSpec 注入校验。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.entity import Entity
from mjlab.sensor.sensor import Sensor, SensorCfg

# 支持的 MuJoCo 原生传感器类型字面量枚举
SensorType = Literal[
  # Site sensors. / 基于标记点 (site) 的传感器
  "accelerometer",
  "velocimeter",
  "gyro",
  "force",
  "torque",
  "magnetometer",
  "rangefinder",
  # Joint sensors. / 关节状态与限位传感器
  "jointpos",
  "jointvel",
  "jointlimitpos",
  "jointlimitvel",
  "jointlimitfrc",
  "jointactuatorfrc",
  # Tendon sensors. / 肌腱状态传感器
  "tendonpos",
  "tendonvel",
  "tendonactuatorfrc",
  # Actuator sensors. / 执行器输出传感器
  "actuatorpos",
  "actuatorvel",
  "actuatorfrc",
  # Frame sensors. / 空间坐标系变换与运动学传感器
  "framepos",
  "framequat",
  "framexaxis",
  "frameyaxis",
  "framezaxis",
  "framelinvel",
  "frameangvel",
  "framelinacc",
  "frameangacc",
  # Subtree sensors. / 运动学分支子树动力学传感器
  "subtreecom",
  "subtreelinvel",
  "subtreeangmom",
  # Misc. / 其它基础物理量与时钟
  "e_potential",
  "e_kinetic",
  "clock",
]

# 传感器类型到 MuJoCo 底层枚举常量的映射表
_SENSOR_TYPE_MAP = {
  # Site sensors.
  "accelerometer": mujoco.mjtSensor.mjSENS_ACCELEROMETER,
  "velocimeter": mujoco.mjtSensor.mjSENS_VELOCIMETER,
  "gyro": mujoco.mjtSensor.mjSENS_GYRO,
  "force": mujoco.mjtSensor.mjSENS_FORCE,
  "torque": mujoco.mjtSensor.mjSENS_TORQUE,
  "magnetometer": mujoco.mjtSensor.mjSENS_MAGNETOMETER,
  "rangefinder": mujoco.mjtSensor.mjSENS_RANGEFINDER,
  # Joint sensors.
  "jointpos": mujoco.mjtSensor.mjSENS_JOINTPOS,
  "jointvel": mujoco.mjtSensor.mjSENS_JOINTVEL,
  "jointlimitpos": mujoco.mjtSensor.mjSENS_JOINTLIMITPOS,
  "jointlimitvel": mujoco.mjtSensor.mjSENS_JOINTLIMITVEL,
  "jointlimitfrc": mujoco.mjtSensor.mjSENS_JOINTLIMITFRC,
  "jointactuatorfrc": mujoco.mjtSensor.mjSENS_JOINTACTFRC,
  # Tendon sensors.
  "tendonpos": mujoco.mjtSensor.mjSENS_TENDONPOS,
  "tendonvel": mujoco.mjtSensor.mjSENS_TENDONVEL,
  "tendonactuatorfrc": mujoco.mjtSensor.mjSENS_TENDONACTFRC,
  # Actuator sensors.
  "actuatorpos": mujoco.mjtSensor.mjSENS_ACTUATORPOS,
  "actuatorvel": mujoco.mjtSensor.mjSENS_ACTUATORVEL,
  "actuatorfrc": mujoco.mjtSensor.mjSENS_ACTUATORFRC,
  # Frame sensors.
  "framepos": mujoco.mjtSensor.mjSENS_FRAMEPOS,
  "framequat": mujoco.mjtSensor.mjSENS_FRAMEQUAT,
  "framexaxis": mujoco.mjtSensor.mjSENS_FRAMEXAXIS,
  "frameyaxis": mujoco.mjtSensor.mjSENS_FRAMEYAXIS,
  "framezaxis": mujoco.mjtSensor.mjSENS_FRAMEZAXIS,
  "framelinvel": mujoco.mjtSensor.mjSENS_FRAMELINVEL,
  "frameangvel": mujoco.mjtSensor.mjSENS_FRAMEANGVEL,
  "framelinacc": mujoco.mjtSensor.mjSENS_FRAMELINACC,
  "frameangacc": mujoco.mjtSensor.mjSENS_FRAMEANGACC,
  # Subtree sensors.
  "subtreecom": mujoco.mjtSensor.mjSENS_SUBTREECOM,
  "subtreelinvel": mujoco.mjtSensor.mjSENS_SUBTREELINVEL,
  "subtreeangmom": mujoco.mjtSensor.mjSENS_SUBTREEANGMOM,
  # Misc.
  "clock": mujoco.mjtSensor.mjSENS_CLOCK,
  "e_potential": mujoco.mjtSensor.mjSENS_E_POTENTIAL,
  "e_kinetic": mujoco.mjtSensor.mjSENS_E_KINETIC,
}

# 挂载几何目标类型到 MuJoCo 底层枚举映射表
_OBJECT_TYPE_MAP = {
  "body": mujoco.mjtObj.mjOBJ_BODY,
  "xbody": mujoco.mjtObj.mjOBJ_XBODY,
  "joint": mujoco.mjtObj.mjOBJ_JOINT,
  "geom": mujoco.mjtObj.mjOBJ_GEOM,
  "site": mujoco.mjtObj.mjOBJ_SITE,
  "actuator": mujoco.mjtObj.mjOBJ_ACTUATOR,
  "tendon": mujoco.mjtObj.mjOBJ_TENDON,
  "camera": mujoco.mjtObj.mjOBJ_CAMERA,
}

# 必须附着在 site 上的传感器集合
_SENSORS_REQUIRING_SITE = {
  "accelerometer",
  "velocimeter",
  "gyro",
  "force",
  "torque",
  "magnetometer",
  "rangefinder",
}

# 必须具备空间参考系的传感器集合
_SENSORS_REQUIRING_SPATIAL_FRAME = {
  "framepos",
  "framequat",
  "framexaxis",
  "frameyaxis",
  "framezaxis",
  "framelinvel",
  "frameangvel",
  "framelinacc",
  "frameangacc",
}

# 必须指定刚体 (body) 的传感器集合
_SENSORS_REQUIRING_BODY = {
  "subtreecom",
  "subtreelinvel",
  "subtreeangmom",
}

# 指定特定物理对象类型的传感器映射
_SENSOR_OBJECT_REQUIREMENTS = {
  "jointpos": "joint",
  "jointvel": "joint",
  "jointlimitpos": "joint",
  "jointlimitvel": "joint",
  "jointlimitfrc": "joint",
  "jointactuatorfrc": "joint",
  "tendonpos": "tendon",
  "tendonvel": "tendon",
  "tendonactuatorfrc": "tendon",
  "actuatorpos": "actuator",
  "actuatorvel": "actuator",
  "actuatorfrc": "actuator",
}

_SPATIAL_FRAME_TYPES = {"body", "xbody", "geom", "site", "camera"}
_SENSORS_ALLOWING_REF = {
  "framepos",
  "framequat",
  "framexaxis",
  "frameyaxis",
  "framezaxis",
  "framelinvel",
  "frameangvel",
  "framelinacc",
  "frameangacc",
}


@dataclass
class ObjRef:
  """Reference to a MuJoCo object (body, joint, site, etc.).

  MuJoCo 物理对象引用（刚体、关节、标记点、几何体等）：
  用于指明传感器挂载的几何实体及其相对参考坐标系。
  entity 字段支持在机器人/场景命名空间中实现隔离与自动前缀组合。
  """

  type: Literal[
    "body", "xbody", "joint", "geom", "site", "actuator", "tendon", "camera"
  ]
  """Type of the object. / 目标物理对象的几何/结构类型。"""
  name: str
  """Name of the object. / 目标物理对象的原始名称。"""
  entity: str | None = None
  """Optional entity prefix for the object name. / 可选的实体命名空间前缀。"""

  def prefixed_name(self) -> str:
    """Get the full name with entity prefix if applicable.

    获取带有实体命名空间前缀的完整全局唯一名称（例如 'robot/torso'）。
    """
    if self.entity:
      return f"{self.entity}/{self.name}"
    return self.name


@dataclass
class BuiltinSensorCfg(SensorCfg):
  """Configuration for a MuJoCo builtin sensor.

  MuJoCo 原生内置传感器参数配置：
  定义传感器类型、附着目标对象 (obj)、相对参考系对象 (ref) 以及输出截断极值 (cutoff)。
  """

  sensor_type: SensorType
  """Which builtin sensor to use. / 使用的原生内置传感器类型。"""
  obj: ObjRef | None = None
  """The type and name of the object the sensor is attached to. / 传感器所挂载的目标物理对象。"""
  ref: ObjRef | None = None
  """The type and name of object to which the frame-of-reference is attached to. / 相对测量参考坐标系对象。"""
  cutoff: float = 0.0
  """When positive, limits the absolute value of the sensor output. / 输出绝对值限幅截断（若大于 0 生效）。"""

  def __post_init__(self) -> None:
    """Validate sensor configuration and object compatibility.

    后初始化校验：检查附着对象与参考系是否满足 MuJoCo 物理引擎的严格约束。
    """
    # 自动补充实体前缀 / Auto-prefix sensor name if it references an entity
    if self.obj is not None and self.obj.entity is not None:
      self.name = f"{self.obj.entity}/{self.name}"

    # 1. 校验 Site 类传感器
    if self.sensor_type in _SENSORS_REQUIRING_SITE:
      if self.obj is None:
        raise ValueError(
          f"Sensor type '{self.sensor_type}' requires obj with type='site'"
        )
      if self.obj.type != "site":
        raise ValueError(
          f"Sensor type '{self.sensor_type}' requires obj.type='site', got "
          f"'{self.obj.type}'"
        )

    # 2. 校验空间位姿类传感器
    elif self.sensor_type in _SENSORS_REQUIRING_SPATIAL_FRAME:
      if self.obj is None:
        raise ValueError(
          f"Sensor type '{self.sensor_type}' requires obj with spatial frame"
        )
      if self.obj.type not in _SPATIAL_FRAME_TYPES:
        raise ValueError(
          f"Sensor type '{self.sensor_type}' requires obj.type in "
          f"{_SPATIAL_FRAME_TYPES}, got '{self.obj.type}'"
        )

    # 3. 校验刚体类传感器
    elif self.sensor_type in _SENSORS_REQUIRING_BODY:
      if self.obj is None:
        raise ValueError(
          f"Sensor type '{self.sensor_type}' requires obj with type='body'"
        )
      if self.obj.type != "body":
        raise ValueError(
          f"Sensor type '{self.sensor_type}' requires obj.type='body', "
          f"got '{self.obj.type}'"
        )

    # 4. 校验关节与执行器类型传感器
    elif self.sensor_type in _SENSOR_OBJECT_REQUIREMENTS:
      required_type = _SENSOR_OBJECT_REQUIREMENTS[self.sensor_type]
      if self.obj is None:
        raise ValueError(
          f"Sensor type '{self.sensor_type}' requires obj with type='{required_type}'"
        )
      if self.obj.type != required_type:
        raise ValueError(
          f"Sensor type '{self.sensor_type}' requires obj.type='{required_type}', "
          f"got '{self.obj.type}'"
        )

    # 5. 校验 ref 参考系仅限支持的坐标系传感器
    if self.ref is not None and self.sensor_type not in _SENSORS_ALLOWING_REF:
      raise ValueError(
        f"Sensor type '{self.sensor_type}' does not support ref specification"
      )

  def build(self) -> BuiltinSensor:
    """Build sensor runtime instance. / 构建传感器运行时实例。"""
    return BuiltinSensor(self)


class BuiltinSensor(Sensor[torch.Tensor]):
  """Wrapper over MuJoCo builtin sensors.

  MuJoCo 原生内置传感器包装器：
  既支持向场景模型规范 (MjSpec) 动态注入新传感器，也支持直接绑定机器人 XML 中已定义的原生传感器。
  通过切片视图从 Warp 的 ``sensordata`` 共享张量中零拷贝读取当前输出。
  输出张量形状依据传感器类型自适应（例如 accelerometer: (N, 3)，framequat: (N, 4)）。
  """

  def __init__(
    self, cfg: BuiltinSensorCfg | None = None, name: str | None = None
  ) -> None:
    """Initialize BuiltinSensor.

    初始化原生内置传感器。

    Args:
      cfg: Sensor configuration (for newly declared sensors). / 传感器配置对象。
      name: Existing sensor name in XML (when cfg is None). / 已有 XML 传感器名称。
    """
    super().__init__()
    if cfg is not None:
      self._name = cfg.name
      self.cfg: BuiltinSensorCfg | None = cfg
    else:
      assert name is not None, "Must provide either cfg or name"
      self._name = name
      self.cfg = None
    self._data: mjwarp.Data | None = None
    self._data_view: torch.Tensor | None = None

  @classmethod
  def from_existing(cls, name: str) -> BuiltinSensor:
    """Wrap an existing sensor already defined in entity XML.

    工厂方法：包装在实体 XML 中已预先定义的原生传感器。
    """
    return cls(cfg=None, name=name)

  def edit_spec(self, scene_spec: mujoco.MjSpec, entities: dict[str, Entity]) -> None:
    """Inject this builtin sensor into the MuJoCo MjSpec before compilation.

    在模型编译前将该传感器配置插入全局场景 MjSpec 中：
    自动检查同名冲突，防范实体 XML 与场景配置重复声明。
    """
    del entities
    if self.cfg is None:
      return

    # Check for duplicate sensors. / 检查同名冲突
    for sensor in scene_spec.sensors:
      if sensor.name == self.cfg.name:
        is_entity_scoped = self.cfg.obj is not None and self.cfg.obj.entity is not None
        if is_entity_scoped:
          raise ValueError(
            f"Sensor '{self.cfg.name}' is defined in both entity XML and scene config. "
            f"Remove the sensor definition from the entity XML file, or remove the "
            f"BuiltinSensorCfg from scene.sensors."
          )
        else:
          raise ValueError(
            f"Sensor '{self.cfg.name}' already exists in the scene. "
            f"Rename this sensor to avoid conflicts."
          )

    # 注入传感器定义至 MjSpec / Add sensor to spec
    scene_spec.add_sensor(
      name=self.cfg.name,
      type=_SENSOR_TYPE_MAP[self.cfg.sensor_type],
      objtype=(
        _OBJECT_TYPE_MAP[self.cfg.obj.type] if self.cfg.obj is not None else None
      ),
      objname=(self.cfg.obj.prefixed_name() if self.cfg.obj is not None else None),
      reftype=(
        _OBJECT_TYPE_MAP[self.cfg.ref.type] if self.cfg.ref is not None else None
      ),
      refname=(self.cfg.ref.prefixed_name() if self.cfg.ref is not None else None),
      cutoff=self.cfg.cutoff if self.cfg.cutoff > 0 else None,
    )

  def initialize(
    self, mj_model: mujoco.MjModel, model: mjwarp.Model, data: mjwarp.Data, device: str
  ) -> None:
    """Initialize sensor slice view from compiled MuJoCo data buffer.

    编译后初始化：查询传感器在全局 ``sensordata`` 数组中的首地址 (adr) 和维度 (dim)，
    构建零拷贝的切片视图 ``_data_view``。
    """
    del model, device
    self._data = data
    sensor = mj_model.sensor(self._name)
    start = sensor.adr[0]
    dim = sensor.dim[0]
    self._data_view = self._data.sensordata[:, start : start + dim]

  def _compute_data(self) -> torch.Tensor:
    """Return the zero-copy slice of sensordata for all environments.

    返回多环境向量化的传感器数据切片张量 (形状为 [num_envs, dim])。
    """
    assert self._data_view is not None
    return self._data_view
