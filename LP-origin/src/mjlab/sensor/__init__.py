"""Sensor package providing perception models for robotics reinforcement learning.

机器人强化学习多模态感知传感器系统模块：
- ``BuiltinSensor`` / ``BuiltinSensorCfg``: 原生 MuJoCo 传感器（IMU、加速度计、陀螺仪、关节编码器等）；
- ``CameraSensor`` / ``CameraSensorCfg``: 离线 GPU 加速深度与 RGB 相机；
- ``ContactSensor`` / ``ContactSensorCfg``: 碰撞与接触力感知器（支持网格/几何体精细匹配与历史滤波）；
- ``RayCastSensor`` / ``RayCastSensorCfg``: 激光雷达与针孔视场 ToF 阵列光线投射测距传感器；
- ``SensorContext`` / ``RenderManager``: 统一感知渲染管线与动态 BVH 管理调度器。
"""

from mjlab.sensor.builtin_sensor import BuiltinSensor as BuiltinSensor
from mjlab.sensor.builtin_sensor import BuiltinSensorCfg as BuiltinSensorCfg
from mjlab.sensor.builtin_sensor import ObjRef as ObjRef
from mjlab.sensor.camera_sensor import CameraDataType as CameraDataType
from mjlab.sensor.camera_sensor import CameraSensor as CameraSensor
from mjlab.sensor.camera_sensor import CameraSensorCfg as CameraSensorCfg
from mjlab.sensor.camera_sensor import CameraSensorData as CameraSensorData
from mjlab.sensor.contact_sensor import ContactData as ContactData
from mjlab.sensor.contact_sensor import ContactMatch as ContactMatch
from mjlab.sensor.contact_sensor import ContactSensor as ContactSensor
from mjlab.sensor.contact_sensor import ContactSensorCfg as ContactSensorCfg
from mjlab.sensor.raycast_sensor import GridPatternCfg as GridPatternCfg
from mjlab.sensor.raycast_sensor import (
  PinholeCameraPatternCfg as PinholeCameraPatternCfg,
)
from mjlab.sensor.raycast_sensor import RayCastData as RayCastData
from mjlab.sensor.raycast_sensor import RayCastSensor as RayCastSensor
from mjlab.sensor.raycast_sensor import RayCastSensorCfg as RayCastSensorCfg
from mjlab.sensor.render_manager import RenderManager as RenderManager
from mjlab.sensor.sensor import Sensor as Sensor
from mjlab.sensor.sensor import SensorCfg as SensorCfg
from mjlab.sensor.sensor_context import SensorContext as SensorContext
