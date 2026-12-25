"""Camera sensor for RGB and depth rendering.

相机传感器模块（支持 RGB 彩色图与 Depth 深度图渲染）：
- ``CameraSensorCfg``: 相机配置（分辨率、视场角 fovy、位姿四元数、透视/正交投影、光照与阴影）；
- ``CameraSensorData``: 结构化输出数据（包含 ``rgb`` 与 ``depth`` 张量）；
- ``CameraSensor``: 封装渲染逻辑，支持包装既有 MuJoCo 相机或动态向 MjSpec 注入新相机。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.entity import Entity
from mjlab.sensor.sensor import Sensor, SensorCfg

if TYPE_CHECKING:
  from mjlab.sensor.sensor_context import SensorContext

# 相机可采集的数据类型字面量
CameraDataType = Literal["rgb", "depth"]

# Default MuJoCo fov, in degrees.
# MuJoCo 默认垂直视场角 (度)
_DEFAULT_CAM_FOVY = 45.0


@dataclass
class CameraSensorCfg(SensorCfg):
  """Configuration for a camera sensor.

  相机传感器参数配置：
  既可直接包装 XML 中已有的原生 MuJoCo 相机 (``camera_name``)，
  也可在指定位置 (pos/quat) 动态创建新相机，并挂载于 worldbody 或特定刚体 (``parent_body``) 上。

  注意：
    场景中所有相机传感器必须共享相同的 use_textures、use_shadows 和 enabled_geom_groups，
    这是底层 mujoco_warp 批量渲染内核的强制约束。
  """

  camera_name: str | None = None
  """Name of an existing MuJoCo camera to wrap. / 已有 MuJoCo 相机名称（若提供则直接包装，不新建）。"""

  parent_body: str | None = None
  """Parent body to attach a new camera to. / 新相机挂载的父刚体名称（None 表示挂载在世界根 worldbody 上）。"""

  pos: tuple[float, float, float] = (0.0, 0.0, 1.0)
  """Camera position relative to parent body. / 相机在父坐标系下的相对空间位置 (x, y, z)。"""

  quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
  """Camera orientation quaternion (w, x, y, z). / 相机四元数方向。"""

  fovy: float | None = None
  """Vertical field of view in degrees. None uses MuJoCo default. / 垂直方向视场角 (度)，None 表示默认 45 度。"""

  width: int = 160
  """Image width in pixels. / 图像宽度 (像素)。"""

  height: int = 120
  """Image height in pixels. / 图像高度 (像素)。"""

  data_types: tuple[CameraDataType, ...] = ("rgb",)
  """Data types to capture: any combination of "rgb" and "depth". / 采集的数据类型组合 ('rgb' 和/或 'depth')。"""

  use_textures: bool = True
  """Whether to use textures in rendering. / 渲染时是否开启纹理贴图。"""

  use_shadows: bool = False
  """Whether to use shadows in rendering. / 渲染时是否开启阴影计算。"""

  enabled_geom_groups: tuple[int, ...] = (0, 1, 2)
  """Geom groups (0-5) visible to the camera. / 对相机可见的几何体分组掩码。"""

  orthographic: bool = False
  """Use orthographic projection instead of perspective. / 是否采用正交投影（默认为透视投影）。"""

  clone_data: bool = False
  """If True, clone tensors on each access. / 访问数据时是否强制克隆（若就地修改返回张量则设为 True）。"""

  def __post_init__(self) -> None:
    """Validate requested camera data types. / 校验请求的数据类型合法性。"""
    valid = {"rgb", "depth"}
    invalid = {dt for dt in self.data_types if dt not in valid}
    if invalid:
      raise ValueError(f"Invalid camera data types: {invalid}. Valid types: {valid}")
    if not self.data_types:
      raise ValueError("At least one data type must be specified.")

  def build(self) -> CameraSensor:
    """Build sensor runtime instance. / 构建相机运行时实例。"""
    return CameraSensor(self)


@dataclass
class CameraSensorData:
  """Camera sensor output data structure.

  相机传感器输出数据结构：
  - ``rgb``: 形状为 ``[num_envs, height, width, 3]`` 的 uint8 彩色张量（若未启用则为 None）；
  - ``depth``: 形状为 ``[num_envs, height, width, 1]`` 的 float32 深度张量（单位：米，若未启用则为 None）。
  """

  rgb: torch.Tensor | None = None
  """RGB image [num_envs, height, width, 3] (uint8). None if not enabled. / RGB 彩色图像。"""

  depth: torch.Tensor | None = None
  """Depth image [num_envs, height, width, 1] (float32). None if not enabled. / 深度图像。"""


class CameraSensor(Sensor[CameraSensorData]):
  """Camera sensor for RGB and depth rendering.

  基于 GPU 光栅化的多环境并行相机传感器：
  与 ``SensorContext`` 紧密集成，在物理仿真推进时由 CUDA 图触发批量渲染，
  并通过零拷贝或按需克隆方式返回多环境 RGB/深度图。
  """

  requires_sensor_context = True

  def __init__(self, cfg: CameraSensorCfg) -> None:
    """Initialize CameraSensor. / 初始化相机传感器。"""
    super().__init__()
    self.cfg = cfg
    self._camera_name = cfg.camera_name if cfg.camera_name is not None else cfg.name
    self._is_wrapping_existing = cfg.camera_name is not None
    self._ctx: SensorContext | None = None
    self._camera_idx: int = -1

  @property
  def camera_name(self) -> str:
    """Camera name in MuJoCo model. / 相机在 MuJoCo 模型中的唯一名称。"""
    return self._camera_name

  @property
  def camera_idx(self) -> int:
    """Camera ID index in MuJoCo model. / 相机在 MuJoCo 模型中的编号索引。"""
    return self._camera_idx

  def edit_spec(
    self,
    scene_spec: mujoco.MjSpec,
    entities: dict[str, Entity],
  ) -> None:
    """Inject camera definition into MjSpec or reconfigure existing camera.

    在场景 MjSpec 中声明或修改相机几何体属性：
    - 若包装已有相机，则更新其视场角与正交投影属性；
    - 若新建相机，则挂载在指定父刚体或根坐标系下。
    """
    del entities

    if self._is_wrapping_existing:
      cam = scene_spec.camera(self._camera_name)
      assert isinstance(cam, mujoco.MjsCamera)
      if self.cfg.fovy is not None:
        cam.fovy = self.cfg.fovy
      if self.cfg.orthographic:
        cam.proj = mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC
      return

    # 获取父级刚体 / Find parent body
    if self.cfg.parent_body is not None:
      parent = scene_spec.body(self.cfg.parent_body)
    else:
      parent = scene_spec.worldbody

    proj = (
      mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC
      if self.cfg.orthographic
      else mujoco.mjtProjection.mjPROJ_PERSPECTIVE
    )
    parent.add_camera(
      name=self.cfg.name,
      pos=self.cfg.pos,
      quat=self.cfg.quat,
      fovy=self.cfg.fovy if self.cfg.fovy is not None else _DEFAULT_CAM_FOVY,
      resolution=[self.cfg.width, self.cfg.height],
      proj=proj,
    )

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    """Initialize camera index from compiled MuJoCo model.

    编译后初始化：查询相机名称在原生 MuJoCo 模型中的数值 ID。
    """
    del model, data, device

    try:
      cam = mj_model.camera(self._camera_name)
      self._camera_idx = cam.id
    except KeyError as e:
      available = [mj_model.camera(i).name for i in range(mj_model.ncam)]
      raise ValueError(
        f"Camera '{self._camera_name}' not found in model. Available: {available}"
      ) from e

  def set_context(self, ctx: SensorContext) -> None:
    """Bind shared SensorContext reference. / 绑定共享的 SensorContext 引用。"""
    self._ctx = ctx

  def _compute_data(self) -> CameraSensorData:
    """Extract RGB and/or depth tensors from SensorContext.

    从 SensorContext 渲染缓冲区中解包提取当前帧 RGB 与深度图像张量。
    """
    if self._ctx is None:
      raise RuntimeError(
        "CameraSensor requires a SensorContext. "
        "Ensure the sensor is part of a scene with "
        "sim.sense() calls."
      )
    rgb_data = None
    depth_data = None
    if "rgb" in self.cfg.data_types:
      rgb = self._ctx.get_rgb(self._camera_idx)
      rgb_data = rgb.clone() if self.cfg.clone_data else rgb
    if "depth" in self.cfg.data_types:
      depth = self._ctx.get_depth(self._camera_idx)
      depth_data = depth.clone() if self.cfg.clone_data else depth
    return CameraSensorData(rgb=rgb_data, depth=depth_data)
