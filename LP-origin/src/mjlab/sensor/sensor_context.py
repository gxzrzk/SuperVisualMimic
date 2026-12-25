"""Shared render context for camera and raycast sensors.

相机渲染与光线投射传感器共享上下文与渲染调度器：
- ``SensorContext``: 统一管理底层 ``mujoco_warp.RenderContext``，
  协调相机离线着色器渲染与激光/ToF 光线在动态层次包围盒 (BVH) 上的硬件求交加速；
- ``_unpack_rgb_kernel``: Warp GPU 并行内核，将 ABGR 紧凑 32 位整型像素快速解包为 uint8 RGB 三通道张量；
- 支持与 PyTorch 的无缝零拷贝显存共享 (`get_rgb`, `get_depth`)。
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp

if TYPE_CHECKING:
  from mjlab.sensor.camera_sensor import CameraSensor
  from mjlab.sensor.raycast_sensor import RayCastSensor


@wp.kernel
def _unpack_rgb_kernel(
  packed: wp.array2d(dtype=wp.uint32),  # type: ignore[valid-type]
  rgb: wp.array3d(dtype=wp.uint8),  # type: ignore[valid-type]
):
  """Unpack ABGR uint32 pixels into separate R, G, B uint8 channels.

  Warp GPU 并行解包内核：
  将渲染器生成的紧凑 32 位无符号整型 (ABGR) 像素数据高效解包为独立的 R, G, B 无符号 8 位通道。
  每个线程负责 (world_idx, pixel_idx) 的单个像素解包。
  """
  world_idx, pixel_idx = wp.tid()  # type: ignore[attr-defined]
  val = packed[world_idx, pixel_idx]
  # 按位与及右移提取各 8 位颜色通道 / Bitwise extraction of color channels
  b = wp.uint8(val & wp.uint32(0xFF))
  g = wp.uint8((val >> wp.uint32(8)) & wp.uint32(0xFF))
  r = wp.uint8((val >> wp.uint32(16)) & wp.uint32(0xFF))
  rgb[world_idx, pixel_idx, 0] = r
  rgb[world_idx, pixel_idx, 1] = g
  rgb[world_idx, pixel_idx, 2] = b


# Fields that require per-pixel ray recomputation at render time.
# 在渲染时若发生域随机化修改，需要禁止静态光线预计算的模型属性字段
_RAY_FIELDS = frozenset({"cam_fovy", "cam_intrinsic"})


class SensorContext:
  """Container for shared sensing resources.

  视觉与光线投射感知共享上下文容器：
  集中管理供相机传感器（光栅化着色）与光线投射传感器（BVH 加速光线碰撞求交）共用的 ``RenderContext``。
  实际的 GPU 计算图捕获与执行由顶层 ``Simulation`` 统一调度。
  """

  def __init__(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    camera_sensors: list[CameraSensor],
    raycast_sensors: list[RayCastSensor],
    device: str,
  ):
    """Initialize SensorContext.

    初始化传感器共享上下文。

    Args:
      mj_model: Compiled MuJoCo C model. / 已编译的原生 MuJoCo 模型。
      model: MJWarp model. / Warp 端模型结构体。
      data: MJWarp data. / Warp 端仿真数据结构。
      camera_sensors: List of registered camera sensors. / 注册的相机传感器列表。
      raycast_sensors: List of registered raycast sensors. / 注册的光线投射传感器列表。
      device: Compute device string. / 计算设备字符串。
    """
    self._model = model
    self._data = data
    self.wp_device = wp.get_device(device)

    # 按相机 ID 升序排序相机传感器，确保多环境索引严格一致 / Sort camera sensors by index
    self.camera_sensors = sorted(camera_sensors, key=lambda s: s.camera_idx)
    self.raycast_sensors = raycast_sensors

    # MuJoCo camera ID -> 排序后的列表索引映射 / Map camera ID to list index
    self._cam_idx_to_list_idx = {
      s.camera_idx: idx for idx, s in enumerate(self.camera_sensors)
    }

    if self.camera_sensors:
      self._validate_sensor_settings()

    self._rgb_unpacked: wp.array | None = None
    self._rgb_torch: torch.Tensor | None = None
    self._depth_torch: torch.Tensor | None = None
    self._rgb_adr_np: list[int] | None = None
    self._depth_adr_np: list[int] | None = None
    self._disable_precomputed_rays = False
    self._create_context(mj_model)

    # 双向绑定上下文引用至各传感器 / Wire up sensors to use this context
    for sensor in self.camera_sensors:
      sensor.set_context(self)
    for sensor in self.raycast_sensors:
      sensor.set_context(self)

  @property
  def has_cameras(self) -> bool:
    """Whether any camera sensors are registered. / 是否包含任何相机传感器。"""
    return len(self.camera_sensors) > 0

  @property
  def has_raycasts(self) -> bool:
    """Whether any raycast sensors are registered. / 是否包含任何光线投射传感器。"""
    return len(self.raycast_sensors) > 0

  @property
  def render_context(self) -> mjwarp.RenderContext:
    """The underlying MJWarp RenderContext. / 底层 MJWarp 渲染上下文。"""
    return self._ctx

  def recreate(
    self,
    mj_model: mujoco.MjModel,
    expanded_fields: set[str] | None = None,
  ) -> None:
    """Recreate the render context after model fields are expanded.

    在模型字段完成域随机化扩展后重建渲染上下文：
    若视场角 (cam_fovy) 或内参矩阵被随机化，自动禁用预计算光线并在每次渲染时动态生成光线。
    """
    if expanded_fields is not None:
      self._disable_precomputed_rays = bool(expanded_fields & _RAY_FIELDS)
    self._create_context(mj_model)

  def prepare(self) -> None:
    """Pre-graph: transform rays to world frame.

    图前准备阶段：将传感器局部坐标系下的光线起始点与方向向量根据机器人当前基座姿态变换至世界坐标系。
    """
    for sensor in self.raycast_sensors:
      sensor.prepare_rays()

  def finalize(self) -> None:
    """Post-graph: compute raycast hit positions.

    图后收尾阶段：根据 BVH 求交所得的归一化距离计算各光线的击中点空间绝对位置及局部坐标。
    """
    for sensor in self.raycast_sensors:
      sensor.postprocess_rays()

  def get_rgb(self, cam_idx: int) -> torch.Tensor:
    """Get unpacked RGB data for a camera.

    获取指定相机已解包的 RGB 图像张量。

    Args:
      cam_idx: MuJoCo camera ID. / MuJoCo 相机几何体编号。

    Returns:
      Tensor of shape [num_envs, height, width, 3] (uint8).
      形状为 [num_envs, height, width, 3] 的无符号 8 位整型图像张量。
    """
    if self._rgb_unpacked is None:
      raise RuntimeError(
        "RGB rendering is not enabled. Ensure at least one camera sensor has 'rgb' in"
        " its data_types."
      )

    if cam_idx not in self._cam_idx_to_list_idx:
      available = list(self._cam_idx_to_list_idx.keys())
      raise KeyError(
        f"Camera ID {cam_idx} not found in SensorContext. "
        f"Available camera IDs: {available}"
      )

    list_idx = self._cam_idx_to_list_idx[cam_idx]

    assert self._rgb_adr_np is not None
    assert self._rgb_torch is not None
    rgb_adr = self._rgb_adr_np[list_idx]
    if rgb_adr < 0:
      raise RuntimeError(f"Camera ID {cam_idx} does not have RGB rendering enabled.")

    sensor = self.camera_sensors[list_idx]
    w, h = sensor.cfg.width, sensor.cfg.height
    num_pixels = w * h
    nworld = self._data.nworld

    # 从大张量中切片出该相机的像素区间并重塑维度 / Slice camera pixels and reshape
    cam_data = self._rgb_torch[:, rgb_adr : rgb_adr + num_pixels, :]
    return cam_data.view(nworld, h, w, 3)

  def get_depth(self, cam_idx: int) -> torch.Tensor:
    """Get depth data for a camera.

    获取指定相机的深度图张量。

    Args:
      cam_idx: MuJoCo camera ID. / MuJoCo 相机几何体编号。

    Returns:
      Tensor of shape [num_envs, height, width, 1] (float32).
      形状为 [num_envs, height, width, 1] 的单精度浮点深度张量（单位：米）。
    """
    if cam_idx not in self._cam_idx_to_list_idx:
      available = list(self._cam_idx_to_list_idx.keys())
      raise KeyError(
        f"Camera ID {cam_idx} not found in SensorContext. "
        f"Available camera IDs: {available}"
      )

    list_idx = self._cam_idx_to_list_idx[cam_idx]

    assert self._depth_adr_np is not None
    assert self._depth_torch is not None
    depth_adr = self._depth_adr_np[list_idx]
    if depth_adr < 0:
      raise RuntimeError(f"Camera ID {cam_idx} does not have depth rendering enabled.")

    sensor = self.camera_sensors[list_idx]
    w, h = sensor.cfg.width, sensor.cfg.height
    num_pixels = w * h
    nworld = self._data.nworld

    cam_data = self._depth_torch[:, depth_adr : depth_adr + num_pixels]
    return cam_data.view(nworld, h, w, 1)

  # Private methods. / 内部私有配置校验与渲染上下文创建

  def _validate_sensor_settings(self) -> None:
    """Validate that all camera sensors share render settings.

    校验所有注册的相机传感器是否共享统一的渲染全局配置（纹理、阴影与启用几何体分组）。
    """
    ref = self.camera_sensors[0].cfg
    for s in self.camera_sensors[1:]:
      cfg = s.cfg
      if cfg.use_textures != ref.use_textures:
        raise ValueError(
          "All camera sensors must share the same use_textures "
          f"setting. '{s.cfg.name}' differs from "
          f"'{ref.name}'."
        )
      if cfg.use_shadows != ref.use_shadows:
        raise ValueError(
          "All camera sensors must share the same use_shadows "
          f"setting. '{s.cfg.name}' differs from "
          f"'{ref.name}'."
        )
      if cfg.enabled_geom_groups != ref.enabled_geom_groups:
        raise ValueError(
          "All camera sensors must share the same "
          f"enabled_geom_groups. '{s.cfg.name}' differs from "
          f"'{ref.name}'."
        )

  def _raycast_geom_groups(self) -> set[int]:
    """Compute the union of geom groups across all raycast sensors.

    计算所有光线投射传感器所关注的碰撞几何体分组 (geom groups) 的并集。
    """
    groups: set[int] = set()
    for s in self.raycast_sensors:
      if s.cfg.include_geom_groups is None:
        return {0, 1, 2, 3, 4, 5}
      groups.update(s.cfg.include_geom_groups)
    return groups

  def _create_context(self, mj_model: mujoco.MjModel) -> None:
    """Create the mujoco_warp RenderContext.

    构造底层原生 ``mujoco_warp.RenderContext``：
    处理纹理、阴影、多相机分辨率、RGB/深度标志位及光线求交 BVH 加速结构的初始化。
    """
    ncam = mj_model.ncam
    cam_res: list[tuple[int, int]] | None = None
    render_rgb: list[bool] | None = None
    render_depth: list[bool] | None = None

    raycast_geom_groups = self._raycast_geom_groups()

    if self.camera_sensors:
      ref_cfg = self.camera_sensors[0].cfg
      use_textures = ref_cfg.use_textures
      use_shadows = ref_cfg.use_shadows
      cam_geom_groups = set(ref_cfg.enabled_geom_groups)

      # 几何体分组冲突检测与合并并集 / Merge geom groups if differ
      if self.raycast_sensors and raycast_geom_groups != cam_geom_groups:
        merged = sorted(cam_geom_groups | raycast_geom_groups)
        warnings.warn(
          "Camera enabled_geom_groups "
          f"{sorted(cam_geom_groups)} and raycast "
          f"include_geom_groups {sorted(raycast_geom_groups)}"
          f" differ. Using union {merged}.",
          stacklevel=2,
        )
        enabled_geom_groups = merged
      else:
        enabled_geom_groups = sorted(cam_geom_groups)

      # 构建相机激活掩码数组与分辨率列表 / Build cam_active mask
      cam_active = [False] * ncam
      cam_res = []
      render_rgb = []
      render_depth = []

      for s in self.camera_sensors:
        cam_active[s.camera_idx] = True
        cam_res.append((s.cfg.width, s.cfg.height))
        render_rgb.append("rgb" in s.cfg.data_types)
        render_depth.append("depth" in s.cfg.data_types)
    else:
      # 纯光线投射模式：仅需要构建 BVH，无需消耗算力渲染相机 / Raycasts-only
      use_textures = False
      use_shadows = False
      enabled_geom_groups = sorted(raycast_geom_groups)
      cam_active = [False] * ncam

    with wp.ScopedDevice(self.wp_device):
      self._ctx = mjwarp.create_render_context(
        mjm=mj_model,
        nworld=self._data.nworld,
        cam_res=cam_res,
        render_rgb=render_rgb,
        render_depth=render_depth,
        use_textures=use_textures,
        use_shadows=use_shadows,
        enabled_geom_groups=enabled_geom_groups,
        cam_active=cam_active,
        use_precomputed_rays=not self._disable_precomputed_rays,
      )

    # 缓存渲染上下文中的偏移地址数组 / Cache address arrays
    if self.camera_sensors:
      self._rgb_adr_np = self._ctx.rgb_adr.numpy().tolist()
      self._depth_adr_np = self._ctx.depth_adr.numpy().tolist()

    has_any_rgb = self._rgb_adr_np is not None and any(a >= 0 for a in self._rgb_adr_np)
    has_any_depth = self._depth_adr_np is not None and any(
      a >= 0 for a in self._depth_adr_np
    )

    # 为 RGB 解包分配 GPU 内存缓冲区 / Allocate RGB unpack buffer
    if has_any_rgb:
      total_rgb_pixels = self._ctx.rgb_data.shape[1]
      nworld = self._data.nworld
      self._rgb_unpacked = wp.zeros(
        (nworld, total_rgb_pixels, 3),
        dtype=wp.uint8,
        device=self.wp_device,
      )
      self._rgb_torch = wp.to_torch(self._rgb_unpacked)
    else:
      self._rgb_unpacked = None
      self._rgb_torch = None

    # 零拷贝获取深度图 PyTorch 视图 / Cache depth torch view
    if has_any_depth:
      self._depth_torch = wp.to_torch(self._ctx.depth_data)
    else:
      self._depth_torch = None

  def unpack_rgb(self) -> None:
    """Unpack packed uint32 RGB data into separate channels.

    调用 GPU 解包核函数将紧凑 uint32 像素拆解为 3 通道 uint8 张量：
    在 ``Simulation._sense_kernel()`` 中调用，可完整捕获进 CUDA 图。
    """
    if self._rgb_unpacked is not None:
      wp.launch(
        _unpack_rgb_kernel,
        dim=(self._data.nworld, self._ctx.rgb_data.shape[1]),
        inputs=[self._ctx.rgb_data],
        outputs=[self._rgb_unpacked],
        device=self.wp_device,
      )
