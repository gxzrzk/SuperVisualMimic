"""Render manager coordinating batch camera rendering with Warp and CUDA graphs.

多相机批量渲染管理调度器（基于 Warp 与 CUDA 图）：
- 统一协调场景内全部相机传感器的 GPU 批量渲染；
- 静态使能与动态切换（两级控制体系：初始化时静态过滤无传感器绑定的闲置相机，运行时动态按需控制 RGB/深度输出）；
- 捕获并重放渲染 CUDA 图，消除多相机核函数发射开销；
- 并行解包 uint32 紧凑格式为 RGB uint8 张量。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp

if TYPE_CHECKING:
  from mjlab.sensor.camera_sensor import CameraSensor


@wp.kernel
def _unpack_rgb_kernel(
  packed: wp.array2d(dtype=wp.uint32),  # type: ignore
  rgb: wp.array3d(dtype=wp.uint8),  # type: ignore
):
  """Unpack ABGR uint32 pixels into separate R, G, B uint8 channels.

  Warp GPU 并行解包内核：
  将底层渲染器生成的 32 位整型 (ABGR) 紧凑像素快速解包为独立的 R, G, B 三通道无符号 8 位整型。
  """
  world_idx, pixel_idx = wp.tid()  # type: ignore
  b = wp.uint8(packed[world_idx, pixel_idx] & wp.uint32(0xFF))
  g = wp.uint8((packed[world_idx, pixel_idx] >> wp.uint32(8)) & wp.uint32(0xFF))
  r = wp.uint8((packed[world_idx, pixel_idx] >> wp.uint32(16)) & wp.uint32(0xFF))
  rgb[world_idx, pixel_idx, 0] = r
  rgb[world_idx, pixel_idx, 1] = g
  rgb[world_idx, pixel_idx, 2] = b


class RenderManager:
  """Manages rendering for all camera sensors in a scene.

  场景相机传感器批量渲染管理器：
  通过两级控制系统协调多相机渲染：
  1. **静态激活控制 (cam_active)**: 在初始化时仅将绑定了传感器的相机纳入渲染上下文；
     过滤 XML 中未被使用的闲置相机，节约显存；
  2. **动态开关控制 (render_rgb/render_depth)**: 在每次调用 ``render()`` 时，
     动态控制已使能相机的 RGB 或深度渲染开关。
  """

  def __init__(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    camera_sensors: list[CameraSensor],
    device: str,
  ):
    """Initialize RenderManager.

    初始化批量渲染管理器。

    Args:
      mj_model: Compiled MuJoCo C model. / 已编译的原生 MuJoCo 模型。
      model: MJWarp model. / Warp 端模型结构体。
      data: MJWarp data. / Warp 端仿真数据。
      camera_sensors: List of camera sensor instances. / 注册的相机传感器实例列表。
      device: Compute device string. / 计算设备字符串。
    """
    self.wp_device = wp.get_device(device)

    # 按相机编号排序，与 mujoco_warp 内部相机槽位对齐 / Sort sensors by camera index
    self.camera_sensors = sorted(camera_sensors, key=lambda s: s.camera_idx)
    camera_resolutions = [(s.cfg.width, s.cfg.height) for s in self.camera_sensors]
    render_rgb = ["rgb" in s.cfg.type for s in self.camera_sensors]
    render_depth = ["depth" in s.cfg.type for s in self.camera_sensors]

    # 构建 MuJoCo 相机 ID -> 列表索引映射 / Map camera ID to list index
    self._cam_idx_to_list_idx = {
      s.camera_idx: idx for idx, s in enumerate(self.camera_sensors)
    }

    # 校验所有相机传感器的全局渲染属性一致性 / Validate consistent rendering settings
    first_sensor = self.camera_sensors[0]
    use_textures = first_sensor.cfg.use_textures
    use_shadows = first_sensor.cfg.use_shadows
    enabled_geom_groups = list(first_sensor.cfg.enabled_geom_groups)

    for sensor in self.camera_sensors[1:]:
      if sensor.cfg.use_textures != use_textures:
        raise ValueError(
          f"Camera sensor '{sensor.cfg.name}' has "
          f"use_textures={sensor.cfg.use_textures}, "
          f"but '{first_sensor.cfg.name}' has use_textures={use_textures}. "
          "All camera sensors must have the same use_textures setting."
        )
      if sensor.cfg.use_shadows != use_shadows:
        raise ValueError(
          f"Camera sensor '{sensor.cfg.name}' has "
          f"use_shadows={sensor.cfg.use_shadows}, "
          f"but '{first_sensor.cfg.name}' has use_shadows={use_shadows}. "
          "All camera sensors must have the same use_shadows setting."
        )
      if tuple(sensor.cfg.enabled_geom_groups) != tuple(enabled_geom_groups):
        raise ValueError(
          f"Camera sensor '{sensor.cfg.name}' has enabled_geom_groups="
          f"{sensor.cfg.enabled_geom_groups}, but '{first_sensor.cfg.name}' has "
          f"enabled_geom_groups={tuple(enabled_geom_groups)}. "
          "All camera sensors must have the same enabled_geom_groups setting."
        )

    # 构建静态激活掩码：仅标记已配置传感器的相机为 True / Build cam_active list
    cam_active = [False] * mj_model.ncam
    for sensor in self.camera_sensors:
      cam_active[sensor.camera_idx] = True

    with wp.ScopedDevice(self.wp_device):
      self._ctx = mjwarp.create_render_context(  # type: ignore[attr-defined]
        mjm=mj_model,
        m=model.struct,  # type: ignore
        d=data.struct,  # type: ignore
        cam_res=camera_resolutions,
        render_rgb=render_rgb,
        render_depth=render_depth,
        use_textures=use_textures,
        use_shadows=use_shadows,
        enabled_geom_groups=enabled_geom_groups,
        cam_active=cam_active,
      )

    self._model = model
    self._data = data
    self._render_rgb = render_rgb
    self._render_depth = render_depth
    self._rgb_adr = self._ctx.rgb_adr.numpy()
    self._depth_adr = self._ctx.depth_adr.numpy()
    self._rgb_size = self._ctx.rgb_size.numpy()
    self._depth_size = self._ctx.depth_size.numpy()
    self._render_rgb_torch = wp.to_torch(self._ctx.render_rgb)
    self._render_depth_torch = wp.to_torch(self._ctx.render_depth)

    # 若需要 RGB 渲染，预分配 GPU 解包缓冲区 / Pre-allocate unpack buffer
    if any(render_rgb):
      self._rgb_unpacked = wp.array3d(
        shape=(data.nworld, self._ctx.rgb_data.shape[1], 3),
        dtype=wp.uint8,
        device=self.wp_device,
      )
    else:
      self._rgb_unpacked = None

    for sensor in self.camera_sensors:
      sensor.set_render_manager(self)

    # 检测并捕获渲染 CUDA 图 / Capture render CUDA graph
    self.use_cuda_graph = self.wp_device.is_cuda and wp.is_mempool_enabled(
      self.wp_device
    )
    self.create_graph()

  def create_graph(self) -> None:
    """Capture CUDA graph for render kernel. / 捕获渲染操作的 CUDA 静态图。"""
    self.render_graph = None
    if self.use_cuda_graph:
      with wp.ScopedDevice(self.wp_device):
        with wp.ScopedCapture() as capture:
          mjwarp.render(self._model, self._data, self._ctx)  # type: ignore[attr-defined]
        self.render_graph = capture.graph

  def render(self) -> None:
    """Render all enabled cameras.

    执行所有启用相机的批量 GPU 渲染与 RGB 解包操作。
    """
    any_rgb_rendered = False

    for idx, sensor in enumerate(self.camera_sensors):
      should_render_rgb = "rgb" in sensor.cfg.type
      should_render_depth = "depth" in sensor.cfg.type

      self._render_rgb_torch[idx] = should_render_rgb
      self._render_depth_torch[idx] = should_render_depth

      if should_render_rgb:
        any_rgb_rendered = True

    with wp.ScopedDevice(self.wp_device):
      if self.use_cuda_graph and self.render_graph is not None:
        wp.capture_launch(self.render_graph)
      else:
        mjwarp.render(self._model, self._data, self._ctx)  # type: ignore[attr-defined]

    # 解包紧凑 uint32 像素为 3 通道 uint8 / Launch unpack kernel
    if any_rgb_rendered and self._rgb_unpacked is not None:
      wp.launch(
        _unpack_rgb_kernel,
        dim=(self._data.nworld, self._ctx.rgb_data.shape[1]),
        inputs=[self._ctx.rgb_data],
        outputs=[self._rgb_unpacked],
        device=self.wp_device,
      )

  def get_rgb(self, cam_idx: int) -> torch.Tensor:
    """Get unpacked RGB tensor for a camera.

    获取指定相机的 RGB 图像张量 (形状为 [num_envs, height, width, 3])。
    """
    if self._rgb_unpacked is None:
      raise RuntimeError(
        "RGB rendering is not enabled. Ensure at least one camera sensor has "
        "'rgb' in its type configuration."
      )

    if cam_idx not in self._cam_idx_to_list_idx:
      available = list(self._cam_idx_to_list_idx.keys())
      raise KeyError(
        f"Camera ID {cam_idx} not found in RenderManager. "
        f"Available camera IDs: {available}"
      )

    list_idx = self._cam_idx_to_list_idx[cam_idx]
    rgb_unpacked_torch = wp.to_torch(self._rgb_unpacked)
    start = int(self._rgb_adr[list_idx])
    size = int(self._rgb_size[list_idx])
    rgb_flat = rgb_unpacked_torch[:, start : start + size]
    return rgb_flat.reshape(
      self._data.nworld,
      self.camera_sensors[list_idx].cfg.height,
      self.camera_sensors[list_idx].cfg.width,
      3,
    )

  def get_depth(self, cam_idx: int) -> torch.Tensor:
    """Get depth tensor for a camera.

    获取指定相机的深度图张量 (形状为 [num_envs, height, width, 1])。
    """
    if not any(self._render_depth):
      raise RuntimeError(
        "Depth rendering is not enabled. Ensure at least one camera sensor has "
        "'depth' in its type configuration."
      )

    if cam_idx not in self._cam_idx_to_list_idx:
      available = list(self._cam_idx_to_list_idx.keys())
      raise KeyError(
        f"Camera ID {cam_idx} not found in RenderManager. "
        f"Available camera IDs: {available}"
      )

    list_idx = self._cam_idx_to_list_idx[cam_idx]
    depth_torch = wp.to_torch(self._ctx.depth_data)
    start = int(self._depth_adr[list_idx])
    size = int(self._depth_size[list_idx])
    depth_flat = depth_torch[:, start : start + size]
    return depth_flat.reshape(
      self._data.nworld,
      self.camera_sensors[list_idx].cfg.height,
      self.camera_sensors[list_idx].cfg.width,
      1,
    )
