"""Raycast sensor for terrain elevation scanning and obstacle detection.

用于地形标高扫描与障碍物探测的光线投射 (Raycast) 传感器模块：
- 支持两类典型光线发射模式：
  1. ``GridPatternCfg``: 2D 网格平行光线（用于地形高程图 Heightmap 采集，空间采样间距恒定）；
  2. ``PinholeCameraPatternCfg``: 针孔相机发散光束（模拟固态激光雷达 LiDAR 或 VL53L8CX 等多区 ToF 测距传感器）；
- 光线对齐参考系策略 (``ray_alignment``):
  - ``"base"``: 随机器人机体姿态全向旋转；
  - ``"yaw"``: 仅保留航向角 (Yaw)，消除俯仰/横滚影响，确保地面扫描线垂直向下；
  - ``"world"``: 严格对齐世界绝对重力系；
- 结合 NVIDIA Warp 与 MuJoCo BVH 层次包围盒求交加速，提供 GPU 级批量光线追踪求交；
- 结构化输出 ``RayCastData``（包含距离、击中点世界坐标、击中表面法向量及传感器位姿）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp
from mujoco_warp import rays

from mjlab.entity import Entity
from mjlab.sensor.builtin_sensor import ObjRef
from mjlab.sensor.sensor import Sensor, SensorCfg
from mjlab.utils.lab_api.math import quat_from_matrix

if TYPE_CHECKING:
  from mjlab.sensor.sensor_context import SensorContext
  from mjlab.viewer.debug_visualizer import DebugVisualizer

# NOTE: Need to define this here because it's not publicly exposed by mujoco_warp.
# 定义用于 geomgroup 掩码过滤的 6 维整型/浮点向量类型
vec6 = wp.types.vector(length=6, dtype=float)

# 光线方向对齐策略类型别名
RayAlignment = Literal["base", "yaw", "world"]


@dataclass
class GridPatternCfg:
  """Grid pattern - parallel rays in a 2D grid.

  2D 平行网格光线分布模式（正交光线投影）：
  所有光线指向同一方向（如沿局部 -Z 轴垂直向下），
  常用于采集地面高程地形图 (Height Map)，扫描点覆盖面积不随离地高度改变。
  """

  size: tuple[float, float] = (1.0, 1.0)
  """Grid size (length, width) in meters. / 网格在局部长与宽方向的物理跨度 (米)。"""

  resolution: float = 0.1
  """Spacing between rays in meters. / 光线网格点的空间步长间距 (米)。"""

  direction: tuple[float, float, float] = (0.0, 0.0, -1.0)
  """Ray direction in frame-local coordinates. / 局部坐标系下的光线发射方向单位向量。"""

  offset: tuple[float, float] = (0.0, 0.0)
  """Grid center offset (x, y) in meters. Default (0, 0) centers the grid. / 网格中心在 (x, y) 平面内的偏移量。"""

  def generate_rays(
    self, mj_model: mujoco.MjModel | None, device: str
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate ray pattern.

    生成平行网格光线在局部坐标系下的发射起点偏移与发射方向。

    Args:
      mj_model: MuJoCo model (unused for grid pattern). / 底层 MuJoCo 模型（网格模式无需使用）。
      device: Device for tensor operations. / 计算设备。

    Returns:
      Tuple of (local_offsets [N, 3], local_directions [N, 3]).
      光线局部位置偏移张量与方向单位张量。
    """
    del mj_model  # Unused for grid pattern
    size_x, size_y = self.size
    offset_x, offset_y = self.offset
    res = self.resolution

    # 生成局部 x 与 y 网格坐标点序列 / Generate coordinate sequences
    x = torch.arange(
      -size_x / 2 + offset_x,
      size_x / 2 + offset_x + res * 0.5,
      res,
      device=device,
      dtype=torch.float32,
    )
    y = torch.arange(
      -size_y / 2 + offset_y,
      size_y / 2 + offset_y + res * 0.5,
      res,
      device=device,
      dtype=torch.float32,
    )
    grid_x, grid_y = torch.meshgrid(x, y, indexing="xy")

    num_rays = grid_x.numel()
    local_offsets = torch.zeros((num_rays, 3), device=device, dtype=torch.float32)
    local_offsets[:, 0] = grid_x.flatten()
    local_offsets[:, 1] = grid_y.flatten()

    # All rays share the same direction for grid pattern.
    # 所有网格光线共享归一化后的统一样向
    direction = torch.tensor(self.direction, device=device, dtype=torch.float32)
    direction = direction / direction.norm()
    local_directions = direction.unsqueeze(0).expand(num_rays, 3).clone()

    return local_offsets, local_directions


@dataclass
class PinholeCameraPatternCfg:
  """Pinhole camera pattern - rays diverging from origin like a camera.

  针孔透视相机光线发射模式：
  所有光线从单点光学中心发散射出，覆盖由垂直视场角 (fovy) 和宽高比确定的棱锥视锥体。
  精准对应真实世界的 VL53L8CX 8x8 多区 ToF 测距雷达或固态 LiDAR。
  """

  width: int = 16
  """Image width / horizontal rays. / 水平光线阵列分辨率（列数）。"""

  height: int = 12
  """Image height / vertical rays. / 垂直光线阵列分辨率（行数）。"""

  fovy: float = 45.0
  """Vertical field of view in degrees (matches MuJoCo convention). / 垂直视场角 (度)。"""

  _camera_name: str | None = field(default=None, repr=False)
  """Internal: MuJoCo camera name for deferred parameter resolution. / 延迟绑定的 MuJoCo 相机名。"""

  @classmethod
  def from_mujoco_camera(cls, camera_name: str) -> PinholeCameraPatternCfg:
    """Create config that references a MuJoCo camera.

    工厂方法：直接引用 MuJoCo 模型中已配置的相机参数（分辨率、视场角与内参）。
    """
    return cls(width=0, height=0, fovy=0.0, _camera_name=camera_name)

  @classmethod
  def from_intrinsic_matrix(
    cls, intrinsic_matrix: list[float], width: int, height: int
  ) -> PinholeCameraPatternCfg:
    """Create from 3x3 intrinsic matrix [fx, 0, cx, 0, fy, cy, 0, 0, 1].

    工厂方法：根据标准 3x3 相机内参矩阵推导等效视场角：
    $$\theta_{vert} = 2 \arctan\left(\frac{H}{2 f_y}\right)$$
    """
    fy = intrinsic_matrix[4]  # fy 在扁平数组索引 4 处
    fovy = 2 * math.atan(height / (2 * fy)) * 180 / math.pi
    return cls(width=width, height=height, fovy=fovy)

  def generate_rays(
    self, mj_model: mujoco.MjModel | None, device: str
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate ray pattern based on pinhole optics.

    根据针孔成像原理计算各离散像素对应的发散视线单位矢量：
    MuJoCo 相机坐标系标准约定：-Z 为光学轴正前方，+X 为水平向右，+Y 为垂直向下。
    """
    # 解析相机几何参数 / Resolve camera parameters
    if self._camera_name is not None:
      if mj_model is None:
        raise ValueError("MuJoCo model required when using from_mujoco_camera()")
      cam_id = mj_model.camera(self._camera_name).id
      width, height = mj_model.cam_resolution[cam_id]

      sensorsize = mj_model.cam_sensorsize[cam_id]
      if sensorsize[0] > 0 and sensorsize[1] > 0:
        intrinsic = mj_model.cam_intrinsic[cam_id]
        focal = intrinsic[:2]
        h_fov_rad = 2 * math.atan(sensorsize[0] / (2 * focal[0]))
        v_fov_rad = 2 * math.atan(sensorsize[1] / (2 * focal[1]))
      else:
        v_fov_rad = math.radians(mj_model.cam_fovy[cam_id])
        aspect = width / height
        h_fov_rad = 2 * math.atan(math.tan(v_fov_rad / 2) * aspect)
    else:
      width = self.width
      height = self.height
      v_fov_rad = math.radians(self.fovy)
      aspect = width / height
      h_fov_rad = 2 * math.atan(math.tan(v_fov_rad / 2) * aspect)

    # 构造归一化成像平面坐标网格 [-1, 1] / Normalized pixel coordinates
    u = torch.linspace(-1, 1, width, device=device, dtype=torch.float32)
    v = torch.linspace(-1, 1, height, device=device, dtype=torch.float32)
    grid_u, grid_v = torch.meshgrid(u, v, indexing="xy")

    # 根据视场角计算光线方向切线分量
    # ray_x = u * tan(θ_h / 2), ray_y = v * tan(θ_v / 2), ray_z = -1
    ray_x = grid_u.flatten() * math.tan(h_fov_rad / 2)
    ray_y = grid_v.flatten() * math.tan(v_fov_rad / 2)
    ray_z = -torch.ones_like(ray_x)

    num_rays = width * height
    local_offsets = torch.zeros((num_rays, 3), device=device)
    local_directions = torch.stack([ray_x, ray_y, ray_z], dim=1)
    local_directions = local_directions / local_directions.norm(dim=1, keepdim=True)

    return local_offsets, local_directions


PatternCfg = GridPatternCfg | PinholeCameraPatternCfg


@dataclass
class RayCastData:
  """Raycast sensor output data.

  光线投射传感器输出结构化数据：
  数据直接映射自 GPU 显存缓冲区，在下次调用 ``sim.sense()`` 前保持有效。
  """

  distances: torch.Tensor
  """[B, N] Distance to hit point in meters. Set to max_distance or -1 on miss. / 光线测距距离 (米)。"""

  normals_w: torch.Tensor
  """[B, N, 3] Surface normal at hit point (world frame). / 击中点表面的世界坐标系法向量。"""

  hit_pos_w: torch.Tensor
  """[B, N, 3] Hit position in world frame. / 击中点世界绝对坐标 (x, y, z)。"""

  pos_w: torch.Tensor
  """[B, 3] Sensor frame position in world coordinates. / 传感器基准参考系的世界绝对坐标。"""

  quat_w: torch.Tensor
  """[B, 4] Sensor frame orientation quaternion (w, x, y, z). / 传感器基准参考系的世界姿态四元数。"""


@dataclass
class RayCastSensorCfg(SensorCfg):
  """Raycast sensor configuration.

  光线投射测距传感器超参数配置：
  支持配置附着目标、光线排布模式、对齐策略、测距量程与碰撞几何体分组过滤。
  """

  @dataclass
  class VizCfg:
    """Visualization settings for debug rendering. / 调试可视化渲染设置。"""

    hit_color: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.8)
    """RGBA color for rays that hit a surface. / 击中光线 RGBA 颜色（绿色）。"""

    miss_color: tuple[float, float, float, float] = (1.0, 0.0, 0.4, 0.4)
    """RGBA color for rays that miss. / 未击中光线 RGBA 颜色（红色）。"""

    hit_sphere_color: tuple[float, float, float, float] = (0.0, 1.0, 1.0, 1.0)
    """RGBA color for spheres drawn at hit points. / 击中点标示球 RGBA 颜色（青色）。"""

    hit_sphere_radius: float = 0.5
    """Radius multiplier of meansize for hit spheres. / 击中点球体半径缩放系数。"""

    show_rays: bool = False
    """Whether to draw ray arrows. / 是否绘制光线箭头连线。"""

    show_normals: bool = False
    """Whether to draw surface normals at hit points. / 是否在击中点绘制法向量箭头。"""

    normal_color: tuple[float, float, float, float] = (1.0, 1.0, 0.0, 1.0)
    """RGBA color for surface normal arrows. / 法向量箭头 RGBA 颜色（黄色）。"""

    normal_length: float = 5.0
    """Length multiplier of meansize for surface normal arrows. / 法向量箭头长度缩放系数。"""

  frame: ObjRef
  """Body or site to attach rays to. / 光线传感器挂载的几何实体引用。"""

  pattern: PatternCfg = field(default_factory=GridPatternCfg)
  """Ray pattern configuration (GridPatternCfg or PinholeCameraPatternCfg). / 光线排布模式。"""

  ray_alignment: RayAlignment = "base"
  """How rays align with the frame. / 光线方向对齐策略：
  - "base": 随挂载实体全向旋转（默认）；
  - "yaw": 仅跟随航向角，俯仰与横滚清零（适合地面扫描）；
  - "world": 锁定世界重力坐标系。
  """

  max_distance: float = 10.0
  """Maximum ray distance in meters. / 最大有效测距量程 (米)。"""

  exclude_parent_body: bool = True
  """Exclude parent body from ray intersection tests. / 是否自动排除自身所附着的父刚体碰撞。"""

  include_geom_groups: tuple[int, ...] | None = (0, 1, 2)
  """Geom groups (0-5) to include in raycasting. / 参与光线求交的几何体分组掩码集合。"""

  debug_vis: bool = False
  """Enable debug visualization. / 是否开启调试可视化渲染。"""

  update_period: float = 0.0
  """Raycast refresh period in seconds.

  光线投射更新周期 (秒)：
  若 <= 0 则每物理步更新；若 > 0 则按固定周期抽样并保持输出。
  """

  viz: VizCfg = field(default_factory=VizCfg)
  """Visualization settings. / 渲染细节配置。"""

  def build(self) -> RayCastSensor:
    """Build sensor runtime instance. / 构建光线传感器运行时实例。"""
    return RayCastSensor(self)


class RayCastSensor(Sensor[RayCastData]):
  """Raycast sensor for terrain and obstacle detection.

  基于 GPU BVH 加速的光线投射测距传感器：
  与 ``SensorContext`` 深度融合，在每步仿真前通过 ``prepare_rays()`` 变换光线至世界系，
  由 ``raycast_kernel()`` 触发 Warp 并行求交核函数，
  随后在 ``postprocess_rays()`` 中计算碰撞点坐标与表面法向量。
  """

  requires_sensor_context = True

  def __init__(self, cfg: RayCastSensorCfg) -> None:
    """Initialize RayCastSensor. / 初始化光线投射传感器。"""
    super().__init__()
    self.cfg = cfg
    self._data: mjwarp.Data | None = None
    self._model: mjwarp.Model | None = None
    self._mj_model: mujoco.MjModel | None = None
    self._device: str | None = None
    self._wp_device: wp.context.Device | None = None

    self._frame_body_id: int | None = None
    self._frame_site_id: int | None = None
    self._frame_geom_id: int | None = None
    self._frame_type: Literal["body", "site", "geom"] = "body"

    self._local_offsets: torch.Tensor | None = None
    self._local_directions: torch.Tensor | None = None
    self._num_rays: int = 0

    self._ray_pnt: wp.array | None = None
    self._ray_vec: wp.array | None = None
    self._ray_dist: wp.array | None = None
    self._ray_geomid: wp.array | None = None
    self._ray_normal: wp.array | None = None
    self._ray_bodyexclude: wp.array | None = None
    self._geomgroup = vec6(-1, -1, -1, -1, -1, -1)

    self._distances: torch.Tensor | None = None
    self._normals_w: torch.Tensor | None = None
    self._hit_pos_w: torch.Tensor | None = None
    self._pos_w: torch.Tensor | None = None
    self._quat_w: torch.Tensor | None = None

    self._cached_world_origins: torch.Tensor | None = None
    self._cached_world_rays: torch.Tensor | None = None
    self._cached_frame_pos: torch.Tensor | None = None
    self._cached_frame_mat: torch.Tensor | None = None

    self._elapsed_since_update_s: float = 0.0
    self._has_valid_scan: bool = False
    self._did_raycast_this_sense: bool = False

    self._ctx: SensorContext | None = None

  def edit_spec(
    self,
    scene_spec: mujoco.MjSpec,
    entities: dict[str, Entity],
  ) -> None:
    """No structural XML edits required for raycast sensors. / 光线传感器无需修改 XML。"""
    del scene_spec, entities

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    """Initialize sensor buffers, allocate Warp arrays, and compile ray patterns.

    编译后初始化：查询挂载实体 ID，生成局部光线模式，分配 GPU Warp 数组与 PyTorch 输出张量。
    """
    self._data = data
    self._model = model
    self._mj_model = mj_model
    self._device = device
    self._wp_device = wp.get_device(device)
    num_envs = data.nworld

    frame = self.cfg.frame
    frame_name = frame.prefixed_name()

    # 解析挂载实体的类型与 ID / Resolve frame IDs
    if frame.type == "body":
      self._frame_body_id = mj_model.body(frame_name).id
      self._frame_type = "body"
    elif frame.type == "site":
      self._frame_site_id = mj_model.site(frame_name).id
      self._frame_body_id = int(mj_model.site_bodyid[self._frame_site_id])
      self._frame_type = "site"
    elif frame.type == "geom":
      self._frame_geom_id = mj_model.geom(frame_name).id
      self._frame_body_id = int(mj_model.geom_bodyid[self._frame_geom_id])
      self._frame_type = "geom"
    else:
      raise ValueError(
        f"RayCastSensor frame must be 'body', 'site', or 'geom', got '{frame.type}'"
      )

    # 生成局部光线网格 / Generate ray pattern
    pattern = self.cfg.pattern
    self._local_offsets, self._local_directions = pattern.generate_rays(
      mj_model, device
    )
    self._num_rays = self._local_offsets.shape[0]

    # 分配 Warp GPU 端光线求交输入输出数组 / Allocate Warp arrays
    self._ray_pnt = wp.zeros((num_envs, self._num_rays), dtype=wp.vec3, device=device)
    self._ray_vec = wp.zeros((num_envs, self._num_rays), dtype=wp.vec3, device=device)
    self._ray_dist = wp.zeros((num_envs, self._num_rays), dtype=float, device=device)
    self._ray_geomid = wp.zeros((num_envs, self._num_rays), dtype=int, device=device)
    self._ray_normal = wp.zeros(
      (num_envs, self._num_rays), dtype=wp.vec3, device=device
    )

    body_exclude = (
      self._frame_body_id
      if self.cfg.exclude_parent_body and self._frame_body_id is not None
      else -1
    )
    self._ray_bodyexclude = wp.full(
      (self._num_rays,),
      body_exclude,
      dtype=int,  # pyright: ignore[reportArgumentType]
      device=device,
    )

    # 转换几何体分组为 vec6 掩码 / Convert geom groups to vec6
    if self.cfg.include_geom_groups is not None:
      groups = [0, 0, 0, 0, 0, 0]
      for g in self.cfg.include_geom_groups:
        if 0 <= g <= 5:
          groups[g] = -1
      self._geomgroup = vec6(*groups)
    else:
      self._geomgroup = vec6(-1, -1, -1, -1, -1, -1)

    # 预分配 PyTorch 输出张量 / Pre-allocate output tensors
    self._distances = torch.zeros(num_envs, self._num_rays, device=device)
    self._normals_w = torch.zeros(num_envs, self._num_rays, 3, device=device)
    self._hit_pos_w = torch.zeros(num_envs, self._num_rays, 3, device=device)
    self._pos_w = torch.zeros(num_envs, 3, device=device)
    self._quat_w = torch.zeros(num_envs, 4, device=device)

    self._elapsed_since_update_s = 0.0
    self._has_valid_scan = False
    self._did_raycast_this_sense = False

  def set_context(self, ctx: SensorContext) -> None:
    """Wire this sensor to a SensorContext for BVH-accelerated raycasting.

    绑定 SensorContext，赋予传感器访问 BVH 动态加速结构的能力。
    """
    self._ctx = ctx

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Reset sensor timing and trigger fresh scan. / 重置计时器并标记无效扫描。"""
    super().reset(env_ids)
    self._elapsed_since_update_s = 0.0
    self._has_valid_scan = False
    self._did_raycast_this_sense = False

  def _compute_data(self) -> RayCastData:
    """Package current raycast outputs into structured RayCastData dataclass.

    将当前光线投射输出张量打包为 ``RayCastData`` 数据结构。
    """
    if self._ctx is None:
      raise RuntimeError(
        "RayCastSensor requires a SensorContext. "
        "Ensure the sensor is part of a scene with "
        "sim.sense() calls."
      )
    assert self._distances is not None and self._normals_w is not None
    assert self._hit_pos_w is not None
    assert self._pos_w is not None and self._quat_w is not None
    return RayCastData(
      distances=self._distances,
      normals_w=self._normals_w,
      hit_pos_w=self._hit_pos_w,
      pos_w=self._pos_w,
      quat_w=self._quat_w,
    )

  @property
  def num_rays(self) -> int:
    """Total number of rays in the pattern. / 光线总条数。"""
    return self._num_rays

  def debug_vis(self, visualizer: DebugVisualizer) -> None:
    """Render ray arrows, hit points, and surface normals in the viewer.

    在可视化窗口中绘制光线箭头、击中点微球以及表面法向量。
    """
    if not self.cfg.debug_vis:
      return
    assert self._data is not None
    assert self._local_offsets is not None
    assert self._local_directions is not None

    data = self.data
    env_indices = list(visualizer.get_env_indices(data.distances.shape[0]))
    if not env_indices:
      return

    # 提取选定环境的位姿张量 / Extract frame poses
    if self._frame_type == "body":
      frame_pos = self._data.xpos[env_indices, self._frame_body_id]
      frame_mat = self._data.xmat[env_indices, self._frame_body_id]
    elif self._frame_type == "site":
      frame_pos = self._data.site_xpos[env_indices, self._frame_site_id]
      frame_mat = self._data.site_xmat[env_indices, self._frame_site_id]
    else:  # geom
      frame_pos = self._data.geom_xpos[env_indices, self._frame_geom_id]
      frame_mat = self._data.geom_xmat[env_indices, self._frame_geom_id]

    rot_mats = self._compute_alignment_rotation(frame_mat.view(-1, 3, 3)).cpu().numpy()
    origins = frame_pos.cpu().numpy()
    offsets = self._local_offsets.cpu().numpy()
    directions = self._local_directions.cpu().numpy()
    hit_positions = data.hit_pos_w[env_indices].cpu().numpy()
    distances = data.distances[env_indices].cpu().numpy()
    normals = data.normals_w[env_indices].cpu().numpy()

    meansize = visualizer.meansize
    ray_width = 0.1 * meansize
    sphere_radius = self.cfg.viz.hit_sphere_radius * meansize
    normal_length = self.cfg.viz.normal_length * meansize
    normal_width = 0.1 * meansize
    miss_extent = min(0.5, self.cfg.max_distance * 0.05)
    name = self.cfg.name

    for k in range(len(env_indices)):
      rot = rot_mats[k]

      for i in range(self._num_rays):
        origin = origins[k] + rot @ offsets[i]
        hit = distances[k, i] >= 0

        if hit:
          end = hit_positions[k, i]
          color = self.cfg.viz.hit_color
        else:
          end = origin + rot @ directions[i] * miss_extent
          color = self.cfg.viz.miss_color

        if self.cfg.viz.show_rays:
          visualizer.add_arrow(
            start=origin,
            end=end,
            color=color,
            width=ray_width,
            label=f"{name}_ray_{i}",
          )

        if hit:
          visualizer.add_sphere(
            center=end,
            radius=sphere_radius,
            color=self.cfg.viz.hit_sphere_color,
            label=f"{name}_hit_{i}",
          )
          if self.cfg.viz.show_normals:
            normal_end = end + normals[k, i] * normal_length
            visualizer.add_arrow(
              start=end,
              end=normal_end,
              color=self.cfg.viz.normal_color,
              width=normal_width,
              label=f"{name}_normal_{i}",
            )

  # Private methods. / 内部私有射线变换与求交内核调度

  def prepare_rays(self) -> None:
    """PRE-GRAPH: Transform local rays to world frame.

    图前准备阶段（运行在 PyTorch 端）：
    提取挂载实体当前位置与旋转矩阵，根据对齐策略计算世界系光线起点与方向，
    并复制到 Warp 显存数组 ``_ray_pnt`` 与 ``_ray_vec`` 中。
    """
    assert self._data is not None and self._model is not None
    assert self._local_offsets is not None and self._local_directions is not None

    if self._frame_type == "body":
      frame_pos = self._data.xpos[:, self._frame_body_id]
      frame_mat = self._data.xmat[:, self._frame_body_id].view(-1, 3, 3)
    elif self._frame_type == "site":
      frame_pos = self._data.site_xpos[:, self._frame_site_id]
      frame_mat = self._data.site_xmat[:, self._frame_site_id].view(-1, 3, 3)
    else:  # geom
      frame_pos = self._data.geom_xpos[:, self._frame_geom_id]
      frame_mat = self._data.geom_xmat[:, self._frame_geom_id].view(-1, 3, 3)

    num_envs = frame_pos.shape[0]
    rot_mat = self._compute_alignment_rotation(frame_mat)

    # 世界坐标系光线起点与方向计算
    world_offsets = torch.einsum("bij,nj->bni", rot_mat, self._local_offsets)
    world_origins = frame_pos.unsqueeze(1) + world_offsets
    world_rays = torch.einsum("bij,nj->bni", rot_mat, self._local_directions)

    assert self._ray_pnt is not None and self._ray_vec is not None
    pnt_torch = wp.to_torch(self._ray_pnt).view(num_envs, self._num_rays, 3)
    vec_torch = wp.to_torch(self._ray_vec).view(num_envs, self._num_rays, 3)
    pnt_torch.copy_(world_origins)
    vec_torch.copy_(world_rays)

    # 缓存用于 postprocess_rays()
    self._cached_world_origins = world_origins
    self._cached_world_rays = world_rays
    self._cached_frame_pos = frame_pos
    self._cached_frame_mat = frame_mat

  def raycast_kernel(self, rc: mjwarp.RenderContext, dt: float | None = None) -> None:
    """IN-GRAPH: Execute BVH-accelerated raycast kernel.

    图内执行阶段：调用 Warp BVH 加速求交内核 ``rays(...)``。
    """
    self._did_raycast_this_sense = False

    period = self.cfg.update_period
    if period > 0.0 and self._has_valid_scan:
      if dt is None:
        return
      self._elapsed_since_update_s += dt
      if self._elapsed_since_update_s + 1e-9 < period:
        return
      self._elapsed_since_update_s %= period

    rays(
      m=self._model.struct,  # type: ignore[attr-defined]
      d=self._data.struct,  # type: ignore[attr-defined]
      pnt=self._ray_pnt,
      vec=self._ray_vec,
      geomgroup=self._geomgroup,  # pyright: ignore[reportArgumentType]
      flg_static=True,
      bodyexclude=self._ray_bodyexclude,
      dist=self._ray_dist,
      geomid=self._ray_geomid,
      normal=self._ray_normal,
      rc=rc,
    )
    self._did_raycast_this_sense = True
    self._has_valid_scan = True

  def postprocess_rays(self) -> None:
    """POST-GRAPH: Convert Warp outputs to PyTorch, compute hit positions.

    图后收尾阶段：
    将求交距离转换回 PyTorch，执行截断限制，计算击中点绝对世界坐标 ``hit_pos_w`` 与法向量。
    """
    # CUDA graph replay runs Warp kernels without replaying the Python flag
    # assignment. Only periodic sensors can skip a scan after reset.
    if self.cfg.update_period > 0 and not self._did_raycast_this_sense:
      return
    self._invalidate_cache()

    assert self._cached_world_origins is not None
    assert self._cached_world_rays is not None
    assert self._cached_frame_pos is not None
    assert self._cached_frame_mat is not None

    num_envs = self._cached_frame_pos.shape[0]

    assert self._ray_dist is not None and self._ray_normal is not None
    self._distances = wp.to_torch(self._ray_dist)
    self._normals_w = wp.to_torch(self._ray_normal).view(num_envs, self._num_rays, 3)

    # 距离限幅：超出量程或未击中者赋值为 max_distance
    max_dist = self.cfg.max_distance
    missed = (self._distances < 0) | (self._distances > max_dist)
    self._distances.masked_fill_(missed, max_dist)
    self._hit_pos_w = torch.addcmul(
      self._cached_world_origins, self._cached_world_rays, self._distances[..., None]
    )
    self._normals_w.masked_fill_(missed[..., None], 0.0)

    self._pos_w = self._cached_frame_pos.clone()
    self._quat_w = quat_from_matrix(self._cached_frame_mat)

  def _compute_alignment_rotation(self, frame_mat: torch.Tensor) -> torch.Tensor:
    """Compute rotation matrix based on ray_alignment setting.

    根据指定的对齐方式选择光线姿态旋转矩阵。
    """
    if self.cfg.ray_alignment == "base":
      return frame_mat
    elif self.cfg.ray_alignment == "yaw":
      return self._extract_yaw_rotation(frame_mat)
    elif self.cfg.ray_alignment == "world":
      num_envs = frame_mat.shape[0]
      return (
        torch.eye(3, device=frame_mat.device, dtype=frame_mat.dtype)
        .unsqueeze(0)
        .expand(num_envs, -1, -1)
      )
    else:
      raise ValueError(f"Unknown ray_alignment: {self.cfg.ray_alignment}")

  def _extract_yaw_rotation(self, rot_mat: torch.Tensor) -> torch.Tensor:
    """Extract yaw-only rotation matrix (rotation around Z axis).

    从完整 3D 旋转矩阵中仅提取绕 Z 轴的航向角旋转矩阵 (Yaw-only)：
    特殊处理俯仰角接近 $\pm 90^\circ$ 时的万向节死锁奇异点。
    """
    batch_size = rot_mat.shape[0]
    device = rot_mat.device
    dtype = rot_mat.dtype

    # 将局部 X 轴投影至水平 XY 平面
    x_axis = rot_mat[:, :, 0]
    x_proj = x_axis.clone()
    x_proj[:, 2] = 0
    x_norm = x_proj.norm(dim=1)

    threshold = 0.1
    singular = x_norm < threshold

    # 奇异工况下退化回退至 Y 轴投影并顺时针旋转 90 度
    if singular.any():
      y_axis = rot_mat[:, :, 1]
      y_proj = y_axis.clone()
      y_proj[:, 2] = 0
      y_norm = y_proj.norm(dim=1).clamp(min=1e-6)
      y_proj = y_proj / y_norm.unsqueeze(-1)
      x_from_y = torch.zeros_like(y_proj)
      x_from_y[:, 0] = y_proj[:, 1]
      x_from_y[:, 1] = -y_proj[:, 0]
      x_proj[singular] = x_from_y[singular]
      x_norm[singular] = 1.0

    x_norm = x_norm.clamp(min=1e-6)
    x_proj = x_proj / x_norm.unsqueeze(-1)

    # 构造纯航向旋转矩阵
    yaw_mat = torch.zeros((batch_size, 3, 3), device=device, dtype=dtype)
    yaw_mat[:, 0, 0] = x_proj[:, 0]
    yaw_mat[:, 1, 0] = x_proj[:, 1]
    yaw_mat[:, 0, 1] = -x_proj[:, 1]
    yaw_mat[:, 1, 1] = x_proj[:, 0]
    yaw_mat[:, 2, 2] = 1
    return yaw_mat
