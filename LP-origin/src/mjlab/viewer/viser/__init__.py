"""Viser web-based viewer implementation.

基于 Viser 的 Web 端三维交互查看器实现包 (Viser Viewer)
--------------------------------------------------------
提供跨平台、零依赖本地桌面 GUI 的浏览器端 WebGL 仿真渲染与调试查看器：
1. `ViserPlayViewer`: 基于 Web 浏览器的高清三维查看器，支持多标签页控制与流式渲染
2. `ViserMujocoScene`: MuJoCo 几何体与网格在 Viser 场景图中的状态更新与句柄管理
3. `ViserTermPlotter`: 基于 uPlot 的浏览器实时平滑奖励/指标曲线绘制器
4. `ViserCameraViewer`: 机器人车载相机 RGB/深度图与三维视锥 (Frustum) 同步显示
5. `conversions`: MuJoCo 基础几何体与贴图网格向 Trimesh / GLB 格式的高效装配转换
"""

from mjlab.viewer.viser.conversions import (
  create_primitive_mesh as create_primitive_mesh,
)
from mjlab.viewer.viser.conversions import (
  create_site_mesh as create_site_mesh,
)
from mjlab.viewer.viser.conversions import get_body_name as get_body_name
from mjlab.viewer.viser.conversions import (
  get_geom_texture_id as get_geom_texture_id,
)
from mjlab.viewer.viser.conversions import get_site_name as get_site_name
from mjlab.viewer.viser.conversions import (
  group_geoms_by_visual_compat as group_geoms_by_visual_compat,
)
from mjlab.viewer.viser.conversions import is_fixed_body as is_fixed_body
from mjlab.viewer.viser.conversions import merge_geoms as merge_geoms
from mjlab.viewer.viser.conversions import merge_sites as merge_sites
from mjlab.viewer.viser.conversions import (
  mujoco_mesh_to_trimesh as mujoco_mesh_to_trimesh,
)
from mjlab.viewer.viser.conversions import (
  rotation_matrix_from_vectors as rotation_matrix_from_vectors,
)
from mjlab.viewer.viser.conversions import (
  rotation_quat_from_vectors as rotation_quat_from_vectors,
)
from mjlab.viewer.viser.scene import ViserMujocoScene as ViserMujocoScene
from mjlab.viewer.viser.term_plotter import ViserTermPlotter as ViserTermPlotter
from mjlab.viewer.viser.viewer import ViserPlayViewer as ViserPlayViewer
