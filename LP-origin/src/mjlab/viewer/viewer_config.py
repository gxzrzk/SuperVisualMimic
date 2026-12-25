"""Viewer and camera configuration data classes.

可视化交互查看器与相机视角配置模块 (Viewer Config)
--------------------------------------------------
定义仿真可视化视窗的相机机位、渲染特效及关注环境索引：
- `lookat`: 相机视线聚焦点坐标 $(x, y, z)$
- `distance`: 相机离视心目标距离 (m)
- `elevation` / `azimuth`: 俯仰角与方位角 (度)
- `OriginType`: 跟踪原点类型 (AUTO 自动追踪/WORLD 世界静止/ASSET_ROOT 跟踪根基座/ASSET_BODY 跟踪特定刚体)
- `height` / `width`: 渲染分辨率宽高
- `enable_shadows` / `enable_reflections`: 阴影与镜面反射光照特效开关
"""

import enum
from dataclasses import dataclass


@dataclass
class ViewerConfig:
  """Configuration for viewer cameras and rendering parameters.

  查看器相机与渲染通用配置。
  """

  lookat: tuple[float, float, float] = (0.0, 0.0, 0.0)
  """视线注视点三维坐标。"""
  distance: float = 5.0
  """相机与注视点的距离。"""
  fovy: float | None = None
  """垂直视场角 FOV。"""
  elevation: float = -45.0
  """相机俯仰角 (度)。"""
  azimuth: float = 90.0
  """相机方位角 (度)。"""

  class OriginType(enum.Enum):
    """The frame in which the camera position and target are defined.

    相机目标跟踪参考系类型。
    """

    AUTO = enum.auto()
    """Track the first non-fixed body, or fall back to a free camera. 自动跟随首个非固定刚体。"""
    WORLD = enum.auto()
    """Free camera at the configured lookat point. 世界固定自由相机。"""
    ASSET_ROOT = enum.auto()
    """Track the root body of the asset defined by entity_name. 跟踪指定实体的根刚体。"""
    ASSET_BODY = enum.auto()
    """Track the body defined by body_name in the asset defined by
    entity_name. 跟踪指定实体的特定部件刚体。"""

  origin_type: OriginType = OriginType.AUTO
  """跟踪基准类型。"""
  entity_name: str | None = None
  """跟踪目标实体名称。"""
  body_name: str | None = None
  """跟踪目标刚体名称。"""
  env_idx: int = 0
  """主关注环境索引（默认 0 号环境）。"""
  max_extra_envs: int = 2
  """Number of neighboring environments to render around ``env_idx``. 周围协同渲染的邻居环境数。"""
  enable_reflections: bool = True
  """是否启用材质镜面反射。"""
  enable_shadows: bool = True
  """是否启用光源投射阴影。"""
  height: int = 240
  """离屏渲染像素高度。"""
  width: int = 320
  """离屏渲染像素宽度。"""
