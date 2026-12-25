# Copyright (c) 2026, DeepMind Technologies Limited
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Scene composition and simulation setup.

场景合成与仿真环境组装模块。
负责通过 MuJoCo MjSpec 动态组合地形 (Terrain)、多实体 (Entities)、传感器 (Sensors)，
并管理多智能体/多并行环境的原点坐标分布 (env_origins)、全局初始关键帧 (Keyframes) 合并与资产打包。
"""

from __future__ import annotations

import shutil
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch

from mjlab.entity import Entity, EntityCfg
from mjlab.sensor import BuiltinSensor, Sensor, SensorCfg
from mjlab.sensor.camera_sensor import CameraSensor
from mjlab.sensor.raycast_sensor import RayCastSensor
from mjlab.sensor.sensor_context import SensorContext
from mjlab.terrains.terrain_entity import TerrainEntity, TerrainEntityCfg
from mjlab.utils.xml import fix_spec_xml, strip_buffer_textures

if TYPE_CHECKING:
  pass

# Base XML path for scene definition / 基础场景 XML 模板文件路径
_SCENE_XML = Path(__file__).parent / "scene.xml"


@dataclass(kw_only=True)
class SceneCfg:
  """Configuration for a simulation scene.

  仿真场景配置数据类。
  定义场景规模、并行环境间距、地形、实体映射字典、外接传感器以及编译前回调函数。
  """

  num_envs: int = 1
  """Number of parallel environments. / 并行仿真的环境数量。"""

  env_spacing: float = 2.0
  """Spacing between environment origins in meters. / 各并行环境原点之间的几何间距（米）。"""

  terrain: TerrainEntityCfg | None = None
  """Terrain configuration. If ``None``, no terrain is added. / 地形配置；若为 None 则使用平坦地面。"""

  entities: dict[str, EntityCfg] = field(default_factory=dict)
  """Mapping of entity names to their configurations. / 实体名称到其对应配置的映射字典。"""

  sensors: tuple[SensorCfg, ...] = field(default_factory=tuple)
  """Sensor configurations to attach to the scene. / 附加到场景中的传感器配置元组。"""

  extent: float | None = None
  """Override for ``mjModel.stat.extent``. If ``None``, MuJoCo computes it automatically.
  覆盖 ``mjModel.stat.extent`` 渲染裁剪范围；若为 None 则由 MuJoCo 依据几何包围盒自动计算。
  """

  spec_fn: Callable[[mujoco.MjSpec], None] | None = None
  """Optional callback to modify the ``MjSpec`` after entities and sensors
  have been added but before compilation.
  可选回调函数，用于在实体和传感器添加完成、模型编译前对 ``MjSpec`` 进行自定义修改。
  """


class Scene:
  """Simulation scene managing entities, sensors, and terrain.

  仿真场景管理核心类。
  基于 MuJoCo ``MjSpec`` 实现高度模块化的场景图拼接：
  1. 载入基础场景模板并在 worldbody 下挂载地形与各实体子树（带名称前缀隔离）；
  2. 合并各实体的初始状态关键帧（qpos 与 ctrl），生成统一场景级 `init_state`；
  3. 配置外接传感器及共享的渲染/光线投射感知上下文 (SensorContext)；
  4. 支持将组装后的完整场景资产与 XML 导出或打包为 ZIP 文件。
  """

  def __init__(self, scene_cfg: SceneCfg, device: str) -> None:
    """Initialize scene from configuration.

    根据场景配置初始化场景规格与组件。

    Args:
      scene_cfg: Scene configuration specification. / 场景配置规格。
      device: Compute device string (e.g., 'cuda:0', 'cpu'). / 计算设备标识字符串。
    """
    self._cfg = scene_cfg
    self._device = device
    self._entities: dict[str, Entity] = {}
    self._sensors: dict[str, Sensor] = {}
    self._terrain: TerrainEntity | None = None
    self._default_env_origins: torch.Tensor | None = None
    self._sensor_context: SensorContext | None = None

    # Load root MjSpec from template XML / 从模板 XML 载入根 MjSpec 规范
    self._spec = mujoco.MjSpec.from_file(str(_SCENE_XML))
    if self._cfg.extent is not None:
      self._spec.stat.extent = self._cfg.extent
    # Step-by-step assembly / 逐步组装场景各组件
    self._add_terrain()
    self._add_entities()
    self._add_sensors()
    # Execute user hook if provided / 执行用户注册的自定义 MjSpec 修改回调
    if self._cfg.spec_fn is not None:
      self._cfg.spec_fn(self._spec)

  def compile(self) -> mujoco.MjModel:
    """Compile the MjSpec into an immutable MjModel.

    将 MjSpec 规范编译为不可变的底层 C 结构体 MjModel。

    Returns:
      Compiled MuJoCo model instance. / 编译后的 MuJoCo 模型实例。
    """
    return self._spec.compile()

  def write(self, output_dir: Path, *, zip: bool = False) -> None:
    """Write the scene XML and mesh assets to a directory.

    将场景 XML 和关联的网格 (mesh) 资产写入指定目录或压缩归档。

    Creates ``scene.xml`` and an ``assets/`` subdirectory containing
    all mesh files referenced by the spec. When *zip* is True the
    directory is compressed into a ``.zip`` archive and the directory
    is removed. Operates on a copy of the spec to avoid mutation.

    创建 ``scene.xml`` 与 ``assets/`` 子目录，保存 spec 引用的所有网格文件。
    当 *zip* 为 True 时，将输出目录打包为 ``.zip`` 压缩归档并清理临时目录。
    该操作在 spec 副本上执行以避免破坏原始模型规范。

    Args:
      output_dir: Destination directory (created if it doesn't exist). / 目标输出路径。
      zip: If True, produce ``<output_dir>.zip`` instead of a directory. / 是否压缩为 ZIP 文件。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp = self._spec.copy()
    strip_buffer_textures(tmp)
    xml = fix_spec_xml(tmp.to_xml(), meshdir="assets")
    (output_dir / "scene.xml").write_text(xml)
    assets_dir = output_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    # Write all binary mesh assets / 写出所有二进制网格资产
    for name, data in tmp.assets.items():
      clean = name.removeprefix("assets/")
      path = assets_dir / clean
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_bytes(data)
    # Compress into zip if requested / 若指定 zip 则执行压缩并清理临时目录
    if zip:
      zip_path = output_dir.with_suffix(".zip")
      with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in sorted(output_dir.rglob("*")):
          if file.is_file():
            zf.write(file, file.relative_to(output_dir))
      shutil.rmtree(output_dir)

  def to_zip(self, path: Path) -> None:
    """Deprecated. Use ``write(output_dir, zip=True)`` instead.

    已弃用。请改用 ``write(output_dir, zip=True)``。
    """
    warnings.warn(
      "Scene.to_zip() is deprecated. Use Scene.write(path, zip=True).",
      DeprecationWarning,
      stacklevel=2,
    )
    self.write(path, zip=True)

  # Attributes.

  @property
  def spec(self) -> mujoco.MjSpec:
    """The underlying MuJoCo MjSpec instance. / 底层 MuJoCo MjSpec 规范实例。"""
    return self._spec

  @property
  def env_origins(self) -> torch.Tensor:
    """Origins of all parallel environments in world coordinates, shape (num_envs, 3).

    所有并行环境在世界坐标系下的原点坐标张量，形状为 (num_envs, 3)。
    若配置了地形，则直接复用地形生成的网格/曲面原点；否则返回默认零原点。
    """
    if self._terrain is not None:
      assert self._terrain.env_origins is not None
      return self._terrain.env_origins
    assert self._default_env_origins is not None
    return self._default_env_origins

  @property
  def env_spacing(self) -> float:
    """Spacing between parallel environment origins. / 并行环境原点间距（米）。"""
    return self._cfg.env_spacing

  @property
  def entities(self) -> dict[str, Entity]:
    """Mapping of entity names to instantiated Entity objects. / 实体名称到实体对象实例的映射字典。"""
    return self._entities

  @property
  def sensors(self) -> dict[str, Sensor]:
    """Mapping of sensor names to instantiated Sensor objects. / 传感器名称到传感器对象实例的映射字典。"""
    return self._sensors

  @property
  def terrain(self) -> TerrainEntity | None:
    """Instantiated terrain entity, or None if no terrain was configured.
    已实例化的地形实体；若未配置地形则为 None。
    """
    return self._terrain

  @property
  def num_envs(self) -> int:
    """Number of parallel environments. / 并行环境数量。"""
    return self._cfg.num_envs

  @property
  def device(self) -> str:
    """Compute device string. / 计算设备标识字符串。"""
    return self._device

  def __getitem__(self, key: str) -> Any:
    """Lookup entity or sensor by name.

    通过名称索引场景中的实体或传感器。

    Args:
      key: Name of the entity or sensor. / 实体或传感器名称。

    Returns:
      The matching Entity or Sensor object. / 匹配的 Entity 或 Sensor 实例。

    Raises:
      KeyError: If key is not found in sensors or entities. / 若未找到则抛出错误。
    """
    if key in self._sensors:
      return self._sensors[key]
    if key in self._entities:
      return self._entities[key]

    # Not found, raise helpful error / 未找到，抛出带有所有可用名称的详尽错误
    available = list(self._entities.keys()) + list(self._sensors.keys())
    raise KeyError(f"Scene element '{key}' not found. Available: {available}")

  # Methods.

  @property
  def sensor_context(self) -> SensorContext | None:
    """Shared sensing resources, or None if no cameras/raycasts.

    共享感知硬件上下文（包含 GPU 渲染器与 Warp 光线求交管线）；若无相机或光线投射传感器则为 None。
    """
    return self._sensor_context

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
  ):
    """Initialize all scene entities, sensors, and sensing contexts.

    初始化场景内所有实体、传感器以及共用感知上下文。
    在 Warp 批量仿真模型与数据张量分配完成后调用，建立切片索引与张量映射。

    Args:
      mj_model: Compiled host MuJoCo model. / 编译后的 CPU/Host 端 MjModel。
      model: Batched GPU Warp Model. / 批量 GPU Warp 仿真模型。
      data: Batched GPU Warp Data. / 批量 GPU Warp 运行时状态数据。
    """
    self._default_env_origins = torch.zeros(
      (self._cfg.num_envs, 3), device=self._device, dtype=torch.float32
    )
    # Initialize all entities / 初始化所有实体
    for ent in self._entities.values():
      ent.initialize(mj_model, model, data, self._device)
    # Initialize all sensors / 初始化所有传感器
    for sensor in self._sensors.values():
      sensor.initialize(mj_model, model, data, self._device)

    # Create SensorContext if any sensors require GPU rendering or raycasting
    # 若存在需要全局感知上下文（相机或光线传感器）的传感器，则构建 SensorContext
    ctx_sensors = [s for s in self._sensors.values() if s.requires_sensor_context]
    if ctx_sensors:
      camera_sensors = [s for s in ctx_sensors if isinstance(s, CameraSensor)]
      raycast_sensors = [s for s in ctx_sensors if isinstance(s, RayCastSensor)]
      self._sensor_context = SensorContext(
        mj_model=mj_model,
        model=model,
        data=data,
        camera_sensors=camera_sensors,
        raycast_sensors=raycast_sensors,
        device=self._device,
      )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Reset scene entities and sensors for specified environments.

    重置指定环境的实体状态与传感器历史缓存。

    Args:
      env_ids: Environment indices to reset; None or slice resets all.
               需要重置的环境索引张量或切片；None 表示全部重置。
    """
    for ent in self._entities.values():
      ent.reset(env_ids)
    for sensor in self._sensors.values():
      sensor.reset(env_ids)

  def update(self, dt: float) -> None:
    """Update internal buffers and sensors after a simulation step.

    在仿真单步推进后更新内部数据缓冲区和传感器测量值。

    Args:
      dt: Simulation step time delta in seconds. / 仿真步长时间步长（秒）。
    """
    for ent in self._entities.values():
      ent.update(dt)
    for sensor in self._sensors.values():
      sensor.update(dt)

  def write_data_to_sim(self) -> None:
    """Write entity targets and control buffers into simulation memory.

    将所有实体计算的目标控制量（如关节扭矩/目标位置）批量写入底层 Warp 仿真数据内存。
    """
    for ent in self._entities.values():
      ent.write_data_to_sim()

  # Private methods.

  def _add_entities(self) -> None:
    """Instantiate entities and attach their specs to the root scene spec.

    实例化各实体配置并将其 MjSpec 规范挂载至场景根规范中。
    同时提取并拼接各实体的初始关键帧 (qpos 与 ctrl)，生成全局场景的 'init_state' 关键帧。
    注意：为防止 spec 挂载时关键帧发生错位污染，提取后必须先从子 spec 中删除对应 keyframe。
    """
    # Collect keyframes from each entity to merge into a single scene keyframe.
    # Order matters: qpos/ctrl are concatenated in entity iteration order.
    # 收集各实体的关键帧数据并按遍历顺序拼接：
    key_qpos: list[np.ndarray] = []
    key_ctrl: list[np.ndarray] = []
    for ent_name, ent_cfg in self._cfg.entities.items():
      ent = ent_cfg.build()
      self._entities[ent_name] = ent
      # Extract keyframe before attach (must delete before attach to avoid corruption).
      # 在挂载前提取关键帧并从子 spec 中删除，防止挂载冲突
      if ent.spec.keys:
        if len(ent.spec.keys) > 1:
          warnings.warn(
            f"Entity '{ent_name}' has {len(ent.spec.keys)} keyframes; only the "
            "first one will be used.",
            stacklevel=2,
          )
        key_qpos.append(np.array(ent.spec.keys[0].qpos))
        key_ctrl.append(np.array(ent.spec.keys[0].ctrl))
        ent.spec.delete(ent.spec.keys[0])
      frame = self._spec.worldbody.add_frame()
      self._spec.attach(ent.spec, prefix=f"{ent_name}/", frame=frame)
    # Add merged keyframe to scene spec / 向场景规范添加合并后的全局初始状态关键帧
    if key_qpos:
      combined_qpos = np.concatenate(key_qpos)
      combined_ctrl = np.concatenate(key_ctrl)
      self._spec.add_key(
        name="init_state",
        qpos=combined_qpos.tolist(),
        ctrl=combined_ctrl.tolist(),
      )

  def _add_terrain(self) -> None:
    """Instantiate and attach the terrain entity if configured.

    若配置了地形，实例化 TerrainEntity 并将其挂载到根世界体上。
    """
    if self._cfg.terrain is None:
      return
    self._cfg.terrain.num_envs = self._cfg.num_envs
    self._cfg.terrain.env_spacing = self._cfg.env_spacing
    terrain = TerrainEntity(self._cfg.terrain, device=self._device)
    self._terrain = terrain
    self._entities["terrain"] = terrain
    frame = self._spec.worldbody.add_frame()
    self._spec.attach(terrain.spec, prefix="", frame=frame)

  def _add_sensors(self) -> None:
    """Build sensors from config and discover any built-in sensors already in the XML.

    从配置中构建传感器，并扫描 XML 规范中预先存在的内置 MuJoCo 传感器。
    """
    for sensor_cfg in self._cfg.sensors:
      sns = sensor_cfg.build()
      sns.edit_spec(self._spec, self._entities)
      self._sensors[sensor_cfg.name] = sns

    # Discover XML sensors not registered explicitly / 自动发现并包装 XML 中原生定义的内置传感器
    for sns in self._spec.sensors:
      if sns.name not in self._sensors:
        self._sensors[sns.name] = BuiltinSensor.from_existing(sns.name)
