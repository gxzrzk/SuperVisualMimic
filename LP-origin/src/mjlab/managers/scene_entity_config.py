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

"""Configuration for scene entities used by manager terms.

管理器子项所使用的场景实体检索与切片配置模块。
提供高度灵活的名称/正则表达式/ID 索引解析机制，支持关节 (joints)、刚体 (bodies)、
几何体 (geoms)、标记点 (sites)、执行器 (actuators)、肌腱 (tendons)、相机 (cameras)、
光源 (lights) 与材质 (materials) 的动态绑定，并在全部选取时自动优化为零拷贝的 `slice(None)`。
"""

from dataclasses import dataclass, field
from typing import NamedTuple

from mjlab.entity import Entity
from mjlab.scene import Scene


class _FieldConfig(NamedTuple):
  """Configuration for a resolvable entity field.

  可解析实体字段的元数据配置结构体。
  记录属性名、ID 名、查找方法名、总数量属性及类型显示标签。
  """

  names_attr: str
  ids_attr: str
  find_method: str
  num_attr: str
  kind_label: str


# Registry of all entity component field mappings
# 实体各组件字段映射注册表
_FIELD_CONFIGS = [
  _FieldConfig("joint_names", "joint_ids", "find_joints", "num_joints", "joint"),
  _FieldConfig("body_names", "body_ids", "find_bodies", "num_bodies", "body"),
  _FieldConfig("geom_names", "geom_ids", "find_geoms", "num_geoms", "geom"),
  _FieldConfig("site_names", "site_ids", "find_sites", "num_sites", "site"),
  _FieldConfig(
    "actuator_names", "actuator_ids", "find_actuators", "num_actuators", "actuator"
  ),
  _FieldConfig("tendon_names", "tendon_ids", "find_tendons", "num_tendons", "tendon"),
  _FieldConfig(
    "camera_names",
    "camera_ids",
    "find_cameras",
    "num_cameras",
    "camera",
  ),
  _FieldConfig(
    "light_names",
    "light_ids",
    "find_lights",
    "num_lights",
    "light",
  ),
  _FieldConfig(
    "material_names",
    "material_ids",
    "find_materials",
    "num_materials",
    "material",
  ),
]


@dataclass
class SceneEntityCfg:
  """Configuration for a scene entity that is used by the manager's term.

  场景实体组件子集配置类。
  用于在观测 (observation)、奖励 (reward) 或重置事件中指定所作用的实体及其子部件。
  支持按名称（或正则）或按显式索引 ID 进行指定。
  在调用 `resolve(scene)` 解析时，会自动进行双向一致性校验，并在选中全部部件时
  自动降级优化为 Python `slice(None)`，从而在后续 PyTorch 张量切片中实现完全零拷贝。
  """

  name: str
  """The name of the entity in the scene. / 场景中目标实体的唯一注册名称。"""

  joint_names: str | tuple[str, ...] | None = None
  """Names of joints to include. Can be a single string or tuple. / 需包含的关节名称或元组。"""

  joint_ids: list[int] | slice = field(default_factory=lambda: slice(None))
  """IDs of joints to include. Can be a list or slice. / 关节索引列表或切片。"""

  body_names: str | tuple[str, ...] | None = None
  """Names of bodies to include. Can be a single string or tuple. / 需包含的刚体名称或元组。"""

  body_ids: list[int] | slice = field(default_factory=lambda: slice(None))
  """IDs of bodies to include. Can be a list or slice. / 刚体索引列表或切片。"""

  geom_names: str | tuple[str, ...] | None = None
  """Names of geometries to include. Can be a single string or tuple. / 需包含的几何体名称或元组。"""

  geom_ids: list[int] | slice = field(default_factory=lambda: slice(None))
  """IDs of geometries to include. Can be a list or slice. / 几何体索引列表或切片。"""

  site_names: str | tuple[str, ...] | None = None
  """Names of sites to include. Can be a single string or tuple. / 需包含的标记点 (Site) 名称或元组。"""

  site_ids: list[int] | slice = field(default_factory=lambda: slice(None))
  """IDs of sites to include. Can be a list or slice. / 标记点索引列表或切片。"""

  actuator_names: str | list[str] | None = None
  """Names of actuators to include. Can be a single string or list. / 需包含的执行器名称或列表。"""

  actuator_ids: list[int] | slice = field(default_factory=lambda: slice(None))
  """IDs of actuators to include. Can be a list or slice. / 执行器索引列表或切片。"""

  tendon_names: str | tuple[str, ...] | None = None
  """Names of tendons to include. Can be a single string or tuple. / 需包含的肌腱 (Tendon) 名称或元组。"""

  tendon_ids: list[int] | slice = field(default_factory=lambda: slice(None))
  """IDs of tendons to include. Can be a list or slice. / 肌腱索引列表或切片。"""

  camera_names: str | tuple[str, ...] | None = None
  """Names of cameras to include. Can be a single string or tuple. / 需包含的相机名称或元组。"""

  camera_ids: list[int] | slice = field(default_factory=lambda: slice(None))
  """IDs of cameras to include. Can be a list or slice. / 相机索引列表或切片。"""

  light_names: str | tuple[str, ...] | None = None
  """Names of lights to include. Can be a single string or tuple. / 需包含的光源名称或元组。"""

  light_ids: list[int] | slice = field(default_factory=lambda: slice(None))
  """IDs of lights to include. Can be a list or slice. / 光源索引列表或切片。"""

  material_names: str | tuple[str, ...] | None = None
  """Names of materials to include. Can be a single string or tuple. / 需包含的材质名称或元组。"""

  material_ids: list[int] | slice = field(default_factory=lambda: slice(None))
  """IDs of materials to include. Can be a list or slice. / 材质索引列表或切片。"""

  preserve_order: bool = False
  """If True, maintains the order of components as specified in names list.
  若为 True，严格保持在 names 列表中指定的顺序；若为 False 则按实体默认拓扑顺序排序。
  """

  def resolve(self, scene: Scene) -> None:
    """Resolve names and IDs for all configured fields.

    解析并绑定配置中所有字段的名称与索引 ID。
    确保各组件类型在名称与 ID 之间保持双向一致性，处理以下三种情况：
    1. 同时提供了 names 与 ids：校验两者是否完全一致，若冲突则抛出异常；
    2. 仅提供了 names：通过实体 find_* 方法查询计算对应 ids（若全选则优化为 slice(None)）；
    3. 仅提供了 ids：反向检索并填充对应的 names 列表。

    Args:
      scene: The scene containing the entity to resolve against. / 包含目标实体的场景实例。

    Raises:
      ValueError: If provided names and IDs are inconsistent. / 若名称与索引不匹配。
      KeyError: If the entity name is not found in the scene. / 若场景中不存在该实体。
    """
    entity = scene[self.name]

    for config in _FIELD_CONFIGS:
      self._resolve_field(entity, config)

  def _resolve_field(self, entity: Entity, config: _FieldConfig) -> None:
    """Resolve a single field's names and IDs.

    解析单个组件字段（如关节或刚体）的名称与索引映射。

    Args:
      entity: The entity to resolve against. / 目标实体对象。
      config: Field configuration specifying attribute names and methods. / 字段元数据配置。
    """
    names = getattr(self, config.names_attr)
    ids = getattr(self, config.ids_attr)

    # Early return if nothing to resolve / 若既无指定名称且 ID 为默认全局切片则无需解析
    if names is None and not isinstance(ids, list):
      return

    # Get entity metadata / 从实体中获取该组件的全量元数据与查找方法
    entity_all_names = getattr(entity, config.names_attr)
    entity_count = getattr(entity, config.num_attr)
    find_method = getattr(entity, config.find_method)

    # Normalize single values to lists for uniform processing / 规整单值或标量为列表
    names = self._normalize_to_list(names)
    if names is not None:
      setattr(self, config.names_attr, names)

    if isinstance(ids, (int, list)):
      ids = self._normalize_to_list(ids)
      setattr(self, config.ids_attr, ids)

    # Handle three resolution cases / 处理三种解析分支
    if names is not None and isinstance(ids, list):
      self._validate_consistency(
        names, ids, entity_all_names, find_method, config.kind_label
      )
    elif names is not None:
      self._resolve_names_to_ids(
        names, entity_all_names, entity_count, find_method, config.ids_attr
      )
    elif isinstance(ids, list):
      self._resolve_ids_to_names(ids, entity_all_names, config.names_attr)

  def _normalize_to_list(self, value: str | int | list | None) -> list | None:
    """Convert single values to lists for uniform processing.

    将单个字符串或整数转换为列表，便于统一批量处理。
    """
    if value is None:
      return None
    if isinstance(value, (str, int)):
      return [value]
    return value

  def _validate_consistency(
    self,
    names: list[str],
    ids: list[int],
    entity_all_names: list[str],
    find_method,
    kind_label: str,
  ) -> None:
    """Validate that provided names and IDs are consistent.

    校验给定的 names 列表与 ids 索引列表是否指向完全相同的实体组件集合。

    Raises:
      ValueError: If names and IDs don't match. / 若名称检索出的 ID 与传入 ID 不一致。
    """
    found_ids, _ = find_method(names, preserve_order=self.preserve_order)
    computed_names = [entity_all_names[i] for i in ids]

    if found_ids != ids or computed_names != names:
      raise ValueError(
        f"Inconsistent {kind_label} names and indices. "
        f"Names {names} resolved to indices {found_ids}, "
        f"but indices {ids} (mapping to names {computed_names}) were provided."
      )

  def _resolve_names_to_ids(
    self,
    names: list[str],
    entity_all_names: list[str],
    entity_count: int,
    find_method,
    ids_attr: str,
  ) -> None:
    """Resolve names to IDs, optimizing to slice(None) when all are selected.

    将名称列表解析为对应索引列表；若选中了实体的所有组件且保持原序，
    则自动优化为 `slice(None)`，从而在后续张量索引时避免高级索引内存拷贝开销。
    """
    found_ids, _ = find_method(names, preserve_order=self.preserve_order)

    # Optimize to slice(None) if all components are selected in order.
    # 若顺序全选所有组件，则优化为切片 slice(None)
    if len(found_ids) == entity_count and names == entity_all_names:
      setattr(self, ids_attr, slice(None))
    else:
      setattr(self, ids_attr, found_ids)

  def _resolve_ids_to_names(
    self, ids: list[int], entity_all_names: list[str], names_attr: str
  ) -> None:
    """Resolve IDs to their corresponding names.

    将显式索引 ID 列表反向映射并填充对应的组件名称列表。
    """
    resolved_names = [entity_all_names[i] for i in ids]
    setattr(self, names_attr, resolved_names)
