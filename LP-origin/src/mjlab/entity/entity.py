"""Entity representation for robots and physical props in MuJoCo Warp simulation.

机器人与物体实体主控模块：
- ``EntityIndexing``: 实体元素到 MuJoCo 全局索引与显存地址的快速映射表；
- ``EntityCfg``: 实体初始状态 (pos, rot, velocities, joint positions)、模型规格 spec_fn 与资产修饰器；
- ``EntityArticulationInfoCfg``: 多刚体铰接信息与执行器分组配置；
- ``Entity``: 核心实体控制器，覆盖实体分类矩阵（固定底座/浮动基座、铰接/刚体、是否被驱动）、
  正则名称匹配解析、执行器构建与排序、以及向仿真物理内核的高频状态与控制读写。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch

from mjlab import actuator
from mjlab.actuator import BuiltinActuatorGroup
from mjlab.actuator.actuator import TransmissionType
from mjlab.actuator.xml_actuator import XmlActuator
from mjlab.entity.data import EntityData
from mjlab.utils import spec_config as spec_cfg
from mjlab.utils.lab_api.string import resolve_matching_names
from mjlab.utils.mujoco import dof_width, qpos_width
from mjlab.utils.spec import auto_wrap_fixed_base_mocap
from mjlab.utils.string import resolve_expr
from mjlab.utils.xml import fix_spec_xml, strip_buffer_textures


@dataclass(frozen=False)
class EntityIndexing:
  """Maps entity elements to global indices and addresses in the simulation.

  实体内部元素到仿真器全局索引与物理地址的映射表：
  缓存编译后各刚体、几何体、关节、标记点与控制通道的全局 ID 及其在 qpos / qvel 中的首地址。
  """

  # Elements. / 原生 MjSpec 元素引用元组
  bodies: tuple[mujoco.MjsBody, ...]
  joints: tuple[mujoco.MjsJoint, ...]
  geoms: tuple[mujoco.MjsGeom, ...]
  sites: tuple[mujoco.MjsSite, ...]
  tendons: tuple[mujoco.MjsTendon, ...]
  cameras: tuple[mujoco.MjsCamera, ...]
  lights: tuple[mujoco.MjsLight, ...]
  materials: tuple[mujoco.MjsMaterial, ...]
  actuators: tuple[mujoco.MjsActuator, ...] | None

  # Indices. / 全局模型数值索引张量
  body_ids: torch.Tensor
  geom_ids: torch.Tensor
  site_ids: torch.Tensor
  tendon_ids: torch.Tensor
  cam_ids: torch.Tensor
  light_ids: torch.Tensor
  mat_ids: torch.Tensor
  ctrl_ids: torch.Tensor
  joint_ids: torch.Tensor
  mocap_id: int | None

  # Addresses. / 物理变量在广义坐标/速度数组中的内存偏移地址
  joint_q_adr: torch.Tensor
  joint_v_adr: torch.Tensor
  free_joint_q_adr: torch.Tensor
  free_joint_v_adr: torch.Tensor

  @property
  def root_body_id(self) -> int:
    """Root body ID in the simulation. / 根刚体在全局模型中的编号。"""
    return self.bodies[0].id


@dataclass
class EntityCfg:
  """Configuration for building an entity.

  实体资产与初始状态配置项。
  """

  @dataclass
  class InitialStateCfg:
    """Initial pose, velocities, and joint state for the entity.

    实体出生初始位姿、初始速度与关节位形配置。
    """

    # Root position and orientation. / 根基座空间位置 (x, y, z) 与四元数姿态 (w, x, y, z)
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    # Root linear and angular velocity (only for floating base entities). / 根基座初始线速度与角速度
    lin_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ang_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Articulation (only for articulated entities). / 铰接关节初始位置与速度字典（支持正则表达式键名）
    # Set to None to use the model's existing keyframe (errors if none exists).
    joint_pos: dict[str, float] | None = field(default_factory=lambda: {".*": 0.0})
    joint_vel: dict[str, float] = field(default_factory=lambda: {".*": 0.0})

  init_state: InitialStateCfg = field(default_factory=InitialStateCfg)
  """Initial configuration upon reset. / 出生重置初始状态。"""
  spec_fn: Callable[[], mujoco.MjSpec] = field(
    default_factory=lambda: (lambda: mujoco.MjSpec())
  )
  """Callable returning the base MjSpec for this entity. / 返回实体基础 MjSpec 的工厂函数。"""
  articulation: EntityArticulationInfoCfg | None = None
  """Articulation actuators and limits configuration. / 铰接动力学与执行器配置。"""
  sort_actuators: bool = False
  """When True, reorder actuators so that ``model.ctrl`` follows joint/tendon/site
  definition order rather than the order actuators appear in the config. XML actuators
  are excluded from sorting and always retain their declaration order.
  是否对执行器进行排序，使其与关节定义物理顺序对齐。
  """

  # Editors. / 材质、光源、相机与碰撞体修饰器列表
  lights: tuple[spec_cfg.LightCfg, ...] = field(default_factory=tuple)
  cameras: tuple[spec_cfg.CameraCfg, ...] = field(default_factory=tuple)
  textures: tuple[spec_cfg.TextureCfg, ...] = field(default_factory=tuple)
  materials: tuple[spec_cfg.MaterialCfg, ...] = field(default_factory=tuple)
  collisions: tuple[spec_cfg.CollisionCfg, ...] = field(default_factory=tuple)

  def build(self) -> Entity:
    """Build entity instance from this config. / 构建实体运行时实例。"""
    return Entity(self)


@dataclass
class EntityArticulationInfoCfg:
  """Configuration for articulated joints and actuators.

  铰接多刚体执行器与关节软限位配置。
  """

  actuators: tuple[actuator.ActuatorCfg, ...] = field(default_factory=tuple)
  """Actuator configurations attached to joints/tendons. / 挂载的执行器配置元组。"""
  soft_joint_pos_limit_factor: float = 1.0
  """Scaling factor for soft joint position limits (used in reward penalties). / 关节软限位缩放因子。"""


class Entity:
  """An entity represents a physical object in the simulation.

  仿真器中的物理实体主对象：
  支持固定底座 (Fixed Base) 与浮动底座 (Floating Base)、单刚体与多自由度铰接机构 (Articulated)。
  负责 MjSpec 的拼装、关节识别、执行器挂载与排序、初始关键帧生成、以及与 GPU 仿真内核的高性能交互。
  """

  def __init__(self, cfg: EntityCfg) -> None:
    """Initialize Entity. / 初始化实体并构建场景几何规范。"""
    self.cfg = cfg
    self._actuators: list[actuator.Actuator] = []
    self._build_spec()
    self._identify_joints()
    self._apply_spec_editors()
    self._add_actuators()
    self._add_initial_state_keyframe()

  def _build_spec(self) -> None:
    """Construct MjSpec from factory function and wrap fixed-base mocap bodies.

    调用 spec_fn 构造 MjSpec，并对固定底座实体自动包装为 mocap 刚体。
    """
    self._spec = auto_wrap_fixed_base_mocap(self.cfg.spec_fn)()

  def _identify_joints(self) -> None:
    """Identify free joint (floating base) and internal non-free joints.

    识别浮动基自由关节 (freejoint) 与内部铰接关节。
    """
    self._all_joints = self._spec.joints
    self._free_joint = None
    self._non_free_joints = tuple(self._all_joints)
    if self._all_joints and self._all_joints[0].type == mujoco.mjtJoint.mjJNT_FREE:
      self._free_joint = self._all_joints[0]
      if not self._free_joint.name:
        self._free_joint.name = "floating_base_joint"
      self._non_free_joints = tuple(self._all_joints[1:])

  def _apply_spec_editors(self) -> None:
    """Apply visual and collision spec modifier configurations. / 应用各类光源、纹理与碰撞体修饰器。"""
    for cfg_list in [
      self.cfg.lights,
      self.cfg.cameras,
      self.cfg.textures,
      self.cfg.materials,
      self.cfg.collisions,
    ]:
      for cfg in cfg_list:
        cfg.edit_spec(self._spec)

  def _add_actuators(self) -> None:
    """Build and attach actuators to joints, tendons, or sites in the MjSpec.

    解析配置中的执行器正则目标，构建执行器实例，并在 MjSpec 中声明对应驱动单元。
    """
    if self.cfg.articulation is None:
      return

    # 收集待注入的执行器实例及其目标 / Collect actuator instances
    pending: list[tuple[actuator.ActuatorCfg, actuator.Actuator, list[str]]] = []
    for actuator_cfg in self.cfg.articulation.actuators:
      if actuator_cfg.transmission_type == TransmissionType.JOINT:
        target_ids, target_names = self.find_joints(actuator_cfg.target_names_expr)
        target_spec_names = [self._non_free_joints[i].name for i in target_ids]
      elif actuator_cfg.transmission_type == TransmissionType.TENDON:
        target_ids, target_names = self.find_tendons(actuator_cfg.target_names_expr)
        target_spec_names = [self._spec.tendons[i].name for i in target_ids]
      elif actuator_cfg.transmission_type == TransmissionType.SITE:
        target_ids, target_names = self.find_sites(actuator_cfg.target_names_expr)
        target_spec_names = [self.spec.sites[i].name for i in target_ids]
      else:
        raise ValueError(
          f"Invalid transmission_type: {actuator_cfg.transmission_type}. "
          f"Must be TransmissionType.JOINT, TransmissionType.TENDON, or TransmissionType.SITE."
        )

      if len(target_names) == 0:
        raise ValueError(
          f"No {actuator_cfg.transmission_type}s found for actuator with "
          f"expressions: {actuator_cfg.target_names_expr}"
        )
      actuator_instance = actuator_cfg.build(self, target_ids, target_names)
      self._actuators.append(actuator_instance)
      pending.append((actuator_cfg, actuator_instance, target_spec_names))

    if not self.cfg.sort_actuators:
      for _, inst, names in pending:
        inst.edit_spec(self._spec, names)
      return

    # 若开启排序，按传动类型与关节物理顺序重新排列执行器，确保 ctrl 维度与关节顺序一致
    order_maps = {
      TransmissionType.JOINT: {name: i for i, name in enumerate(self.joint_names)},
      TransmissionType.TENDON: {name: i for i, name in enumerate(self.tendon_names)},
      TransmissionType.SITE: {name: i for i, name in enumerate(self.site_names)},
    }
    type_priority = {
      TransmissionType.JOINT: 0,
      TransmissionType.TENDON: 1,
      TransmissionType.SITE: 2,
    }

    # XmlActuators 保持既有声明顺序最先注入
    for _, inst, names in pending:
      if isinstance(inst, XmlActuator):
        inst.edit_spec(self._spec, names)

    flat: list[tuple[actuator.ActuatorCfg, actuator.Actuator, str]] = []
    for cfg, inst, names in pending:
      if not isinstance(inst, XmlActuator):
        for name in names:
          flat.append((cfg, inst, name))

    flat.sort(
      key=lambda item: (
        type_priority[item[0].transmission_type],
        order_maps[item[0].transmission_type].get(item[2], float("inf")),
      )
    )
    for _, inst, name in flat:
      inst.edit_spec(self._spec, [name])

  def _add_initial_state_keyframe(self) -> None:
    """Generate init_state keyframe in the MjSpec for physics resets.

    向 MjSpec 注入名为 'init_state' 的关键帧 (keyframe)，固化初始位姿与关节角。
    """
    if self.cfg.init_state.joint_pos is None:
      if not self._spec.keys:
        raise ValueError(
          "joint_pos=None requires the model to have a keyframe, but none exists."
        )
      self._spec.keys[0].name = "init_state"
      if self.is_fixed_base:
        self.root_body.pos[:] = self.cfg.init_state.pos
        self.root_body.quat[:] = self.cfg.init_state.rot
      return

    qpos_components = []
    if self._free_joint is not None:
      qpos_components.extend([self.cfg.init_state.pos, self.cfg.init_state.rot])

    joint_pos = None
    if self._non_free_joints:
      joint_pos = resolve_expr(self.cfg.init_state.joint_pos, self.joint_names, 0.0)
      qpos_components.append(joint_pos)

    key_qpos = np.hstack(qpos_components) if qpos_components else np.array([])
    key = self._spec.add_key(name="init_state", qpos=key_qpos.tolist())

    if self.is_actuated and joint_pos is not None:
      name_to_pos = {name: joint_pos[i] for i, name in enumerate(self.joint_names)}
      ctrl = []
      for act in self._spec.actuators:
        joint_name = act.target
        ctrl.append(name_to_pos.get(joint_name, 0.0))
      key.ctrl = np.array(ctrl)

    if self.is_fixed_base:
      self.root_body.pos[:] = self.cfg.init_state.pos
      self.root_body.quat[:] = self.cfg.init_state.rot

  # Attributes. / 实体属性查询

  @property
  def is_fixed_base(self) -> bool:
    """Entity is welded to the world (no freejoint). / 是否为固定基座。"""
    return self._free_joint is None

  @property
  def is_articulated(self) -> bool:
    """Entity is articulated (has internal joints). / 是否具有铰接关节。"""
    return len(self._non_free_joints) > 0

  @property
  def is_actuated(self) -> bool:
    """Entity has actuated joints. / 是否包含驱动执行器。"""
    return len(self._actuators) > 0

  @property
  def has_tendon_actuators(self) -> bool:
    """Entity has actuators using tendon transmission. / 是否包含肌腱传动执行器。"""
    if self.cfg.articulation is None:
      return False
    return any(
      act.transmission_type == TransmissionType.TENDON
      for act in self.cfg.articulation.actuators
    )

  @property
  def has_site_actuators(self) -> bool:
    """Entity has actuators using site transmission. / 是否包含 site 传动执行器。"""
    if self.cfg.articulation is None:
      return False
    return any(
      act.transmission_type == TransmissionType.SITE
      for act in self.cfg.articulation.actuators
    )

  @property
  def is_mocap(self) -> bool:
    """Entity root body is a mocap body. / 根刚体是否为运动捕捉驱动 (mocap)。"""
    return bool(self.root_body.mocap) if self.is_fixed_base else False

  @property
  def spec(self) -> mujoco.MjSpec:
    """The underlying MuJoCo MjSpec. / 底层 MuJoCo MjSpec 规范对象。"""
    return self._spec

  @property
  def data(self) -> EntityData:
    """Entity state data container. / 实体状态数据容器。"""
    return self._data

  @property
  def actuators(self) -> list[actuator.Actuator]:
    """List of actuators attached to this entity. / 挂载的执行器实例列表。"""
    return self._actuators

  @property
  def all_joint_names(self) -> tuple[str, ...]:
    """All joint names including free joint. / 包括自由关节在内的所有关节名称元组。"""
    return tuple(j.name.split("/")[-1] for j in self._all_joints)

  @property
  def joint_names(self) -> tuple[str, ...]:
    """Names of internal (non-free) joints. / 内部可控铰接关节名称元组。"""
    return tuple(j.name.split("/")[-1] for j in self._non_free_joints)

  @property
  def body_names(self) -> tuple[str, ...]:
    """Names of bodies excluding world. / 所有刚体连杆名称元组。"""
    return tuple(b.name.split("/")[-1] for b in self.spec.bodies[1:])

  @property
  def geom_names(self) -> tuple[str, ...]:
    """Names of geoms. / 几何碰撞体名称元组。"""
    return tuple(g.name.split("/")[-1] for g in self.spec.geoms)

  @property
  def tendon_names(self) -> tuple[str, ...]:
    """Names of tendons. / 肌腱名称元组。"""
    return tuple(t.name.split("/")[-1] for t in self._spec.tendons)

  @property
  def site_names(self) -> tuple[str, ...]:
    """Names of sites. / 标记点名称元组。"""
    return tuple(s.name.split("/")[-1] for s in self.spec.sites)

  @property
  def actuator_names(self) -> tuple[str, ...]:
    """Names of actuators. / 执行器名称元组。"""
    return tuple(a.name.split("/")[-1] for a in self.spec.actuators)

  @property
  def num_joints(self) -> int:
    """Number of non-free joints. / 铰接关节总数。"""
    return len(self.joint_names)

  @property
  def num_bodies(self) -> int:
    """Number of bodies. / 刚体总数。"""
    return len(self.body_names)

  @property
  def num_geoms(self) -> int:
    """Number of geoms. / 几何体总数。"""
    return len(self.geom_names)

  @property
  def num_sites(self) -> int:
    """Number of sites. / 标记点总数。"""
    return len(self.site_names)

  @property
  def num_actuators(self) -> int:
    """Number of actuators. / 执行器总数。"""
    return len(self.actuator_names)

  @property
  def num_tendons(self) -> int:
    """Number of tendons. / 肌腱总数。"""
    return len(self.tendon_names)

  @property
  def camera_names(self) -> tuple[str, ...]:
    """Names of cameras. / 相机名称元组。"""
    return tuple(c.name.split("/")[-1] for c in self.spec.cameras)

  @property
  def light_names(self) -> tuple[str, ...]:
    """Names of lights. / 光源名称元组。"""
    return tuple(lt.name.split("/")[-1] for lt in self.spec.lights)

  @property
  def num_cameras(self) -> int:
    """Number of cameras. / 相机总数。"""
    return len(self.camera_names)

  @property
  def num_lights(self) -> int:
    """Number of lights. / 光源总数。"""
    return len(self.light_names)

  @property
  def material_names(self) -> tuple[str, ...]:
    """Names of materials. / 材质名称元组。"""
    return tuple(m.name.split("/")[-1] for m in self.spec.materials)

  @property
  def num_materials(self) -> int:
    """Number of materials. / 材质总数。"""
    return len(self.material_names)

  @property
  def root_body(self) -> mujoco.MjsBody:
    """The root body of the entity. / 实体的根刚体对象。"""
    return self.spec.bodies[1]

  # Methods. / 正则查找与匹配方法

  def find_bodies(
    self, name_keys: str | Sequence[str], preserve_order: bool = False
  ) -> tuple[list[int], list[str]]:
    """Find bodies matching regex patterns. / 正则检索匹配的刚体。"""
    return resolve_matching_names(name_keys, self.body_names, preserve_order)

  def find_joints(
    self,
    name_keys: str | Sequence[str],
    joint_subset: Sequence[str] | None = None,
    preserve_order: bool = False,
  ) -> tuple[list[int], list[str]]:
    """Find joints matching regex patterns. / 正则检索匹配的关节。"""
    if joint_subset is None:
      joint_subset = self.joint_names
    return resolve_matching_names(name_keys, joint_subset, preserve_order)

  def find_actuators(
    self,
    name_keys: str | Sequence[str],
    actuator_subset: Sequence[str] | None = None,
    preserve_order: bool = False,
  ) -> tuple[list[int], list[str]]:
    """Find actuators matching regex patterns. / 正则检索匹配的执行器。"""
    if actuator_subset is None:
      actuator_subset = self.actuator_names
    return resolve_matching_names(name_keys, actuator_subset, preserve_order)

  def find_tendons(
    self,
    name_keys: str | Sequence[str],
    tendon_subset: Sequence[str] | None = None,
    preserve_order: bool = False,
  ) -> tuple[list[int], list[str]]:
    """Find tendons matching regex patterns. / 正则检索匹配的肌腱。"""
    if tendon_subset is None:
      tendon_subset = self.tendon_names
    return resolve_matching_names(name_keys, tendon_subset, preserve_order)

  def find_joints_by_actuator_names(
    self,
    actuator_name_keys: str | Sequence[str],
  ) -> tuple[list[int], list[str]]:
    """Find joints targeted by matching actuator names. / 根据执行器名称检索其驱动的目标关节。"""
    actuated_joint_names_set = set()
    for act in self._actuators:
      actuated_joint_names_set.update(act.target_names)

    actuated_in_natural_order = [
      name for name in self.joint_names if name in actuated_joint_names_set
    ]

    _, matched_joint_names = self.find_joints(
      actuator_name_keys, joint_subset=actuated_in_natural_order, preserve_order=False
    )

    name_to_entity_idx = {name: i for i, name in enumerate(self.joint_names)}
    joint_ids = [name_to_entity_idx[name] for name in matched_joint_names]
    return joint_ids, matched_joint_names

  def find_geoms(
    self,
    name_keys: str | Sequence[str],
    geom_subset: Sequence[str] | None = None,
    preserve_order: bool = False,
  ) -> tuple[list[int], list[str]]:
    """Find geoms matching regex patterns. / 正则检索匹配的几何碰撞体。"""
    if geom_subset is None:
      geom_subset = self.geom_names
    return resolve_matching_names(name_keys, geom_subset, preserve_order)

  def find_sites(
    self,
    name_keys: str | Sequence[str],
    site_subset: Sequence[str] | None = None,
    preserve_order: bool = False,
  ) -> tuple[list[int], list[str]]:
    """Find sites matching regex patterns. / 正则检索匹配的标记点。"""
    if site_subset is None:
      site_subset = self.site_names
    return resolve_matching_names(name_keys, site_subset, preserve_order)

  def find_cameras(
    self,
    name_keys: str | Sequence[str],
    camera_subset: Sequence[str] | None = None,
    preserve_order: bool = False,
  ) -> tuple[list[int], list[str]]:
    """Find cameras matching regex patterns. / 正则检索匹配的相机。"""
    if camera_subset is None:
      camera_subset = self.camera_names
    return resolve_matching_names(name_keys, camera_subset, preserve_order)

  def find_lights(
    self,
    name_keys: str | Sequence[str],
    light_subset: Sequence[str] | None = None,
    preserve_order: bool = False,
  ) -> tuple[list[int], list[str]]:
    """Find lights matching regex patterns. / 正则检索匹配的光源。"""
    if light_subset is None:
      light_subset = self.light_names
    return resolve_matching_names(name_keys, light_subset, preserve_order)

  def find_materials(
    self,
    name_keys: str | Sequence[str],
    material_subset: Sequence[str] | None = None,
    preserve_order: bool = False,
  ) -> tuple[list[int], list[str]]:
    """Find materials matching regex patterns. / 正则检索匹配的材质。"""
    if material_subset is None:
      material_subset = self.material_names
    return resolve_matching_names(name_keys, material_subset, preserve_order)

  def compile(self) -> mujoco.MjModel:
    """Compile the underlying MjSpec into an MjModel. / 编译 MjSpec 为原生 MuJoCo 模型。"""
    return self.spec.compile()

  def write_xml(self, xml_path: Path) -> None:
    """Write the MjSpec to XML on disk. / 导出 MjSpec 为磁盘 XML 文件。"""
    tmp = self.spec.copy()
    strip_buffer_textures(tmp)
    xml_path.write_text(fix_spec_xml(tmp.to_xml()))

  def to_zip(self, path: Path) -> None:
    """Write the MjSpec to a zip file. / 导出为 zip 压缩包。"""
    with path.open("wb") as f:
      mujoco.MjSpec.to_zip(self.spec, f)

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    """Initialize entity indexing, actuators, and EntityData container.

    模型编译后初始化：计算物理索引映射表，初始化全部执行器，
    分配并构建包含全部状态与指令缓冲区的 ``EntityData`` 容器。
    """
    indexing = self._compute_indexing(mj_model, device)
    self.indexing = indexing
    nworld = data.nworld

    for act in self._actuators:
      act.initialize(mj_model, model, data, device)

    # 批处理原生内置执行器，分离自定义执行器 / Process builtin vs custom actuators
    builtin_group, custom_actuators = BuiltinActuatorGroup.process(self._actuators)
    self._builtin_group = builtin_group
    self._custom_actuators = custom_actuators

    # 根状态初始值张量 / Default root state
    root_state_components = [self.cfg.init_state.pos, self.cfg.init_state.rot]
    if not self.is_fixed_base:
      root_state_components.extend(
        [self.cfg.init_state.lin_vel, self.cfg.init_state.ang_vel]
      )
    default_root_state = torch.tensor(
      sum((tuple(c) for c in root_state_components), ()),
      dtype=torch.float,
      device=device,
    ).repeat(nworld, 1)

    # 关节状态初始值与物理/软限位 / Joint state and limits
    if self.is_articulated:
      if self.cfg.init_state.joint_pos is None:
        key_qpos = mj_model.key("init_state").qpos
        nq_root = 7 if not self.is_fixed_base else 0
        default_joint_pos = torch.tensor(key_qpos[nq_root:], device=device)[
          None
        ].repeat(nworld, 1)
      else:
        default_joint_pos = torch.tensor(
          resolve_expr(self.cfg.init_state.joint_pos, self.joint_names, 0.0),
          device=device,
        )[None].repeat(nworld, 1)
      default_joint_vel = torch.tensor(
        resolve_expr(self.cfg.init_state.joint_vel, self.joint_names, 0.0),
        device=device,
      )[None].repeat(nworld, 1)

      joint_ids_global = torch.tensor(
        [j.id for j in self._non_free_joints], device=device
      )
      dof_limits = model.jnt_range[:, joint_ids_global]
      default_joint_pos_limits = dof_limits.clone()
      joint_pos_limits = default_joint_pos_limits.clone()
      joint_pos_mean = (joint_pos_limits[..., 0] + joint_pos_limits[..., 1]) / 2
      joint_pos_range = joint_pos_limits[..., 1] - joint_pos_limits[..., 0]

      soft_limit_factor = (
        self.cfg.articulation.soft_joint_pos_limit_factor
        if self.cfg.articulation
        else 1.0
      )
      soft_joint_pos_limits = torch.stack(
        [
          joint_pos_mean - 0.5 * joint_pos_range * soft_limit_factor,
          joint_pos_mean + 0.5 * joint_pos_range * soft_limit_factor,
        ],
        dim=-1,
      )
    else:
      empty_shape = (nworld, 0)
      default_joint_pos = torch.empty(*empty_shape, dtype=torch.float, device=device)
      default_joint_vel = torch.empty(*empty_shape, dtype=torch.float, device=device)
      default_joint_pos_limits = torch.empty(
        *empty_shape, 2, dtype=torch.float, device=device
      )
      joint_pos_limits = torch.empty(*empty_shape, 2, dtype=torch.float, device=device)
      soft_joint_pos_limits = torch.empty(
        *empty_shape, 2, dtype=torch.float, device=device
      )

    # 执行器目标张量分配 / Target tensors
    if self.is_actuated:
      joint_pos_target = torch.zeros(
        (nworld, self.num_joints), dtype=torch.float, device=device
      )
      joint_vel_target = torch.zeros(
        (nworld, self.num_joints), dtype=torch.float, device=device
      )
      joint_effort_target = torch.zeros(
        (nworld, self.num_joints), dtype=torch.float, device=device
      )
    else:
      joint_pos_target = torch.empty(nworld, 0, dtype=torch.float, device=device)
      joint_vel_target = torch.empty(nworld, 0, dtype=torch.float, device=device)
      joint_effort_target = torch.empty(nworld, 0, dtype=torch.float, device=device)

    if self.has_tendon_actuators:
      num_tendons = len(self.tendon_names)
      tendon_len_target = torch.zeros(
        (nworld, num_tendons), dtype=torch.float, device=device
      )
      tendon_vel_target = torch.zeros(
        (nworld, num_tendons), dtype=torch.float, device=device
      )
      tendon_effort_target = torch.zeros(
        (nworld, num_tendons), dtype=torch.float, device=device
      )
    else:
      tendon_len_target = torch.empty(nworld, 0, dtype=torch.float, device=device)
      tendon_vel_target = torch.empty(nworld, 0, dtype=torch.float, device=device)
      tendon_effort_target = torch.empty(nworld, 0, dtype=torch.float, device=device)

    if self.has_site_actuators:
      num_sites = len(self.site_names)
      site_effort_target = torch.zeros(
        (nworld, num_sites), dtype=torch.float, device=device
      )
    else:
      site_effort_target = torch.empty(nworld, 0, dtype=torch.float, device=device)

    if self.is_articulated:
      encoder_bias = torch.zeros(
        (nworld, self.num_joints), dtype=torch.float, device=device
      )
    else:
      encoder_bias = torch.empty(nworld, 0, dtype=torch.float, device=device)

    self._data = EntityData(
      indexing=indexing,
      data=data,
      model=model,
      device=device,
      default_root_state=default_root_state,
      default_joint_pos=default_joint_pos,
      default_joint_vel=default_joint_vel,
      default_joint_pos_limits=default_joint_pos_limits,
      joint_pos_limits=joint_pos_limits,
      soft_joint_pos_limits=soft_joint_pos_limits,
      gravity_vec_w=torch.tensor([0.0, 0.0, -1.0], device=device).repeat(nworld, 1),
      forward_vec_b=torch.tensor([1.0, 0.0, 0.0], device=device).repeat(nworld, 1),
      is_fixed_base=self.is_fixed_base,
      is_articulated=self.is_articulated,
      is_actuated=self.is_actuated,
      joint_pos_target=joint_pos_target,
      joint_vel_target=joint_vel_target,
      joint_effort_target=joint_effort_target,
      tendon_len_target=tendon_len_target,
      tendon_vel_target=tendon_vel_target,
      tendon_effort_target=tendon_effort_target,
      site_effort_target=site_effort_target,
      encoder_bias=encoder_bias,
    )

  def update(self, dt: float) -> None:
    """Update all attached actuators after a simulation step. / 推进全部执行器时步。"""
    for act in self._actuators:
      act.update(dt)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Reset entity targets and actuator internal states. / 重置实体目标与执行器内部状态。"""
    self.clear_state(env_ids)
    for act in self._actuators:
      act.reset(env_ids)

  def write_data_to_sim(self) -> None:
    """Apply all actuator computations and write controls to simulation. / 触发全部执行器计算并写回 ctrl。"""
    self._apply_actuator_controls()

  def clear_state(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Zero out command targets. / 清零控制目标。"""
    self._data.clear_state(env_ids)

  def write_ctrl_to_sim(
    self,
    ctrl: torch.Tensor,
    ctrl_ids: torch.Tensor | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ) -> None:
    """Write control inputs to the simulation ctrl buffer. / 写入控制输入。"""
    self._data.write_ctrl(ctrl, ctrl_ids, env_ids)

  def write_root_state_to_sim(
    self, root_state: torch.Tensor, env_ids: torch.Tensor | slice | None = None
  ) -> None:
    """Set the 13D root state (pos, quat, lin_vel, ang_vel) into simulation. / 写入 13 维根状态。"""
    self._data.write_root_state(root_state, env_ids)

  def write_root_link_pose_to_sim(
    self,
    root_pose: torch.Tensor,
    env_ids: torch.Tensor | slice | None = None,
  ):
    """Set the 7D root pose into simulation. / 写入 7 维根位姿。"""
    self._data.write_root_pose(root_pose, env_ids)

  def write_root_link_velocity_to_sim(
    self,
    root_velocity: torch.Tensor,
    env_ids: torch.Tensor | slice | None = None,
  ):
    """Set the 6D root link velocity into simulation. / 写入 6 维根连杆速度。"""
    self._data.write_root_velocity(root_velocity, env_ids)

  def write_root_com_velocity_to_sim(
    self,
    root_velocity: torch.Tensor,
    env_ids: torch.Tensor | slice | None = None,
  ):
    """Set the 6D root COM velocity into simulation. / 写入 6 维根质心速度。"""
    self._data.write_root_com_velocity(root_velocity, env_ids)

  def write_joint_state_to_sim(
    self,
    position: torch.Tensor,
    velocity: torch.Tensor,
    joint_ids: torch.Tensor | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ):
    """Set joint positions and velocities into simulation. / 写入关节位置与速度。"""
    self._data.write_joint_state(position, velocity, joint_ids, env_ids)

  def write_joint_position_to_sim(
    self,
    position: torch.Tensor,
    joint_ids: torch.Tensor | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ):
    """Set joint positions into simulation. / 仅写入关节位置。"""
    self._data.write_joint_position(position, joint_ids, env_ids)

  def write_joint_velocity_to_sim(
    self,
    velocity: torch.Tensor,
    joint_ids: torch.Tensor | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ):
    """Set joint velocities into simulation. / 仅写入关节速度。"""
    self._data.write_joint_velocity(velocity, joint_ids, env_ids)

  def set_joint_position_target(
    self,
    position: torch.Tensor,
    joint_ids: torch.Tensor | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ) -> None:
    """Set joint position targets in EntityData. / 设置关节位置目标。"""
    if env_ids is None:
      env_ids = slice(None)
    if joint_ids is None:
      joint_ids = slice(None)
    self._data.joint_pos_target[env_ids, joint_ids] = position

  def set_joint_velocity_target(
    self,
    velocity: torch.Tensor,
    joint_ids: torch.Tensor | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ) -> None:
    """Set joint velocity targets in EntityData. / 设置关节速度目标。"""
    if env_ids is None:
      env_ids = slice(None)
    if joint_ids is None:
      joint_ids = slice(None)
    self._data.joint_vel_target[env_ids, joint_ids] = velocity

  def set_joint_effort_target(
    self,
    effort: torch.Tensor,
    joint_ids: torch.Tensor | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ) -> None:
    """Set joint effort targets in EntityData. / 设置关节力矩目标。"""
    if env_ids is None:
      env_ids = slice(None)
    if joint_ids is None:
      joint_ids = slice(None)
    self._data.joint_effort_target[env_ids, joint_ids] = effort

  def set_tendon_len_target(
    self,
    length: torch.Tensor,
    tendon_ids: torch.Tensor | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ) -> None:
    """Set tendon length targets in EntityData. / 设置肌腱长度目标。"""
    if env_ids is None:
      env_ids = slice(None)
    if tendon_ids is None:
      tendon_ids = slice(None)
    self._data.tendon_len_target[env_ids, tendon_ids] = length

  def set_tendon_vel_target(
    self,
    velocity: torch.Tensor,
    tendon_ids: torch.Tensor | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ) -> None:
    """Set tendon velocity targets in EntityData. / 设置肌腱速度目标。"""
    if env_ids is None:
      env_ids = slice(None)
    if tendon_ids is None:
      tendon_ids = slice(None)
    self._data.tendon_vel_target[env_ids, tendon_ids] = velocity

  def set_tendon_effort_target(
    self,
    effort: torch.Tensor,
    tendon_ids: torch.Tensor | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ) -> None:
    """Set tendon effort targets in EntityData. / 设置肌腱拉力目标。"""
    if env_ids is None:
      env_ids = slice(None)
    if tendon_ids is None:
      tendon_ids = slice(None)
    self._data.tendon_effort_target[env_ids, tendon_ids] = effort

  def set_site_effort_target(
    self,
    effort: torch.Tensor,
    site_ids: torch.Tensor | slice | None = None,
    env_ids: torch.Tensor | slice | None = None,
  ) -> None:
    """Set site effort targets in EntityData. / 设置标记点空间外力目标。"""
    if env_ids is None:
      env_ids = slice(None)
    if site_ids is None:
      site_ids = slice(None)
    self._data.site_effort_target[env_ids, site_ids] = effort

  def write_external_wrench_to_sim(
    self,
    forces: torch.Tensor,
    torques: torch.Tensor,
    env_ids: torch.Tensor | slice | None = None,
    body_ids: Sequence[int] | slice | None = None,
  ) -> None:
    """Apply external wrenches to bodies in simulation. / 施加刚体外力与力矩。"""
    self._data.write_external_wrench(forces, torques, body_ids, env_ids)

  def write_mocap_pose_to_sim(
    self,
    mocap_pose: torch.Tensor,
    env_ids: torch.Tensor | slice | None = None,
  ) -> None:
    """Set the pose of a mocap body into simulation. / 写入运动捕捉位姿。"""
    self._data.write_mocap_pose(mocap_pose, env_ids)

  ##
  # Private methods. / 内部私有索引映射与执行器控制写回
  ##

  def _compute_indexing(self, model: mujoco.MjModel, device: str) -> EntityIndexing:
    """Compute physical IDs and qpos/qvel slice addresses across elements.

    从编译后的原生 MjModel 提取各实体要素的全局 ID 与连续内存地址。
    """
    bodies = tuple([b for b in self.spec.bodies[1:]])
    joints = self._non_free_joints
    geoms = tuple(self.spec.geoms)
    sites = tuple(self.spec.sites)
    tendons = tuple(self.spec.tendons)
    cameras = tuple(self.spec.cameras)
    lights = tuple(self.spec.lights)
    materials = tuple(self.spec.materials)

    body_ids = torch.tensor([b.id for b in bodies], dtype=torch.int, device=device)
    geom_ids = torch.tensor([g.id for g in geoms], dtype=torch.int, device=device)
    site_ids = torch.tensor([s.id for s in sites], dtype=torch.int, device=device)
    tendon_ids = torch.tensor([t.id for t in tendons], dtype=torch.int, device=device)
    cam_ids = torch.tensor([c.id for c in cameras], dtype=torch.int, device=device)
    light_ids = torch.tensor([lt.id for lt in lights], dtype=torch.int, device=device)
    mat_ids = torch.tensor([m.id for m in materials], dtype=torch.int, device=device)
    joint_ids = torch.tensor([j.id for j in joints], dtype=torch.int, device=device)

    if self.is_actuated:
      actuators = tuple(self.spec.actuators)
      ctrl_ids = torch.tensor([a.id for a in actuators], dtype=torch.int, device=device)
    else:
      actuators = None
      ctrl_ids = torch.empty(0, dtype=torch.int, device=device)

    joint_q_adr = []
    joint_v_adr = []
    free_joint_q_adr = []
    free_joint_v_adr = []
    for joint in self.spec.joints:
      jnt = model.joint(joint.name)
      jnt_type = jnt.type[0]
      vadr = jnt.dofadr[0]
      qadr = jnt.qposadr[0]
      if jnt_type == mujoco.mjtJoint.mjJNT_FREE:
        free_joint_v_adr.extend(range(vadr, vadr + 6))
        free_joint_q_adr.extend(range(qadr, qadr + 7))
      else:
        joint_v_adr.extend(range(vadr, vadr + dof_width(jnt_type)))
        joint_q_adr.extend(range(qadr, qadr + qpos_width(jnt_type)))
    joint_q_adr = torch.tensor(joint_q_adr, dtype=torch.int, device=device)
    joint_v_adr = torch.tensor(joint_v_adr, dtype=torch.int, device=device)
    free_joint_v_adr = torch.tensor(free_joint_v_adr, dtype=torch.int, device=device)
    free_joint_q_adr = torch.tensor(free_joint_q_adr, dtype=torch.int, device=device)

    if self.is_fixed_base and self.is_mocap:
      mocap_id = int(model.body_mocapid[self.root_body.id])
    else:
      mocap_id = None

    return EntityIndexing(
      bodies=bodies,
      joints=joints,
      geoms=geoms,
      sites=sites,
      tendons=tendons,
      cameras=cameras,
      lights=lights,
      materials=materials,
      actuators=actuators,
      body_ids=body_ids,
      geom_ids=geom_ids,
      site_ids=site_ids,
      tendon_ids=tendon_ids,
      cam_ids=cam_ids,
      light_ids=light_ids,
      mat_ids=mat_ids,
      ctrl_ids=ctrl_ids,
      joint_ids=joint_ids,
      mocap_id=mocap_id,
      joint_q_adr=joint_q_adr,
      joint_v_adr=joint_v_adr,
      free_joint_q_adr=free_joint_q_adr,
      free_joint_v_adr=free_joint_v_adr,
    )

  def _apply_actuator_controls(self) -> None:
    """Execute batch builtin actuators and compute custom actuator control signals.

    批量执行内置执行器透传，并计算自定义执行器输出并写回 ctrl。
    """
    self._builtin_group.apply_controls(self._data)
    for act in self._custom_actuators:
      command = act.get_command(self._data)
      self._data.write_ctrl(act.compute(command), act.ctrl_ids)
