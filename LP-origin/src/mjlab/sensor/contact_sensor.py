"""Contact sensors track collisions between geoms, bodies, or subtrees.

接触与碰撞传感器模块（精确追踪几何体、刚体或运动子树间的碰撞力学交互）：
- ``ContactMatch``: 碰撞对单侧几何匹配规则（支持正则表达式、实体命名空间与黑名单排除）；
- ``ContactSensorCfg``: 接触传感器超参数（所求物理场、规约算法、插槽容量、滞空/触地时间追踪、全局坐标系转换、历史滤波缓存）；
- ``ContactData``: 结构化输出数据（碰撞标志、法向/切向接触力、接触力矩、穿透深度、接触点世界坐标、接触法向/切向矢量、滞空/触地时间、历史回溯张量）；
- ``ContactSensor``: 批量注册 MuJoCo 接触传感器，执行局部接触坐标系至世界系坐标旋转、触地/离地事件检测与历史时间步循环滚动。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.entity import Entity
from mjlab.sensor.sensor import Sensor, SensorCfg

# 接触物理场到位掩码位移量的映射表
_CONTACT_DATA_MAP = {
  "found": 0,
  "force": 1,
  "torque": 2,
  "dist": 3,
  "pos": 4,
  "normal": 5,
  "tangent": 6,
}

# 接触物理场张量通道维度
_CONTACT_DATA_DIMS = {
  "found": 1,
  "force": 3,
  "torque": 3,
  "dist": 1,
  "pos": 3,
  "normal": 3,
  "tangent": 3,
}

# 接触多点规约模式到 MuJoCo 底层枚举值的映射
_CONTACT_REDUCE_MAP = {
  "none": 0,
  "mindist": 1,
  "maxforce": 2,
  "netforce": 3,
}

# 匹配模式到 MuJoCo 对象类型枚举的映射
_MODE_TO_OBJTYPE = {
  "geom": mujoco.mjtObj.mjOBJ_GEOM,
  "body": mujoco.mjtObj.mjOBJ_BODY,
  "subtree": mujoco.mjtObj.mjOBJ_XBODY,
}


@dataclass
class ContactMatch:
  """Specifies what to match on one side of a contact.

  指定碰撞副某一侧的几何匹配规则：
  - ``mode``: 匹配层级，可选 "geom" (具体几何碰撞体)、"body" (刚体连杆) 或 "subtree" (子树分支)；
  - ``pattern``: 正则表达式或正则表达式元组（若指定 entity，则在该实体内部命名空间展开匹配）；
  - ``entity``: 所属实体名称（若为 None 则直接在全局 MuJoCo 原生名称中检索）；
  - ``exclude``: 排除黑名单（支持正则模式或精准名称字符串）。
  """

  mode: Literal["geom", "body", "subtree"]
  """Matching level: "geom", "body", or "subtree". / 匹配对象层级。"""
  pattern: str | tuple[str, ...]
  """Regex or tuple of regexes. / 匹配模式字符串或正则表达式元组。"""
  entity: str | None = None
  """Entity namespace to search within. / 所属实体命名空间。"""
  exclude: tuple[str, ...] = ()
  """Filter out matches using these regexes or exact names. / 排除匹配黑名单。"""


@dataclass
class ContactSensorCfg(SensorCfg):
  """Tracks contacts between primary and secondary patterns.

  接触传感器参数配置：
  监控主碰撞体 (primary) 与次碰撞体 (secondary) 之间的接触力学信息。

  输出张量形状 (Output shape)：
  - 标量场 (found, dist): ``[B, N * num_slots]``
  - 矢量场 (force, torque, pos, normal, tangent): ``[B, N * num_slots, 3]``
  其中 B 为环境数 (num_envs)，N 为匹配到的主几何体数量，num_slots 为保留的接触点插槽数。

  支持的提取场 (fields)：
  - ``found``: 碰撞标识（0=无接触，>0=规约前的碰撞点总计数）；
  - ``force``, ``torque``: 3D 接触力/力矩向量（默认在局部接触坐标系下，若 reduce="netforce" 或 global_frame=True 则转至世界坐标系）；
  - ``dist``: 穿透深度（米，负值表示穿透接触）；
  - ``pos``, ``normal``, ``tangent``: 接触点在全局世界系下的 3D 位置、接触法向量（从主物体指向次物体）与切向量。

  多接触点规约模式 (reduce modes):
  - ``"none"``: 快速、非确定性选择；
  - ``"mindist"``: 优先保留穿透最深的接触点；
  - ``"maxforce"``: 优先保留接触力最大的接触点；
  - ``"netforce"``: 矢量求和所有接触力（直接转换至世界全局坐标系）。
  """

  primary: ContactMatch
  """Primary match pattern for objects to monitor. / 监控的主碰撞体匹配模式。"""
  secondary: ContactMatch | None = None
  """Secondary match pattern (None means collide with any objects). / 次碰撞体匹配模式（None 表示与任意物体碰撞）。"""
  fields: tuple[str, ...] = ("found", "force")
  """Subset of fields to extract. / 需提取的接触物理场元组。"""
  reduce: Literal["none", "mindist", "maxforce", "netforce"] = "maxforce"
  """Reduction mode across multiple contact pairs. / 多碰撞点插槽排序与规约策略。"""
  num_slots: int = 1
  """Number of top contacts to retain per primary object. / 每个主碰撞体保留的接触点数量上限。"""
  secondary_policy: Literal["first", "any", "error"] = "first"
  """Policy when secondary matches multiple objects. / 次碰撞体匹配到多个对象时的消歧策略。"""
  track_air_time: bool = False
  """Whether to track contact/air duration for locomotion gait analysis. / 是否追踪脚部触地/滞空时间统计。"""
  global_frame: bool = False
  """Rotate contact force/torque to global world frame. / 是否将局部力/力矩旋转至世界坐标系（需启用 normal 和 tangent 场）。"""
  history_length: int = 0
  """Number of substeps to store in history buffer for force/torque/dist fields.

  接触力/力矩/穿透深度在最近 H 个物理子步中的历史循环缓存长度：
  - 为 0 时（默认）：不分配历史缓存，对应字段为 None；
  - 大于 0 时：分配形状为 ``[B, N, history_length, ...]`` 的历史张量，索引 0 为最新子步数据。
  """
  debug: bool = False
  """Print verbose contact sensor registration logs. / 是否打印详细的调试日志。"""

  def build(self) -> ContactSensor:
    """Build ContactSensor instance. / 构建接触传感器实例。"""
    return ContactSensor(self)


@dataclass
class _ContactSlot:
  """Maps one MuJoCo sensor (one primary, one field) to its sensordata view.

  单个 MuJoCo 接触传感器插槽映射（绑定主对象名、提取场名及 sensordata 切片视图）。
  """

  primary_name: str
  field_name: str
  sensor_name: str
  data_view: torch.Tensor | None = None


@dataclass
class _AirTimeState:
  """Tracks how long contacts have been in air/contact. Shape: [B, N].

  机器人脚部触地与腾空滞空时长追踪状态张量（形状为 [num_envs, num_primaries]）。
  """

  current_air_time: torch.Tensor
  """Current continuous duration in air. / 当前连续腾空滞空时长 (秒)。"""
  last_air_time: torch.Tensor
  """Total duration of previous flight phase. / 上一完整腾空滞空周期的持续时长 (秒)。"""
  current_contact_time: torch.Tensor
  """Current continuous duration in contact. / 当前连续触地支撑时长 (秒)。"""
  last_contact_time: torch.Tensor
  """Total duration of previous stance phase. / 上一完整触地支撑周期的持续时长 (秒)。"""
  last_time: torch.Tensor
  """Timestamp of previous simulation step. / 上一物理时间戳。"""


@dataclass
class ContactData:
  """Contact sensor output data structure (populated according to cfg.fields).

  接触传感器输出数据结构（仅填充配置中请求的物理场）：
  - 接触力学标量与矢量场；
  - 腾空与触地时间统计（支持步态周期奖惩计算）；
  - 接触力历史回溯张量（用于接触冲量与冲击平滑分析）。
  """

  found: torch.Tensor | None = None
  """[B, N] 0=no contact, >0=match count. / 碰撞检测指示标志。"""
  force: torch.Tensor | None = None
  """[B, N, 3] Contact forces (global frame if reduce='netforce' or global_frame=True). / 接触反作用力 (N)。"""
  torque: torch.Tensor | None = None
  """[B, N, 3] Contact torques. / 接触力矩 (N*m)。"""
  dist: torch.Tensor | None = None
  """[B, N] Penetration depth in meters. / 碰撞穿透深度 (米)。"""
  pos: torch.Tensor | None = None
  """[B, N, 3] Contact position in global world frame. / 接触点世界坐标。"""
  normal: torch.Tensor | None = None
  """[B, N, 3] Contact normal vector primary->secondary in global frame. / 接触法向量。"""
  tangent: torch.Tensor | None = None
  """[B, N, 3] Contact tangent vector in global frame. / 接触切向量。"""

  current_air_time: torch.Tensor | None = None
  """[B, N] Current continuous flight phase duration. / 当前滞空时长 (秒)。"""
  last_air_time: torch.Tensor | None = None
  """[B, N] Previous complete flight phase duration. / 上一周期滞空时长 (秒)。"""
  current_contact_time: torch.Tensor | None = None
  """[B, N] Current continuous stance phase duration. / 当前触地支撑时长 (秒)。"""
  last_contact_time: torch.Tensor | None = None
  """[B, N] Previous complete stance phase duration. / 上一周期触地支撑时长 (秒)。"""

  force_history: torch.Tensor | None = None
  """[B, N, H, 3] Contact forces over last H substeps (index 0 = newest). / 最近 H 步历史接触力。"""
  torque_history: torch.Tensor | None = None
  """[B, N, H, 3] Contact torques over last H substeps (index 0 = newest). / 最近 H 步历史接触力矩。"""
  dist_history: torch.Tensor | None = None
  """[B, N, H] Penetration depth over last H substeps (index 0 = newest). / 最近 H 步历史穿透深度。"""


class ContactSensor(Sensor[ContactData]):
  """Tracks contacts with automatic pattern expansion to multiple MuJoCo sensors.

  接触碰撞传感器核心实现类：
  - 自动将正则模式展开为多个独立的 MuJoCo contact 传感器并注入场景规范 (MjSpec)；
  - 支持从 MuJoCo sensordata 中零拷贝提取多通道接触数据并按需执行世界坐标系投影；
  - 自动更新滞空时间与触地时间状态机；
  - 维护滚动的子步力学历史缓冲区。
  """

  def __init__(self, cfg: ContactSensorCfg) -> None:
    """Initialize ContactSensor. / 初始化接触传感器。"""
    super().__init__()
    self.cfg = cfg

    # 校验全局世界坐标系转换要求
    if cfg.global_frame and cfg.reduce != "netforce":
      if "normal" not in cfg.fields or "tangent" not in cfg.fields:
        raise ValueError(
          f"Sensor '{cfg.name}': global_frame=True requires 'normal' and 'tangent' "
          "in fields (needed to build rotation matrix)"
        )

    self._slots: list[_ContactSlot] = []
    self._data: mjwarp.Data | None = None
    self._device: str | None = None
    self._air_time_state: _AirTimeState | None = None
    self._history_state: dict[str, torch.Tensor] | None = None

  def edit_spec(self, scene_spec: mujoco.MjSpec, entities: dict[str, Entity]) -> None:
    """Expand patterns and add MuJoCo sensors (one per primary x field pair).

    在场景 MjSpec 中展开匹配的主客体并注册底层接触传感器：
    针对主物体的每个匹配项与所请求的每个物理场，动态合成一个 MuJoCo contact 传感器节点。
    """
    self._slots.clear()

    primary_names = self._resolve_primary_names(entities, self.cfg.primary)
    if self.cfg.secondary is None or self.cfg.secondary_policy == "any":
      secondary_name = None
    else:
      secondary_name = self._resolve_single_secondary(
        entities, self.cfg.secondary, self.cfg.secondary_policy
      )

    for prim in primary_names:
      for field in self.cfg.fields:
        sensor_name = f"{self.cfg.name}_{prim}_{field}"

        self._add_contact_sensor_to_spec(
          scene_spec, sensor_name, prim, secondary_name, field
        )

        self._slots.append(
          _ContactSlot(
            primary_name=prim,
            field_name=field,
            sensor_name=sensor_name,
          )
        )

  def initialize(
    self, mj_model: mujoco.MjModel, model: mjwarp.Model, data: mjwarp.Data, device: str
  ) -> None:
    """Map sensors to sensordata buffer and allocate air time state.

    编译后初始化：查询各传感器插槽的首地址与维度，建立张量切片视图，
    并为滞空时间追踪和历史子步缓存分配 GPU 张量。
    """
    del model

    if not self._slots:
      raise RuntimeError(
        f"There was an error initializing contact sensor '{self.cfg.name}'"
      )

    for slot in self._slots:
      sensor = mj_model.sensor(slot.sensor_name)
      start = sensor.adr[0]
      dim = sensor.dim[0]
      slot.data_view = data.sensordata[:, start : start + dim]

    self._data = data
    self._device = device

    # 分配触地/滞空时间追踪张量 / Allocate air time state
    if self.cfg.track_air_time:
      n_envs = data.time.shape[0]
      n_primary = len(set(slot.primary_name for slot in self._slots))
      self._air_time_state = _AirTimeState(
        current_air_time=torch.zeros((n_envs, n_primary), device=device),
        last_air_time=torch.zeros((n_envs, n_primary), device=device),
        current_contact_time=torch.zeros((n_envs, n_primary), device=device),
        last_contact_time=torch.zeros((n_envs, n_primary), device=device),
        last_time=torch.zeros((n_envs,), device=device),
      )

    # 分配历史物理量滚动缓冲区 / Allocate history buffer
    if self.cfg.history_length > 0:
      n_envs = data.time.shape[0]
      n_primary = len(set(slot.primary_name for slot in self._slots))
      n_contacts = n_primary * self.cfg.num_slots
      h = self.cfg.history_length
      self._history_state = {}
      if "force" in self.cfg.fields:
        self._history_state["force"] = torch.zeros(
          (n_envs, n_contacts, h, 3), device=device
        )
      if "torque" in self.cfg.fields:
        self._history_state["torque"] = torch.zeros(
          (n_envs, n_contacts, h, 3), device=device
        )
      if "dist" in self.cfg.fields:
        self._history_state["dist"] = torch.zeros(
          (n_envs, n_contacts, h), device=device
        )

  def _compute_data(self) -> ContactData:
    """Compute structured contact data and attach air-time and history fields.

    计算结构化接触数据，并挂载触地时间统计与历史时序张量。
    """
    out = self._extract_sensor_data()
    if self._air_time_state is not None:
      out.current_air_time = self._air_time_state.current_air_time
      out.last_air_time = self._air_time_state.last_air_time
      out.current_contact_time = self._air_time_state.current_contact_time
      out.last_contact_time = self._air_time_state.last_contact_time
    if self._history_state is not None:
      out.force_history = self._history_state.get("force")
      out.torque_history = self._history_state.get("torque")
      out.dist_history = self._history_state.get("dist")
    return out

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Reset sensor cache, air-time state, and history buffer for specified envs.

    重置指定环境的滞空时间状态与历史接触缓存。
    """
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)

    # 重置滞空与触地时间 / Reset air time state
    if self._air_time_state is not None:
      self._air_time_state.current_air_time[env_ids] = 0.0
      self._air_time_state.last_air_time[env_ids] = 0.0
      self._air_time_state.current_contact_time[env_ids] = 0.0
      self._air_time_state.last_contact_time[env_ids] = 0.0
      if self._data is not None:
        self._air_time_state.last_time[env_ids] = self._data.time[env_ids]

    # 清空历史缓存 / Reset history state
    if self._history_state is not None:
      for buf in self._history_state.values():
        buf[env_ids] = 0.0

  def update(self, dt: float) -> None:
    """Update sensor states after a physics step.

    物理仿真推进一步后的后处理：更新滞空时间状态机与推进历史滚动缓冲区。
    """
    super().update(dt)
    if self._air_time_state is not None:
      self._update_air_time_tracking()
    if self._history_state is not None:
      self._update_history()

  def compute_first_contact(self, dt: float, abs_tol: float = 1.0e-8) -> torch.Tensor:
    """Returns [B, N] bool: True for contacts established within last dt seconds.

    检测初次触地事件（着陆点火时刻）：
    判定当前处于接触状态且触地时长不超过单个仿真时间步 dt。

    Args:
      dt: Policy/Simulation step time in seconds. / 决策/控制时间步长。
      abs_tol: Floating point tolerance. / 浮点收敛公差。

    Returns:
      布尔张量 [num_envs, num_primaries]，True 表示刚完成触地着陆。
    """
    if self._air_time_state is None:
      raise RuntimeError(
        f"Sensor '{self.cfg.name}' must have track_air_time=True "
        "to use compute_first_contact"
      )
    is_in_contact = self._air_time_state.current_contact_time > 0.0
    within_dt = self._air_time_state.current_contact_time < (dt + abs_tol)
    return is_in_contact & within_dt

  def compute_first_air(self, dt: float, abs_tol: float = 1.0e-8) -> torch.Tensor:
    """Returns [B, N] bool: True for contacts broken within last dt seconds.

    检测初次离地腾空事件（离地升空时刻）：
    判定当前处于腾空状态且腾空时长不超过单个仿真时间步 dt。

    Args:
      dt: Policy/Simulation step time in seconds. / 决策/控制时间步长。
      abs_tol: Floating point tolerance. / 浮点收敛公差。

    Returns:
      布尔张量 [num_envs, num_primaries]，True 表示刚离地离空。
    """
    if self._air_time_state is None:
      raise RuntimeError(
        f"Sensor '{self.cfg.name}' must have track_air_time=True "
        "to use compute_first_air"
      )
    is_in_air = self._air_time_state.current_air_time > 0.0
    within_dt = self._air_time_state.current_air_time < (dt + abs_tol)
    return is_in_air & within_dt

  def _extract_sensor_data(self) -> ContactData:
    """Extract raw sensor data from slots and concatenate along object dimension.

    从各传感器切片中提取原始张量，并沿主对象维度进行拼接打包。
    """
    if not self._slots:
      raise RuntimeError(f"Sensor '{self.cfg.name}' not initialized")

    field_chunks: dict[str, list[torch.Tensor]] = {f: [] for f in self.cfg.fields}

    for slot in self._slots:
      assert slot.data_view is not None
      field_dim = _CONTACT_DATA_DIMS[slot.field_name]
      raw = slot.data_view.view(slot.data_view.size(0), self.cfg.num_slots, field_dim)
      field_chunks[slot.field_name].append(raw)

    out = ContactData()
    for field, chunks in field_chunks.items():
      cat = torch.cat(chunks, dim=1)
      if cat.size(-1) == 1:
        cat = cat.squeeze(-1)
      setattr(out, field, cat)

    # 若需要，旋转力与力矩至全局世界坐标系 / Transform to global frame
    if self.cfg.global_frame and self.cfg.reduce != "netforce":
      out = self._transform_to_global_frame(out)

    return out

  def _transform_to_global_frame(self, data: ContactData) -> ContactData:
    """Rotate force/torque from contact frame to global frame.

    利用法向量与切向量构建正交基旋转矩阵，将接触坐标系下的力/力矩投影至全局世界坐标系：
    旋转矩阵基向量为 $[T_1, T_2, N]$，其中 $T_2 = N \times T_1$。
    """
    assert data.normal is not None and data.tangent is not None

    normal = data.normal
    tangent = data.tangent
    # 叉乘求取第二切向向量构造右手正交基 / Orthogonal tangent basis
    tangent2 = torch.cross(normal, tangent, dim=-1)
    R = torch.stack([tangent, tangent2, normal], dim=-1)

    has_contact = torch.norm(normal, dim=-1, keepdim=True) > 1e-8

    if data.force is not None:
      # R @ force_contact
      force_global = torch.einsum("...ij,...j->...i", R, data.force)
      data.force = torch.where(has_contact, force_global, data.force)

    if data.torque is not None:
      # R @ torque_contact
      torque_global = torch.einsum("...ij,...j->...i", R, data.torque)
      data.torque = torch.where(has_contact, torque_global, data.torque)

    return data

  def _update_air_time_tracking(self) -> None:
    """Update continuous contact time and air time state accumulators.

    更新连续触地与滞空计时器状态：
    通过时间戳差值累积计算当前接触时长与腾空时长，并在跃迁边沿更新上一周期的历史时长。
    """
    assert self._air_time_state is not None

    contact_data = self._extract_sensor_data()
    if contact_data.found is None or "found" not in self.cfg.fields:
      return

    assert self._data is not None
    current_time = self._data.time
    elapsed_time = current_time - self._air_time_state.last_time
    elapsed_time = elapsed_time.unsqueeze(-1)

    is_contact = contact_data.found > 0

    state = self._air_time_state
    is_first_contact = (state.current_air_time > 0) & is_contact
    is_first_detached = (state.current_contact_time > 0) & ~is_contact

    # 滞空时间累积与锁存
    state.last_air_time[:] = torch.where(
      is_first_contact,
      state.current_air_time + elapsed_time,
      state.last_air_time,
    )
    state.current_air_time[:] = torch.where(
      ~is_contact,
      state.current_air_time + elapsed_time,
      torch.zeros_like(state.current_air_time),
    )

    # 触地时间累积与锁存
    state.last_contact_time[:] = torch.where(
      is_first_detached,
      state.current_contact_time + elapsed_time,
      state.last_contact_time,
    )
    state.current_contact_time[:] = torch.where(
      is_contact,
      state.current_contact_time + elapsed_time,
      torch.zeros_like(state.current_contact_time),
    )

    state.last_time[:] = current_time

  def _update_history(self) -> None:
    """Roll history buffer and insert current contact data at index 0.

    滚动更新历史时序张量：将旧数据沿时间维循环右移一步 (`roll(1, dims=2)`)，
    并将当前物理时间步的新计算值插入索引 0 处。
    """
    assert self._history_state is not None

    contact_data = self._extract_sensor_data()

    if "force" in self._history_state and contact_data.force is not None:
      self._history_state["force"] = self._history_state["force"].roll(1, dims=2)
      self._history_state["force"][:, :, 0, :] = contact_data.force

    if "torque" in self._history_state and contact_data.torque is not None:
      self._history_state["torque"] = self._history_state["torque"].roll(1, dims=2)
      self._history_state["torque"][:, :, 0, :] = contact_data.torque

    if "dist" in self._history_state and contact_data.dist is not None:
      self._history_state["dist"] = self._history_state["dist"].roll(1, dims=2)
      self._history_state["dist"][:, :, 0] = contact_data.dist

  def _resolve_primary_names(
    self, entities: dict[str, Entity], match: ContactMatch
  ) -> list[str]:
    """Resolve regex pattern into a list of primary entity object names.

    将主对象的正则模式解析为实体内部具体几何体或刚体的全局名称列表。
    """
    if match.entity in (None, ""):
      result = (
        [match.pattern] if isinstance(match.pattern, str) else list(match.pattern)
      )
      return result

    if match.entity not in entities:
      raise ValueError(
        f"Primary entity '{match.entity}' not found. Available: {list(entities.keys())}"
      )
    ent = entities[match.entity]

    patterns = [match.pattern] if isinstance(match.pattern, str) else match.pattern

    if match.mode == "geom":
      _, names = ent.find_geoms(patterns)
    elif match.mode == "body":
      _, names = ent.find_bodies(patterns)
    elif match.mode == "subtree":
      _, names = ent.find_bodies(patterns)
      if not names:
        raise ValueError(
          f"Primary subtree pattern '{match.pattern}' matched no bodies in "
          f"'{match.entity}'"
        )
    else:
      raise ValueError("Primary mode must be one of {'geom','body','subtree'}")

    # 过滤黑名单排除项 / Filter excludes
    excludes = match.exclude
    if excludes:
      exclude_patterns = []
      exclude_exact = set()
      for exc in excludes:
        if any(c in exc for c in r".*+?[]{}()\|^$"):
          exclude_patterns.append(re.compile(exc))
        else:
          exclude_exact.add(exc)
      if exclude_exact:
        names = [n for n in names if n not in exclude_exact]
      if exclude_patterns:
        names = [n for n in names if not any(rx.search(n) for rx in exclude_patterns)]

    if not names:
      raise ValueError(
        f"Primary pattern '{match.pattern}' (after excludes) matched "
        f"no names in '{match.entity}'"
      )
    return names

  def _resolve_single_secondary(
    self,
    entities: dict[str, Entity],
    match: ContactMatch,
    policy: Literal["first", "any", "error"],
  ) -> str | None:
    """Resolve secondary match pattern into a single target name according to policy.

    根据次对象解析策略，将次对象正则解析为单一目标名称。
    """
    if policy == "any":
      return None

    if isinstance(match.pattern, tuple):
      raise ValueError(
        "Secondary must specify a single name (string). "
        "Use a single exact name or a regex that resolves to one name, "
        "or set secondary_policy='any' if you want no filter."
      )

    if match.entity in (None, ""):
      if match.mode not in {"geom", "body", "subtree"}:
        raise ValueError("Secondary mode must be one of {'geom','body','subtree'}")
      return match.pattern

    if match.entity not in entities:
      raise ValueError(
        f"Secondary entity '{match.entity}' not found. "
        f"Available: {list(entities.keys())}"
      )
    ent = entities[match.entity]

    if match.mode == "subtree":
      return match.pattern

    if match.mode == "geom":
      _, names = ent.find_geoms(match.pattern)
    elif match.mode == "body":
      _, names = ent.find_bodies(match.pattern)
    else:
      raise ValueError("Secondary mode must be one of {'geom','body','subtree'}")

    if not names:
      raise ValueError(
        f"Secondary pattern '{match.pattern}' matched nothing in '{match.entity}'"
      )

    if len(names) == 1 or policy == "first":
      return names[0]

    raise ValueError(
      f"Secondary pattern '{match.pattern}' matched multiple: {names}. "
      f"Be explicit or set secondary_policy='first' or 'any'."
    )

  def _add_contact_sensor_to_spec(
    self,
    scene_spec: mujoco.MjSpec,
    sensor_name: str,
    primary_name: str,
    secondary_name: str | None,
    field: str,
  ) -> None:
    """Add a single contact sensor element into the MuJoCo MjSpec.

    向 MuJoCo MjSpec 中插入具体的接触传感器定义：
    配置 intprm 参数（位掩码标志、规约模式及插槽数量）。
    """
    data_bits = 1 << _CONTACT_DATA_MAP[field]
    reduce_mode = _CONTACT_REDUCE_MAP[self.cfg.reduce]
    intprm = [data_bits, reduce_mode, self.cfg.num_slots]

    primary_entity = self.cfg.primary.entity
    if primary_entity and primary_entity != "":
      prefixed_primary = f"{primary_entity}/{primary_name}"
    else:
      prefixed_primary = primary_name

    kwargs: dict[str, Any] = {
      "name": sensor_name,
      "type": mujoco.mjtSensor.mjSENS_CONTACT,
      "objtype": _MODE_TO_OBJTYPE[self.cfg.primary.mode],
      "objname": prefixed_primary,
      "intprm": intprm,
    }

    if secondary_name is not None:
      assert self.cfg.secondary is not None
      secondary_entity = self.cfg.secondary.entity
      if secondary_entity and secondary_entity != "":
        prefixed_secondary = f"{secondary_entity}/{secondary_name}"
      else:
        prefixed_secondary = secondary_name
      kwargs["reftype"] = _MODE_TO_OBJTYPE[self.cfg.secondary.mode]
      kwargs["refname"] = prefixed_secondary

    if self.cfg.debug:

      def _ename(v):
        return getattr(v, "name", str(v))

      objtype_name = _ename(kwargs["objtype"]).removeprefix("mjOBJ_")
      reftype_val = kwargs.get("reftype")
      refname_val = kwargs.get("refname")
      reftype_name = (
        _ename(reftype_val).removeprefix("mjOBJ_")
        if reftype_val is not None
        else "<any>"
      )

      ref_str = "<any>" if refname_val is None else f"{reftype_name}:{refname_val}"

      print(
        "Adding contact sensor\n"
        f"  name    : {sensor_name}\n"
        f"  object  : {objtype_name}:{kwargs['objname']}\n"
        f"  ref     : {ref_str}\n"
        f"  field   : {field}  bits=0b{intprm[0]:b}\n"
        f"  reduce  : {self.cfg.reduce}  num_slots={self.cfg.num_slots}"
      )

    scene_spec.add_sensor(**kwargs)
