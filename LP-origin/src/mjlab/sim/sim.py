"""MuJoCo and Warp physical simulation interface with CUDA Graph capture.

基于 MuJoCo 与 NVIDIA Warp 的 GPU 加速物理仿真接口与 CUDA Graph 捕获执行器：
- ``MujocoCfg``: 底层物理积分器、求解器算法、摩擦锥与接触约束参数配置；
- ``SimulationCfg``: 向量化仿真参数（多环境接触缓冲区、约束容量上限、NaN 卫士）；
- ``Simulation``: 核心多环境仿真调度器，支持 CUDA Graph 零开销重放、域随机化字段动态平铺重捕获、
  以及集成了 BVH 重建、相机离线渲染与光追测距的统一感应流水线 (`sense()`)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp

from mjlab.managers.event_manager import RecomputeLevel
from mjlab.sim.randomization import expand_model_fields
from mjlab.sim.sim_data import TorchArray, WarpBridge
from mjlab.utils.nan_guard import NanGuard, NanGuardCfg

if TYPE_CHECKING:
  from mjlab.sensor.sensor_context import SensorContext

# Type aliases for better IDE support while maintaining runtime compatibility
# At runtime, WarpBridge wraps the actual MJWarp objects.
# 静态类型检查时映射至 mjwarp 原生类型；运行时由 WarpBridge 包装提供零拷贝 PyTorch 视图
if TYPE_CHECKING:
  ModelBridge = mjwarp.Model
  DataBridge = mjwarp.Data
else:
  ModelBridge = WarpBridge
  DataBridge = WarpBridge

# Minimum CUDA driver version supported for conditional CUDA graphs.
# 支持条件 CUDA Graph 捕获的最低显卡驱动版本号 (CUDA 12.4+)
_GRAPH_CAPTURE_MIN_DRIVER = (12, 4)

# MuJoCo 求解器与约束参数枚举映射字典
_JACOBIAN_MAP = {
  "auto": mujoco.mjtJacobian.mjJAC_AUTO,
  "dense": mujoco.mjtJacobian.mjJAC_DENSE,
  "sparse": mujoco.mjtJacobian.mjJAC_SPARSE,
}
_CONE_MAP = {
  "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC,
  "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
}
_INTEGRATOR_MAP = {
  "euler": mujoco.mjtIntegrator.mjINT_EULER,
  "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
}
_SOLVER_MAP = {
  "newton": mujoco.mjtSolver.mjSOL_NEWTON,
  "cg": mujoco.mjtSolver.mjSOL_CG,
  "pgs": mujoco.mjtSolver.mjSOL_PGS,
}


@dataclass
class MujocoCfg:
  """Configuration for MuJoCo simulation parameters.

  MuJoCo 底层物理模拟与数值求解超参数配置：
  包含时间步长、数值积分器类型、摩擦力锥、线性互补与牛顿求解器迭代次数、容差及连续碰撞检测 (CCD)。
  """

  # Integrator settings. / 数值积分器设定
  timestep: float = 0.002
  """Simulation timestep in seconds. / 物理仿真步长 (秒)，默认 2ms (500Hz)。"""
  integrator: Literal["euler", "implicitfast"] = "implicitfast"
  """Numerical integrator. / 积分器算法：'euler' (半隐式欧拉) 或 'implicitfast' (隐式快速积分)。"""

  # Friction settings. / 接触摩擦力模型设定
  impratio: float = 1.0
  """Impedance ratio between normal and tangential directions. / 法向与切向阻抗比值。"""
  cone: Literal["pyramidal", "elliptic"] = "pyramidal"
  """Friction cone type. / 摩擦锥几何模型：多面体金字塔 ('pyramidal') 或光滑椭圆锥 ('elliptic')。"""

  # Solver settings. / 约束求解器参数
  jacobian: Literal["auto", "dense", "sparse"] = "auto"
  """Jacobian matrix representation. / 雅可比矩阵存储结构：自动、稠密或稀疏。"""
  solver: Literal["newton", "cg", "pgs"] = "newton"
  """Constraint solver algorithm. / 约束优化算法：牛顿法 ('newton')、共轭梯度法 ('cg') 或投影高斯-赛德尔法 ('pgs')。"""
  iterations: int = 100
  """Maximum solver iterations. / 主求解器最大迭代步数。"""
  tolerance: float = 1e-8
  """Solver termination residual tolerance. / 主求解器残差收敛阈值。"""
  ls_iterations: int = 50
  """Maximum line search iterations. / 线搜索最大迭代步数。"""
  ls_tolerance: float = 0.01
  """Line search convergence tolerance. / 线搜索收敛公差。"""
  ccd_iterations: int = 50
  """Maximum continuous collision detection iterations. / 连续碰撞检测 (CCD) 最大迭代步数。"""

  # Other. / 重力与高级碰撞标志
  gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
  """Gravity acceleration vector (x, y, z) in m/s^2. / 重力加速度向量 (m/s^2)。"""
  multiccd: bool = False
  """Enable multi-contact continuous collision detection. / 是否开启多重连续碰撞检测。"""

  def apply(self, model: mujoco.MjModel) -> None:
    """Apply configuration settings to a compiled MjModel.

    将 Python 配置参数注入已编译的原生 C 结构体 ``mujoco.MjModel``。
    """
    model.opt.jacobian = _JACOBIAN_MAP[self.jacobian]
    model.opt.cone = _CONE_MAP[self.cone]
    model.opt.integrator = _INTEGRATOR_MAP[self.integrator]
    model.opt.solver = _SOLVER_MAP[self.solver]
    model.opt.timestep = self.timestep
    model.opt.impratio = self.impratio
    model.opt.gravity[:] = self.gravity
    model.opt.iterations = self.iterations
    model.opt.tolerance = self.tolerance
    model.opt.ls_iterations = self.ls_iterations
    model.opt.ls_tolerance = self.ls_tolerance
    model.opt.ccd_iterations = self.ccd_iterations
    if self.multiccd:
      model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_MULTICCD


@dataclass(kw_only=True)
class SimulationCfg:
  """Configuration for parallel multi-world simulation and memory buffers.

  并行多世界向量化仿真环境与内存池分配配置：
  定义 GPU 接触点缓冲区上限、拉格朗日约束数组容量、线搜索并行化以及 NaN 卫士。
  """

  nconmax: int | None = None
  """Number of contacts to allocate per world. / 单个世界分配的最大接触点数量。

  Contacts exist in large heterogenous arrays: one world may have more than nconmax
  contacts. If None, a heuristic value is used.
  接触信息统一在异构全局数组中分配，若为 None 则采用 MuJoCo Warp 内置启发式预估。
  """
  njmax: int | None = None
  """Number of constraints to allocate per world. / 单个世界分配的最大约束行数上限。

  Constraint arrays are batched by world: no world may have more than njmax
  constraints. If None, a heuristic value is used.
  约束数组按环境分块；任意单环境约束行数不得溢出 njmax。若为 None 则采用启发式。
  """
  ls_parallel: bool = True  # Boosts perf quite noticeably.
  """Enable parallel line search in Warp Newton solver. / 是否在 Warp 牛顿求解器中开启并行线搜索（显著提升性能）。"""
  contact_sensor_maxmatch: int = 64
  """Maximum matching contacts per sensor. / 单个接触传感器最大可记录的碰撞点匹配数。"""
  mujoco: MujocoCfg = field(default_factory=MujocoCfg)
  """MuJoCo low-level solver configuration. / MuJoCo 物理求解器参数。"""
  nan_guard: NanGuardCfg = field(default_factory=NanGuardCfg)
  """Configuration for numerical NaN/Inf detection guard. / 数值溢出与 NaN 卫士监控配置。"""


class Simulation:
  """GPU-accelerated MuJoCo simulation powered by MJWarp.

  基于 MJWarp 的 GPU 全并行物理仿真管理器：

  CUDA Graph Capture / CUDA 图捕获机制：
  ------------------------------------
  在支持内存池 (mempool) 且驱动版本达标 (CUDA 12.4+) 的设备上，仿真器会自动将
  ``step()``、``forward()``、``reset()`` 以及 ``sense()`` 操作序列捕获为静态 CUDA 图。
  图捕获记录了全部 GPU 内核流及其固定内存物理地址，后续推进只需一次单点内核发射即可
  在 GPU 硬件调度器中完整重放，彻底消除 Python/C++ 频繁发射核函数带来的 CPU 调度开销。

  **注意事项 (Important)**:
  捕获的静态 CUDA 图强绑定捕获瞬间的 GPU 数组指针。如果在仿真运行中由于域随机化
  (例如调用 ``expand_model_fields()``) 重新分配了模型张量，静态图仍将访问旧内存，
  导致新赋值被静默忽略。``expand_model_fields()`` 会自动触发 ``create_graph()``
  重建图；外部任何直接替换模型数组的代码必须显式调用 ``create_graph()``。
  """

  def __init__(
    self, num_envs: int, cfg: SimulationCfg, model: mujoco.MjModel, device: str
  ):
    """Initialize the multi-environment simulation.

    初始化向量化并行物理仿真环境。

    Args:
      num_envs: Number of parallel simulation instances (worlds). / 并行环境数量。
      cfg: Simulation and solver configuration. / 仿真与求解器配置项。
      model: Compiled MuJoCo C model. / 已编译的底层 MuJoCo 原生模型结构体。
      device: Target compute device (e.g. 'cuda:0' or 'cpu'). / 目标计算设备字符串。
    """
    self.cfg = cfg
    self.device = device
    self.wp_device = wp.get_device(self.device)
    self.num_envs = num_envs
    self._default_model_fields: dict[str, torch.Tensor] = {}
    self._expanded_fields: set[str] = set()

    # 编译原生 MuJoCo 模型与数据结构 / MuJoCo model and data
    self._mj_model = model
    cfg.mujoco.apply(self._mj_model)
    self._mj_data = mujoco.MjData(model)
    mujoco.mj_forward(self._mj_model, self._mj_data)

    # 实例化 MJWarp GPU 端模型与多世界数据 / MJWarp model and data
    with wp.ScopedDevice(self.wp_device):
      self._wp_model = mjwarp.put_model(self._mj_model)
      self._wp_model.opt.ls_parallel = cfg.ls_parallel
      self._wp_model.opt.contact_sensor_maxmatch = cfg.contact_sensor_maxmatch

      self._wp_data = mjwarp.put_data(
        self._mj_model,
        self._mj_data,
        nworld=self.num_envs,
        nconmax=self.cfg.nconmax,
        njmax=self.cfg.njmax,
      )

      # 重置掩码张量 / Reset mask arrays
      self._reset_mask_wp = wp.zeros(num_envs, dtype=bool)
      self._reset_mask = TorchArray(self._reset_mask_wp)

    # 封装 WarpBridge 桥接器 / Wrap bridges for PyTorch zero-copy access
    self._model_bridge = WarpBridge(self._wp_model, nworld=self.num_envs)
    self._data_bridge = WarpBridge(self._wp_data)
    self._sensor_context: SensorContext | None = None

    # 检测并执行 CUDA 图捕获 / Conditional CUDA Graph capture
    self.use_cuda_graph = self._should_use_cuda_graph()
    self.create_graph()

    # 初始化数值 NaN 监控守卫 / Nan guard
    self.nan_guard = NanGuard(cfg.nan_guard, self.num_envs, self._mj_model)

  def create_graph(self) -> None:
    """Capture CUDA graphs for step, forward, and reset operations.

    捕获用于物理步进 (step)、前向运动学 (forward)、重置 (reset) 与感知 (sense) 的 CUDA 图。
    当模型属性数组被重新分配替换后必须重调用此方法更新指针地址。
    在 CPU 模式或未开启 mempool 的系统上此方法自动跳过。
    """
    self.step_graph = None
    self.forward_graph = None
    self.reset_graph = None
    self.sense_graph = None
    if self.use_cuda_graph:
      with wp.ScopedDevice(self.wp_device):
        # 捕获物理推进 step() 图 / Capture physics step graph
        with wp.ScopedCapture() as capture:
          mjwarp.step(self.wp_model, self.wp_data)
        self.step_graph = capture.graph

        # 捕获前向运动学 forward() 图 / Capture forward kinematics graph
        with wp.ScopedCapture() as capture:
          mjwarp.forward(self.wp_model, self.wp_data)
        self.forward_graph = capture.graph

        # 捕获局部重置 reset_data() 图 / Capture environment reset graph
        with wp.ScopedCapture() as capture:
          mjwarp.reset_data(self.wp_model, self.wp_data, reset=self._reset_mask_wp)
        self.reset_graph = capture.graph

        # 如果存在传感器上下文且光追无时间周期动态跳步，则捕获感知流水线图 / Capture sense graph
        if self._sensor_context is not None:
          has_periodic_raycast = any(
            sensor.cfg.update_period > 0.0
            for sensor in self._sensor_context.raycast_sensors
          )
          if not has_periodic_raycast:
            with wp.ScopedCapture() as capture:
              self._sense_kernel()
            self.sense_graph = capture.graph

  # Properties. / 核心属性访问器

  @property
  def mj_model(self) -> mujoco.MjModel:
    """Compiled C MuJoCo model. / 底层原生 C MuJoCo 模型。"""
    return self._mj_model

  @property
  def mj_data(self) -> mujoco.MjData:
    """Compiled C MuJoCo data. / 底层原生 C MuJoCo 单环境数据。"""
    return self._mj_data

  @property
  def wp_model(self) -> mjwarp.Model:
    """GPU Warp model data structure. / GPU 端 Warp 模型数据结构。"""
    return self._wp_model

  @property
  def wp_data(self) -> mjwarp.Data:
    """GPU Warp multi-world data structure. / GPU 端 Warp 向量化多环境状态数据结构。"""
    return self._wp_data

  @property
  def data(self) -> "DataBridge":
    """Zero-copy PyTorch bridge to Warp simulation data. / 零拷贝 PyTorch 仿真状态张量桥接器。"""
    return cast("DataBridge", self._data_bridge)

  @property
  def model(self) -> "ModelBridge":
    """Zero-copy PyTorch bridge to Warp simulation model. / 零拷贝 PyTorch 模型参数张量桥接器。"""
    return cast("ModelBridge", self._model_bridge)

  @property
  def default_model_fields(self) -> dict[str, torch.Tensor]:
    """Default values for expanded model fields, used in domain randomization.

    模型默认初始参数快照字典（用于域随机化采样时的基准值复位）。
    """
    return self._default_model_fields

  @property
  def expanded_fields(self) -> set[str]:
    """Names of model fields that have been expanded for per-env DR.

    已沿世界维度扩展为各环境独立数组的模型属性名称集合。
    """
    return self._expanded_fields

  # Methods. / 物理仿真控制与域随机化方法

  def expand_model_fields(self, fields: tuple[str, ...]) -> None:
    """Expand model fields to support per-environment parameters.

    将指定的模型字段沿世界维度平铺扩展为多世界张量，支持环境独立的域随机化：
    重新分配内存后，自动同步更新传感器上下文并重新捕获 CUDA 图。

    Args:
      fields: Tuple of model field names to expand. / 需要扩展的模型属性字段名称元组。
    """
    if not fields:
      return

    invalid_fields = [f for f in fields if not hasattr(self._mj_model, f)]
    if invalid_fields:
      raise ValueError(f"Fields not found in model: {invalid_fields}")

    # 调用 Warp 平铺内核扩展数组维度 / Expand fields in Warp model
    expand_model_fields(self._wp_model, self.num_envs, list(fields))
    self._expanded_fields.update(fields)
    self._model_bridge.clear_cache()

    # 重新构建传感器几何与光线缓存 / Recreate sensor context
    if self._sensor_context is not None:
      self._sensor_context.recreate(self._mj_model, self._expanded_fields)

    # 重新捕获 CUDA 图以绑定新分配的 GPU 显存物理地址
    # Field expansion allocates new arrays and replaces them via setattr. The
    # CUDA graph captured the old memory addresses, so we must recreate it.
    self.create_graph()

  def get_default_field(self, field: str) -> torch.Tensor:
    """Get the default value for a model field, caching for reuse.

    获取指定模型字段未施加域随机化前的原始默认参数张量（从 C MjModel 中提取并缓存）。

    Returns the original values from the C MuJoCo model (mj_model), obtained
    from the final compiled scene spec before any randomization is applied.
    Not to be confused with the GPU Warp model (wp_model) which may have
    randomized values.
    """
    if field not in self._default_model_fields:
      if not hasattr(self._mj_model, field):
        raise ValueError(f"Field '{field}' not found in model")
      model_field = getattr(self.model, field)
      default_value = getattr(self._mj_model, field)
      self._default_model_fields[field] = torch.as_tensor(
        default_value, dtype=model_field.dtype, device=self.device
      ).clone()
    return self._default_model_fields[field]

  def recompute_constants(self, level: RecomputeLevel) -> None:
    """Recompute derived model constants after domain randomization.

    在域随机化修改质量、惯量或偏置后，重新计算派生的动力学常数。

    Args:
      level: Which constants to recompute. ``set_const`` is the most
        expensive (covers body_mass changes), ``set_const_0`` covers
        qpos0/body_inertia/dof_armature changes, and ``set_const_fixed``
        is the cheapest (covers body_gravcomp changes).
        重计算级别：``set_const`` 开销最大（质量变化）；``set_const_0`` 覆盖关节初始位姿/惯量矩阵/转子电枢；
        ``set_const_fixed`` 最轻量（重力补偿参数）。
    """
    fn = getattr(mjwarp, level.name)
    with wp.ScopedDevice(self.wp_device):
      fn(self._wp_model, self._wp_data)

  def forward(self) -> None:
    """Compute forward kinematics and dynamics without advancing time.

    计算当前位姿下的前向运动学、接触检测与加速度，不推进一步长。
    若可用则重放 forward CUDA 图，否则执行 Warp forward 内核。
    """
    with wp.ScopedDevice(self.wp_device):
      if self.use_cuda_graph and self.forward_graph is not None:
        wp.capture_launch(self.forward_graph)
      else:
        mjwarp.forward(self.wp_model, self.wp_data)

  def step(self) -> None:
    """Advance simulation by one timestep using Warp physics solver.

    在所有并行环境中推进一步物理仿真（受到 NaN 卫士监控保护）：
    若 CUDA 图有效则直接重放 step 图，消除核函数发射开销。
    """
    with wp.ScopedDevice(self.wp_device):
      with self.nan_guard.watch(self.data):
        if self.use_cuda_graph and self.step_graph is not None:
          wp.capture_launch(self.step_graph)
        else:
          mjwarp.step(self.wp_model, self.wp_data)

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    """Reset physical simulation states for specified environments.

    重置指定环境的物理状态变量（接触、力和加速度）：

    Args:
      env_ids: Environment indices to reset. If None, resets all environments.
        需要重置的环境索引张量。若为 None 则全部重置。
    """
    with wp.ScopedDevice(self.wp_device):
      if env_ids is None:
        self._reset_mask.fill_(True)
      else:
        self._reset_mask.fill_(False)
        self._reset_mask[env_ids] = True

      if self.use_cuda_graph and self.reset_graph is not None:
        wp.capture_launch(self.reset_graph)
      else:
        mjwarp.reset_data(self.wp_model, self.wp_data, reset=self._reset_mask_wp)

  def set_sensor_context(self, ctx: SensorContext) -> None:
    """Wire a SensorContext for camera/raycast sensing.

    绑定相机渲染与光线投射感知上下文 (SensorContext)，并自动重新捕获包含感应核函数的 CUDA 图。
    """
    self._sensor_context = ctx
    self.create_graph()

  def sense(self, dt: float | None = None) -> None:
    """Execute the sense pipeline: prepare -> graph -> finalize.

    执行统一感知更新流水线：准备阶段 -> 图重放/感应内核 -> 结果解包与收尾。
    在一次统一调用中执行 BVH 动态层次包围盒重修、离线相机光栅化/光线追踪以及多组激光测距。
    """
    if self._sensor_context is None:
      return

    ctx = self._sensor_context
    ctx.prepare()

    with wp.ScopedDevice(self.wp_device):
      if self.use_cuda_graph and self.sense_graph is not None:
        wp.capture_launch(self.sense_graph)
      else:
        self._sense_kernel(dt=dt)

    ctx.finalize()

  # Private methods. / 内部私有感知内核与环境检测逻辑

  def _sense_kernel(self, dt: float | None = None) -> None:
    """GPU kernel sequence for sensing (captured in sense_graph).

    GPU 端感知处理内核序列（包含在 sense_graph 捕获范围内）：
    1. 动态重修层次包围盒 (BVH Refit)；
    2. 执行相机离线渲染与 RGB 像素解包；
    3. 并行触发所有挂载的光线投射传感器测距内核。
    """
    assert self._sensor_context is not None
    ctx = self._sensor_context
    rc = ctx.render_context

    # 1. 重修 BVH 树 / Refit bounding volume hierarchy
    mjwarp.refit_bvh(self.wp_model, self.wp_data, rc)

    # 2. 相机渲染 / Camera rasterization & color unpack
    if ctx.has_cameras:
      mjwarp.render(self.wp_model, self.wp_data, rc)
      ctx.unpack_rgb()

    # 3. 激光测距传感器内核 / Raycast sensor kernels
    for sensor in ctx.raycast_sensors:
      sensor.raycast_kernel(rc=rc, dt=dt)

  def _should_use_cuda_graph(self) -> bool:
    """Determine if CUDA graphs can be used based on device and driver version.

    根据当前物理设备能力、显存内存池支持情况以及显卡驱动版本，判定是否可安全开启 CUDA 图捕获。
    """
    if not self.wp_device.is_cuda:
      return False

    driver_ver = wp.context.runtime.driver_version
    has_mempool = wp.is_mempool_enabled(self.wp_device)

    if driver_ver is None:
      print("[WARNING] CUDA Graphs disabled: driver version unavailable")
      return False

    if has_mempool and driver_ver >= _GRAPH_CAPTURE_MIN_DRIVER:
      return True

    reasons = []
    if not has_mempool:
      reasons.append("mempool disabled")
    if driver_ver < _GRAPH_CAPTURE_MIN_DRIVER:
      reasons.append(f"driver {driver_ver[0]}.{driver_ver[1]} < 12.4")
    print(f"[WARNING] CUDA Graphs disabled: {', '.join(reasons)}")
    return False
