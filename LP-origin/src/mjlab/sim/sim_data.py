"""Bridge for seamless PyTorch-Warp interoperability with zero-copy memory sharing.

基于零拷贝共享内存的 PyTorch 与 NVIDIA Warp 无缝互操作桥接层：
- 自动将 Warp GPU 原生数组包装为兼容 PyTorch 的张量代理对象；
- 保持物理显存指针零拷贝共享，消除数据往返搬运开销；
- 深度兼容 CUDA Stream 与 CUDA Graph 捕获；
- ``TorchArray``: 行为等同于 ``torch.Tensor`` 的零拷贝 Warp 数组代理；
- ``WarpBridge``: 自动解包与多层嵌套代理包装器，严格防范指针意外重分配破坏 CUDA 图。
"""

from typing import Any, Dict, Generic, Optional, Tuple, TypeVar

import torch
import warp as wp

T = TypeVar("T")


class TorchArray:
  """Warp array that behaves like a torch.Tensor with shared memory.

  与底层 Warp 数组共享显存地址的 PyTorch 张量代理对象：
  - 内部利用 ``wp.to_torch(wp_array)`` 实现零拷贝映射；
  - 自动绑定 Warp 所在的 CUDA 外部流 (ExternalStream)，避免流并发数据竞争；
  - 支持多环境单例广播展开 (`expand((nworld, ...))`)；
  - 实现 ``__torch_function__`` 协议拦截所有原生 PyTorch 算子，自动解包底层张量；
  - 重载全部算术与比较运算符。
  """

  def __init__(self, wp_array: wp.array, nworld: int | None = None) -> None:
    """Initialize the tensor proxy with a Warp array.

    使用 Warp 数组初始化张量代理。

    Args:
      wp_array: Underlying Warp array. / 底层 Warp 数组。
      nworld: Total simulation environments for dimension expansion if broadcasted.
        多世界并行环境总数（用于沿世界维广播展开单例张量）。
    """
    self._wp_array = wp_array
    # Workaround for Warp bug: wp.to_torch fails on empty CPU arrays.
    # 规避 Warp 对尺寸为 0 的 CPU 数组转换报错的缺陷
    if wp_array.device.is_cpu and wp_array.size == 0:  # type: ignore[union-attr]
      self._tensor = torch.zeros(
        wp_array.shape, dtype=wp.dtype_to_torch(wp_array.dtype)
      )
    else:
      self._tensor = wp.to_torch(wp_array)

    # 若为跨世界共享参数（步长为 0 且首维为 1），沿首维展开为多世界视图
    if (
      nworld is not None
      and nworld > 1
      and len(self._tensor.shape) > 0
      and self._tensor.stride(0) == 0
      and self._tensor.shape[0] == 1
    ):
      new_shape = (nworld,) + self._tensor.shape[1:]
      self._tensor = self._tensor.expand(new_shape)

    self._is_cuda = not self._wp_array.device.is_cpu  # type: ignore
    self._torch_stream = self._setup_stream()

  def _setup_stream(self) -> Optional[torch.cuda.Stream]:
    """Setup appropriate stream for the device.

    为当前设备配置同步 CUDA 流，使 PyTorch 操作与 Warp 任务流保持时序一致。
    """
    if not self._is_cuda:
      return None

    try:
      warp_stream = wp.get_stream(self._wp_array.device)
      return torch.cuda.ExternalStream(warp_stream.cuda_stream)
    except Exception as e:
      # Fallback to default stream if external stream creation fails.
      # 若创建外部流失败，回退至当前设备默认流
      print(f"Warning: Could not create external stream: {e}")
      return torch.cuda.current_stream(self._tensor.device)

  @property
  def wp_array(self) -> wp.array:
    """Access the underlying Warp array. / 访问底层原生 Warp 数组。"""
    return self._wp_array

  def __repr__(self) -> str:
    """Return string representation of the underlying tensor. / 返回底层张量字符串表示。"""
    return repr(self._tensor)

  def __getitem__(self, idx: Any) -> Any:
    """Get item(s) from the tensor using standard indexing. / 标准索引切片获取。"""
    return self._tensor[idx]

  def __setitem__(self, idx: Any, value: Any) -> None:
    """Set item(s) in the tensor using standard indexing.

    标准索引切片写入（在专属 CUDA 流中执行以保证与物理内核同步）。
    """
    if self._is_cuda and self._torch_stream is not None:
      with torch.cuda.stream(self._torch_stream):
        self._tensor[idx] = value
    else:
      self._tensor[idx] = value

  def __getattr__(self, name: str) -> Any:
    """Delegate attribute access to the underlying tensor. / 将属性访问委托给底层 PyTorch 张量。"""
    return getattr(self._tensor, name)

  @classmethod
  def __torch_function__(
    cls,
    func: Any,
    types: Tuple[type, ...],
    args: Tuple[Any, ...] = (),
    kwargs: Optional[Dict[str, Any]] = None,
  ) -> Any:
    """Intercept torch.* function calls to unwrap TorchArray objects.

    拦截所有 torch 算子调用（如 torch.sum, torch.matmul 等），
    自动递归解包所有 TorchArray 为底层真实的 torch.Tensor。
    """
    if kwargs is None:
      kwargs = {}

    # Only intercept when at least one argument is our proxy.
    # 仅当至少有一个参数为本类代理对象时执行拦截
    if not any(issubclass(t, cls) for t in types):
      return NotImplemented

    def _unwrap(x: Any) -> Any:
      """Unwrap TorchArray objects to their underlying tensors. / 解包为底层张量。"""
      return x._tensor if isinstance(x, cls) else x

    # Unwrap all TorchArray objects in args and kwargs.
    # 解包 args 与 kwargs 中的全部 TorchArray
    unwrapped_args = tuple(_unwrap(arg) for arg in args)
    unwrapped_kwargs = {k: _unwrap(v) for k, v in kwargs.items()}

    return func(*unwrapped_args, **unwrapped_kwargs)

  # Arithmetic operators. / 算术运算符重载

  def __add__(self, other: Any) -> Any:
    return self._tensor + other

  def __radd__(self, other: Any) -> Any:
    return other + self._tensor

  def __sub__(self, other: Any) -> Any:
    return self._tensor - other

  def __rsub__(self, other: Any) -> Any:
    return other - self._tensor

  def __mul__(self, other: Any) -> Any:
    return self._tensor * other

  def __rmul__(self, other: Any) -> Any:
    return other * self._tensor

  def __truediv__(self, other: Any) -> Any:
    return self._tensor / other

  def __rtruediv__(self, other: Any) -> Any:
    return other / self._tensor

  def __pow__(self, other: Any) -> Any:
    return self._tensor**other

  def __rpow__(self, other: Any) -> Any:
    return other**self._tensor

  def __neg__(self) -> Any:
    return -self._tensor

  def __pos__(self) -> Any:
    return +self._tensor

  def __abs__(self) -> Any:
    return abs(self._tensor)

  # Comparison operators. / 比较运算符重载

  def __eq__(self, other: Any) -> Any:
    return self._tensor == other

  def __ne__(self, other: Any) -> Any:
    return self._tensor != other

  def __lt__(self, other: Any) -> Any:
    return self._tensor < other

  def __le__(self, other: Any) -> Any:
    return self._tensor <= other

  def __gt__(self, other: Any) -> Any:
    return self._tensor > other

  def __ge__(self, other: Any) -> Any:
    return self._tensor >= other


def _contains_warp_arrays(obj: Any) -> bool:
  """Check if an object or its attributes contain any Warp arrays.

  检查目标对象本身或其内部公共属性中是否包含任何 Warp 数组。
  """
  if isinstance(obj, wp.array):
    return True

  # Check if it's a struct-like object with attributes
  # 检查结构体类对象的非私有属性
  if hasattr(obj, "__dict__"):
    return any(
      isinstance(getattr(obj, attr), wp.array)
      for attr in dir(obj)
      if not attr.startswith("_")
    )

  return False


class WarpBridge(Generic[T]):
  """Wraps mjwarp objects to expose Warp arrays as PyTorch tensors.

  封装 MJWarp 结构体，将内部 Warp 数组无感知呈现为 PyTorch 张量代理：
  - 访问结构体属性时，自动将 Warp 数组包装为 ``TorchArray`` 并缓存；
  - 递归代理包装包含嵌套数组的子结构体；
  - **重要安全屏障 (CUDA Graph Safety)**：本包装器为只读属性代理，
    严禁直接重新赋值属性（如 ``obj.field = new_arr`` 将抛出 AttributeError），
    必须通过原地切片写入（如 ``obj.field[:] = val``），防止物理显存地址发生漂移导致已捕获的 CUDA 图失效。
  """

  def __init__(self, struct: T, nworld: int | None = None) -> None:
    """Initialize WarpBridge wrapper.

    初始化 Warp 结构体桥接器。

    Args:
      struct: Target MJWarp model or data object. / 目标 MJWarp 结构体。
      nworld: Total simulation worlds. / 仿真环境总数。
    """
    object.__setattr__(self, "_struct", struct)
    object.__setattr__(self, "_wrapped_cache", {})
    object.__setattr__(self, "_nworld", nworld)

  def __getattr__(self, name: str) -> Any:
    """Get attribute from the wrapped data, wrapping Warp arrays as TorchArray.

    获取被包装结构体的属性；若是 Warp 数组自动转为 TorchArray 并加入缓存。
    """
    # Check cache first to avoid recreating wrappers.
    # 优先查阅缓存，避免频繁创建代理开销
    if name in self._wrapped_cache:
      return self._wrapped_cache[name]

    val = getattr(self._struct, name)

    # 封装原生 Warp 数组为 TorchArray / Wrap Warp arrays
    if isinstance(val, wp.array):
      wrapped = TorchArray(val, nworld=self._nworld)
      self._wrapped_cache[name] = wrapped
      return wrapped

    # 递归包装包含 Warp 数组的嵌套子结构体 / Recursively wrap nested structures
    if _contains_warp_arrays(val):
      wrapped = WarpBridge(val, nworld=self._nworld)
      self._wrapped_cache[name] = wrapped
      return wrapped

    return val

  def __setattr__(self, name: str, value: Any) -> None:
    """Prevent attribute setting to maintain CUDA graph safety.

    拦截直接属性重绑定，捍卫 CUDA 图静态指针安全：
    必须使用原地切片赋值 ``obj.field[:] = value``。
    """
    raise AttributeError(
      f"Cannot set attribute '{name}' on WarpBridge. "
      f"This wrapper is read-only to preserve memory addresses for CUDA graphs. "
      f"Use in-place operations instead: obj.{name}[:] = value"
    )

  def __repr__(self) -> str:
    """Return string representation of the wrapped struct. / 返回包装结构体字符串表示。"""
    return f"WarpBridge({repr(self._struct)})"

  @property
  def struct(self) -> T:
    """Access the underlying wrapped struct. / 获取底层原生结构体引用。"""
    return self._struct

  def clear_cache(self) -> None:
    """Clear the wrapped cache to force re-wrapping of arrays.

    清空已包装的属性缓存，强制重新包装。
    在调用 ``expand_model_fields()`` 等重新分配底层数组的操作后必须调用此方法。
    """
    object.__setattr__(self, "_wrapped_cache", {})
