"""Model field expansion utilities for batched/parallelized simulation in Warp.

基于 NVIDIA Warp 的多环境批处理仿真模型字段扩展工具：
在向量化并行仿真中，部分模型属性（如摩擦力、刚度、质量或阻尼等参数）需要从单环境维度
扩展（平铺/广播）为支持多世界 (`nworld`) 的独立数组，以便支持各环境独立的域随机化 (Domain Randomization)。
"""

from typing import Any

import mujoco_warp as mjwarp
import warp as wp

# Ref: https://github.com/newton-physics/newton/blob/640095cbe1914d43e9158ec71264a0eb7272fc15/newton/_src/solvers/mujoco/solver_mujoco.py#L2587-L2612


@wp.kernel(module="unique")
def repeat_array_kernel(
  src: wp.array(dtype=Any),  # type: ignore
  nelems_per_world: int,
  dst: wp.array(dtype=Any),  # type: ignore
):
  """Warp GPU kernel to repeat/tile source array across multiple worlds.

  Warp GPU 并行内核：将源数组数据在目标数组中按世界维度循环平铺复制。
  每个线程负责目标展平数组中的一个元素。
  """
  tid = wp.tid()
  # 计算当前元素在单世界源数组中的对应索引 / Compute source index modulo world size
  src_idx = tid % nelems_per_world  # type: ignore[operator]
  dst[tid] = src[src_idx]


def expand_model_fields(
  model: mjwarp.Model,
  nworld: int,
  fields_to_expand: list[str],
) -> None:
  """Expand specific fields in a mujoco_warp.Model to support per-world randomization.

  将 `mujoco_warp.Model` 中的指定字段沿世界维度扩展，支持各环境独立的域随机化：
  如果 `nworld == 1` 则直接跳过；否则将选定字段数组的第一维重塑为 `nworld` 并启动 GPU 内核平铺数据。

  Args:
    model: The MuJoCo Warp model instance. / MuJoCo Warp 模型实例。
    nworld: Total number of parallel simulation worlds. / 并行仿真的环境总数。
    fields_to_expand: List of attribute names in the model to tile. / 需要平铺扩展的属性字段名称列表。
  """
  if nworld == 1:
    return

  def tile(x: wp.array) -> wp.array | wp.array2d | wp.array3d | wp.array4d:
    """Tile array along its leading dimension using GPU kernel.

    利用 GPU 内核沿数组首维进行平铺复制。
    """
    # 构造新形状，将第一维设置为 nworld / Create new array with first dim set to nworld
    new_shape = list(x.shape)
    new_shape[0] = nworld
    wp_array = {1: wp.array, 2: wp.array2d, 3: wp.array3d, 4: wp.array4d}[
      len(new_shape)
    ]
    dst = wp_array(shape=new_shape, dtype=x.dtype, device=x.device)

    src_flat = x.flatten()
    dst_flat = dst.flatten()  # type: ignore[possibly-missing-attribute]

    # 启动 GPU 内核执行复制，每个线程处理一个目标元素 / Launch kernel to repeat data
    n_elems_per_world = dst_flat.shape[0] // nworld
    wp.launch(
      repeat_array_kernel,
      dim=dst_flat.shape[0],
      inputs=[src_flat, n_elems_per_world],
      outputs=[dst_flat],
      device=x.device,
    )
    return dst

  # 遍历模型的数据类字段，仅对目标字段执行平铺操作 / Iterate and expand requested fields
  for field in model.__dataclass_fields__:
    if field in fields_to_expand:
      array = getattr(model, field)
      setattr(model, field, tile(array))
