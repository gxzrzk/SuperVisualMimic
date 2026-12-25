"""Lightweight NaN guard for capturing simulation states when NaN/Inf detected.

数值发散监控与物理状态黑匣子转储守卫 (NaN Guard)
-----------------------------------------------
专为大规模 GPU 并行仿真设计的物理发散捕获与诊断工具：
1. 异常检测 (`detect_nans`):
   实时监控 `qpos`, `qvel`, `qacc`, `qacc_warmstart`, `sensordata` 等张量，
   高效按环境掩码检测是否有 NaN 或 Inf 产生。
2. 环形状态黑匣子 (`capture` & `watch`):
   维护最近 N 步物理状态的滚动双端队列 (deque)；
3. 事故转储与回放保存 (`_dump_buffer`):
   一旦检测到发散崩溃，自动将发散前数步的物理轨迹（通过 `mj_getState` 序列化）及
   二进制 MuJoCo 模型 (`.mjb`) 压缩保存至本地磁盘，便于事后交互式重现与物理阻尼调优。
"""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch


@dataclass
class NanGuardCfg:
  """Configuration for NaN guard.

  NaN 守卫配置。
  """

  enabled: bool = False
  """是否启用 NaN 监控转储机制。"""
  buffer_size: int = 100
  """历史回溯环形队列容量（保留发散前多少步的状态）。"""
  output_dir: str = "/tmp/mjlab/nan_dumps"
  """发散轨迹与模型转储保存目录。"""
  max_envs_to_dump: int = 5
  """发生崩溃时转储的环境数量上限。"""


class NanGuard:
  """Guards against NaN/Inf by buffering states and dumping on detection.

  物理数值发散监控守卫：
  运行时无侵入缓冲关键动力学变量，在数值失稳瞬间冻结现场并生成转储文件。

  When enabled, maintains a rolling buffer of simulation states and writes
  them to disk when NaN or Inf is detected. When disabled, all operations
  are no-ops with minimal overhead.
  """

  def __init__(self, cfg: NanGuardCfg, num_envs: int, mj_model: mujoco.MjModel) -> None:
    self.enabled = cfg.enabled
    self.num_envs = num_envs

    if not self.enabled:
      return

    self.buffer_size = cfg.buffer_size
    self.output_dir = Path(cfg.output_dir)
    self.max_envs_to_dump = cfg.max_envs_to_dump
    self.buffer: deque = deque(maxlen=self.buffer_size)
    self.step_counter = 0
    self._dumped = False

    self.state_size = mujoco.mj_stateSize(mj_model, mujoco.mjtState.mjSTATE_PHYSICS)
    self.mj_model = mj_model
    self.mj_data = mujoco.MjData(mj_model)

  def capture(self, wp_data: mjwarp.Data) -> None:
    """Capture current simulation state to buffer.

    将当前时步的广义位置、速度及激活状态推入环形缓冲队列。
    """
    if not self.enabled:
      return

    state = {
      "step": self.step_counter,
      "qpos": wp_data.qpos.clone(),
      "qvel": wp_data.qvel.clone(),
    }
    if self.mj_model.na > 0:
      state["act"] = wp_data.act.clone()

    self.buffer.append(state)
    self.step_counter += 1

  @contextmanager
  def watch(self, wp_data: mjwarp.Data) -> Iterator[None]:
    """Context manager that captures state before and checks for NaN/Inf after.

    上下文管理器：在仿真步进前记录状态，并在步进后自动核验数值发散。

    Usage:
      with nan_guard.watch(wp_data):
        mjwarp.step(wp_model, wp_data)
    """
    self.capture(wp_data)
    yield
    self.check_and_dump(wp_data)

  @staticmethod
  def detect_nans(data: mjwarp.Data) -> torch.Tensor:
    """Detect NaN/Inf values in physics state (qpos, qvel, qacc, qacc_warmstart).

    扫描物理状态张量中的 NaN/Inf 异常值。

    Args:
      data: MuJoCo simulation data containing physics state.

    Returns:
      Boolean tensor where True indicates environments with NaN/Inf values.
      布尔张量 [num_envs]，异常环境标记为 True。
    """
    tensors_to_check = [
      data.qpos,
      data.qvel,
      data.qacc,
      data.qacc_warmstart,
      data.sensordata,
    ]

    # Build per-env NaN mask (True if env has NaN/Inf in any tensor).
    nan_mask = torch.zeros(
      data.qpos.shape[0], dtype=torch.bool, device=data.qpos.device
    )
    for t in tensors_to_check:
      nan_mask |= torch.isnan(t).any(dim=-1) | torch.isinf(t).any(dim=-1)

    return nan_mask

  def check_and_dump(self, data: mjwarp.Data) -> bool:
    """Check for NaN/Inf and dump buffer if detected.

    核验物理数据是否包含异常，并在初次检测到发散时转储黑匣子。

    Returns:
      True if NaN/Inf detected and dump occurred, False otherwise.
    """
    if not self.enabled or self._dumped:
      return False

    nan_mask = self.detect_nans(data)

    if nan_mask.any():
      nan_env_ids = torch.where(nan_mask)[0].cpu().numpy().tolist()
      self._dump_buffer(nan_env_ids)
      self._dumped = True
      return True

    return False

  def _dump_buffer(self, nan_env_ids: list[int]) -> None:
    """Write buffered states to disk.

    将环形缓冲的物理轨迹与 MuJoCo 模型写入磁盘并创建最新软链接。
    """
    self.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = self.output_dir / f"nan_dump_{timestamp}.npz"
    model_filename = self.output_dir / f"model_{timestamp}.mjb"

    envs_to_dump = nan_env_ids[: self.max_envs_to_dump]
    data = {}
    for item in self.buffer:
      step = item["step"]
      qpos = item["qpos"]
      qvel = item["qvel"]
      act = item.get("act", None)

      states = np.empty((len(envs_to_dump), self.state_size))
      for idx, env_id in enumerate(envs_to_dump):
        self.mj_data.qpos[:] = qpos[env_id].cpu().numpy()
        self.mj_data.qvel[:] = qvel[env_id].cpu().numpy()
        if act is not None:
          self.mj_data.act[:] = act[env_id].cpu().numpy()

        mujoco.mj_getState(
          self.mj_model, self.mj_data, states[idx], mujoco.mjtState.mjSTATE_PHYSICS
        )

      data[f"states_step_{step:06d}"] = states

    data["_metadata"] = np.array(
      {
        "num_envs_total": self.num_envs,
        "num_envs_dumped": len(envs_to_dump),
        "nan_env_ids": nan_env_ids,
        "dumped_env_ids": list(envs_to_dump),
        "state_size": self.state_size,
        "buffer_size": len(self.buffer),
        "detection_step": self.step_counter,
        "timestamp": timestamp,
        "model_file": model_filename.name,
        "note": "States captured using mj_getState(mjSTATE_PHYSICS). "
        "Use mj_setState to restore. Model saved as MJB for easy reloading.",
      },
      dtype=object,
    )

    np.savez_compressed(filename, **data)
    mujoco.mj_saveModel(self.mj_model, str(model_filename), None)

    # Create symlinks to latest dumps
    latest_dump = self.output_dir / "nan_dump_latest.npz"
    latest_model = self.output_dir / "model_latest.mjb"
    latest_dump.unlink(missing_ok=True)
    latest_model.unlink(missing_ok=True)
    latest_dump.symlink_to(filename.name)
    latest_model.symlink_to(model_filename.name)

    print(f"[NanGuard] Detected NaN/Inf at step {self.step_counter}")
    print(f"[NanGuard] NaN/Inf found in envs: {nan_env_ids[:10]}...")
    print(f"[NanGuard] Dumping {len(envs_to_dump)} envs: {envs_to_dump}")
    print(f"[NanGuard] Dumped {len(self.buffer)} states to: {filename}")
    print(f"[NanGuard] Saved model to: {model_filename}")
    print(f"[NanGuard] Latest dump symlinked at: {latest_dump}")
