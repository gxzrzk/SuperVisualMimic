#!/usr/bin/env python3
"""Export a local planner checkpoint (.pt) to ONNX for deployment.
将局部规划器 PyTorch 检查点权重 (.pt) 导出为 ONNX 计算图，用于嵌入式端侧或板载部署。

Key functionality / 核心功能:
- Wraps recurrent CNN+GRU network into standard ONNX input/output signature.
  将卷积加循环单元 (CNN+GRU) 结构封装为标准的单步递归调用接口 (obs, hidden_state) -> (output, next_hidden_state)。
- Supports optional dynamic batching and constant folding.
  支持动态批处理维度 (Dynamic Batch Axis) 与常量折叠优化 (Constant Folding)。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch

from mjlab.tasks.steering.local_planner_checkpoint_compat import (
  load_local_planner_checkpoint,
)
from mjlab.tasks.steering.local_planner_network import (
  LocalPlannerNetwork,
  LocalPlannerNetworkCfg,
)


class _LocalPlannerExportWrapper(torch.nn.Module):
  """Wrap the local planner with a stable 2-input/2-output ONNX signature.
  局部规划器 ONNX 导出封装模块。

  Exposes a deterministic (obs, hidden_state) -> (out, new_hidden) interface
  without keyword arguments or variable return tuples.
  向导出器提供确定性的双输入 (obs, hidden_state) 和双输出 (out, new_hidden) 接口，
  去除关键字参数与动态元组返回逻辑。
  """

  def __init__(self, network: LocalPlannerNetwork):
    super().__init__()
    self.network = network

  def forward(
    self,
    obs: torch.Tensor,
    hidden_state: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute single recurrent inference step for ONNX tracing.
    执行单步循环推理计算图追踪。

    Args:
      obs: Observation vector [B, obs_dim] / 观测特征向量
      hidden_state: GRU recurrent state [B, state_dim] / 递归隐状态

    Returns:
      out: Predicted steering / velocity corrections [B, output_dim]
      new_hidden: Updated GRU recurrent state [B, state_dim]
    """
    out, new_hidden = self.network(obs, hidden_state, return_hidden=True)
    assert isinstance(out, torch.Tensor)
    assert isinstance(new_hidden, torch.Tensor)
    return out, new_hidden


def _cfg_from_obj(cfg_obj: Any) -> LocalPlannerNetworkCfg:
  """Extract or rebuild LocalPlannerNetworkCfg from arbitrary checkpoint metadata.
  从检查点中保存的任意元数据结构中反序列化提取或重构 LocalPlannerNetworkCfg 配置对象。
  """
  if isinstance(cfg_obj, LocalPlannerNetworkCfg):
    return cfg_obj

  if hasattr(cfg_obj, "network_cfg"):
    net_cfg = cfg_obj.network_cfg
    if isinstance(net_cfg, LocalPlannerNetworkCfg):
      return net_cfg
    if is_dataclass(net_cfg):
      return LocalPlannerNetworkCfg(**asdict(net_cfg))

  if is_dataclass(cfg_obj):
    return LocalPlannerNetworkCfg(**asdict(cfg_obj))

  if isinstance(cfg_obj, dict):
    if "network_cfg" in cfg_obj:
      raw = cfg_obj["network_cfg"]
      if isinstance(raw, LocalPlannerNetworkCfg):
        return raw
      if is_dataclass(raw):
        return LocalPlannerNetworkCfg(**asdict(raw))
      if isinstance(raw, dict):
        return LocalPlannerNetworkCfg(**raw)
    return LocalPlannerNetworkCfg(**cfg_obj)

  return LocalPlannerNetworkCfg()


def _infer_num_raycast_groups(
  state_dict: dict[str, torch.Tensor], fallback: int
) -> int:
  """Infer the number of raycast groups by inspecting module keys.
  通过扫描权重字典中 `raycast_cnns.<group_idx>` 模块键名前缀自动推断射线特征的分组数。
  """
  max_group = -1
  for key in state_dict:
    if key.startswith("raycast_cnns."):
      parts = key.split(".")
      if len(parts) >= 2 and parts[1].isdigit():
        max_group = max(max_group, int(parts[1]))
  if max_group >= 0:
    return max_group + 1
  return fallback


def _build_network_from_checkpoint(
  checkpoint_path: Path,
  num_raycast_groups: int,
  device: torch.device,
) -> tuple[LocalPlannerNetwork, LocalPlannerNetworkCfg]:
  """Load and instantiate LocalPlannerNetwork from a saved checkpoint file.
  从给定的检查点权重路径解析配置、初始化网络架构并加载权重字典。

  Args:
    checkpoint_path: Path to .pt checkpoint file / 检查点路径
    num_raycast_groups: Fallback raycast group count / 兜底射线分组数
    device: PyTorch tensor execution device / 载入设备

  Returns:
    Tuple of (network, network_cfg) / 网络实例与配置元组
  """
  ckpt = load_local_planner_checkpoint(checkpoint_path, map_location=device)

  if isinstance(ckpt, dict) and "network_state_dict" in ckpt:
    state_dict = ckpt["network_state_dict"]
    cfg_obj = ckpt.get("config", None)
  elif isinstance(ckpt, dict):
    state_dict = ckpt
    cfg_obj = None
  else:
    raise ValueError(f"Unsupported checkpoint type: {type(ckpt)}")

  cfg = _cfg_from_obj(cfg_obj)
  cfg.num_raycast_groups = _infer_num_raycast_groups(state_dict, num_raycast_groups)

  network = LocalPlannerNetwork(cfg)
  missing, unexpected = network.load_state_dict(state_dict, strict=False)
  if missing:
    print(f"[WARN] missing keys: {missing}")
  if unexpected:
    print(f"[WARN] unexpected keys: {unexpected}")

  network.to(device)
  network.eval()
  return network, cfg


def parse_args() -> argparse.Namespace:
  """Parse command-line arguments for ONNX model export.
  解析命令行模型导出参数。
  """
  ap = argparse.ArgumentParser(
    description="Export local planner .pt checkpoint to ONNX"
  )
  ap.add_argument(
    "--checkpoint", required=True, help="Local planner checkpoint .pt path"
  )
  ap.add_argument("--output", required=True, help="Output ONNX path")
  ap.add_argument(
    "--num-raycast-groups",
    type=int,
    default=3,
    help="Fallback number of raycast groups when checkpoint has no config",
  )
  ap.add_argument(
    "--opset",
    type=int,
    default=18,
    help="ONNX opset version",
  )
  ap.add_argument(
    "--dynamic-batch",
    action="store_true",
    help="Export with dynamic batch axis",
  )
  return ap.parse_args()


def main() -> int:
  """Main entry point for local planner ONNX conversion.
  局部规划器 ONNX 导出的主函数。
  """
  args = parse_args()
  ckpt_path = Path(args.checkpoint)
  out_path = Path(args.output)
  out_path.parent.mkdir(parents=True, exist_ok=True)

  device = torch.device("cpu")
  net, cfg = _build_network_from_checkpoint(
    ckpt_path,
    num_raycast_groups=args.num_raycast_groups,
    device=device,
  )

  input_dim = (
    cfg.base_heading_dim
    + cfg.joint_vel_dim
    + cfg.odom_vel_dim
    + cfg.raycast_dim * cfg.num_raycast_groups
    + cfg.goal_direction_dim
  )
  state_dim = cfg.state_dim

  wrapper = _LocalPlannerExportWrapper(net)
  obs = torch.zeros(1, input_dim, dtype=torch.float32, device=device)
  hidden = torch.zeros(1, state_dim, dtype=torch.float32, device=device)

  dynamic_axes = None
  if args.dynamic_batch:
    dynamic_axes = {
      "obs": {0: "batch"},
      "hidden_state": {0: "batch"},
      "output": {0: "batch"},
      "next_hidden_state": {0: "batch"},
    }

  # Export model via torch.onnx / 导出标准 ONNX 计算图
  torch.onnx.export(
    wrapper,
    (obs, hidden),
    out_path,
    export_params=True,
    opset_version=args.opset,
    do_constant_folding=True,
    input_names=["obs", "hidden_state"],
    output_names=["output", "next_hidden_state"],
    dynamic_axes=dynamic_axes,
  )

  print("Exported local planner ONNX:")
  print(f"  checkpoint: {ckpt_path}")
  print(f"  onnx:       {out_path}")
  print(f"  input_dim:  {input_dim}")
  print(f"  output_dim: {cfg.output_dim}")
  print(f"  state_dim:  {state_dim}")
  print(f"  groups:     {cfg.num_raycast_groups}")
  print(f"  odom_vel:   {cfg.odom_vel_dim}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
