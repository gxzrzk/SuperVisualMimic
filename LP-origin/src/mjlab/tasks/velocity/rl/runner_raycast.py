"""Velocity task runner with raycast temporal encoding support.

支持光线投射时空编码的速度控制任务 On-Policy 强化学习运行器。
本模块提供特化运行器，配合 ActorCriticRaycast 策略网络，
通过时空编码器处理光线投射距离网格观测并自动导出部署模型。
"""

import builtins
import os

import wandb

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.velocity.rl.actor_critic_raycast import ActorCriticRaycast

# Make ActorCriticRaycast available to rsl_rl's eval()
# This is needed because rsl_rl uses eval(policy_class_name) to instantiate policies
# 将 ActorCriticRaycast 注入 Python 全局内置命名空间 builtins。
# 原因：底层 rsl_rl 库在实例化策略网络时直接执行 eval(policy_class_name)；
# 若未在全局内置空间注册，会抛出 NameError。
builtins.ActorCriticRaycast = ActorCriticRaycast  # type: ignore[attr-defined]


class VelocityRaycastOnPolicyRunner(MjlabOnPolicyRunner):
  """Runner for velocity tasks with raycast temporal encoding.

  支持光线投射时序编码的机器人速度控制 On-Policy PPO 运行器。

  Uses ActorCriticRaycast policy that processes multi-frame raycast
  observations through a temporal encoder (per-frame MLP + 1D conv + MLP fusion).
  采用 ActorCriticRaycast 策略网络架构，结合单帧特征提取器与多方向融合网络处理障碍物感知输入，
  并在模型权重保存时自动导出 ONNX 并注入实机部署所需的传感器及动作参数元数据。
  """

  env: RslRlVecEnvWrapper

  def save(self, path: str, infos=None):
    """Save training state, export policy with raycast architecture to ONNX, and upload to wandb.

    保存训练检查点、导出包含时空感知网络结构的 ONNX 策略并同步至 Weights & Biases。

    Args:
      path: Checkpoint destination file path / 检查点输出绝对路径。
      infos: Optional dictionary of training metrics / 训练度量统计指标字典。

    Detailed Workflow / 详细处理流程:
      1. 执行基类 `super().save()` 持久化 PyTorch `.pt` 检查点。
      2. 确定 ONNX 导出文件路径与命名规则。
      3. 将 ActorCriticRaycast 的 Actor 子网络导出为 ONNX 格式（支持单帧或历史帧张量输入）。
      4. 提取机器人关节信息、感知点云排列、控制周期与动作限幅等元数据并绑定至 ONNX 模型。
      5. 若开启 WandB 日志且配置允许上传，自动上传模型资产到云端监控面板。
    """
    super().save(path, infos)
    # Parse destination path for deployment artifact / 解析导出模型的存放目录
    policy_path = path.split("model")[0]
    filename = os.path.basename(os.path.dirname(policy_path)) + ".onnx"
    try:
      # Step 1: Export policy architecture to ONNX / 步骤 1：导出策略网络为 ONNX 计算图
      self.export_policy_to_onnx(policy_path, filename)
      
      # Step 2: Query run name for audit traceability / 步骤 2：获取实验运行名称以追踪模型版本源头
      run_name: str = (
        wandb.run.name if self.logger.logger_type == "wandb" and wandb.run else "local"
      )  # type: ignore[assignment]
      onnx_path = os.path.join(policy_path, filename)
      
      # Step 3: Embed robotics deployment metadata into ONNX graph / 步骤 3：注入实机部署元数据
      metadata = get_base_metadata(self.env.unwrapped, run_name)
      attach_metadata_to_onnx(onnx_path, metadata)
      
      # Step 4: Sync exported artifact with wandb / 步骤 4：同步已导出的 ONNX 文件至 wandb
      if self.logger.logger_type in ["wandb"] and self.cfg["upload_model"]:
        wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))
    except Exception as e:
      # Fault tolerance: print warning but prevent training process from crashing
      # 容错降级：打印警示信息，避免因 ONNX 导出或网络上传异常中断关键的训练循环
      print(f"[WARN] ONNX export failed (training continues): {e}")
