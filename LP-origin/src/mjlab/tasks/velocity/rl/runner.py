"""On-policy runner for standard velocity locomotion tasks.

标准速度控制任务的 On-Policy 强化学习运行器。
继承自 MjlabOnPolicyRunner，在模型检查点保存时自动导出包含环境元数据的 ONNX 部署模型。
"""

import os

import wandb

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from mjlab.rl.runner import MjlabOnPolicyRunner


class VelocityOnPolicyRunner(MjlabOnPolicyRunner):
  """On-policy runner for velocity tasks with automatic ONNX export and metadata logging.

  速度任务 On-Policy 训练运行器：在常规 PyTorch 权重保存基础上，集成实机部署所需的
  ONNX 自动化导出、部署元数据封装与 Weights & Biases (wandb) 云端同步机制。
  """

  env: RslRlVecEnvWrapper

  def save(self, path: str, infos=None):
    """Save training state, export policy to ONNX with metadata, and sync with wandb.

    保存训练状态、导出附带元数据的 ONNX 策略文件并同步至 WandB。

    Args:
      path: Checkpoint destination file path / 检查点保存绝对路径。
      infos: Optional dictionary of training statistics / 训练统计信息可选字典。

    Process / 执行流程:
      1. 调用父类 `super().save()` 持久化 PyTorch 模型权重与优化器状态。
      2. 解析检查点目录，构造标准化 ONNX 文件名。
      3. 触发策略网络向 ONNX 图导出（动态 batch 支持）。
      4. 提取环境元数据（关节命名、动作缩放比例、观测截断边界等）并写入 ONNX protobuf 属性头。
      5. 若启用了 WandB 且允许模型上传，则将 ONNX 模型推送到云端面板。
    """
    super().save(path, infos)
    # Extract base directory for exported deployment model / 解析导出部署模型的基础目录
    policy_path = path.split("model")[0]
    filename = os.path.basename(os.path.dirname(policy_path)) + ".onnx"
    try:
      # Step 1: Export current actor policy to ONNX format / 步骤 1：将当前 Actor 策略导出为 ONNX 格式
      self.export_policy_to_onnx(policy_path, filename)
      
      # Step 2: Determine run name for provenance / 步骤 2：确定实验运行名称以记录模型溯源信息
      run_name: str = (
        wandb.run.name if self.logger.logger_type == "wandb" and wandb.run else "local"
      )  # type: ignore[assignment]
      onnx_path = os.path.join(policy_path, filename)
      
      # Step 3: Extract and embed environment metadata / 步骤 3：提取环境元数据并注入 ONNX 文件
      metadata = get_base_metadata(self.env.unwrapped, run_name)
      attach_metadata_to_onnx(onnx_path, metadata)
      
      # Step 4: Upload to Weights & Biases if configured / 步骤 4：若配置了云端上传，同步至 wandb
      if self.logger.logger_type in ["wandb"] and self.cfg["upload_model"]:
        wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))
    except Exception as e:
      # Graceful fallback: warning logged, training execution is never interrupted
      # 容错降级：打印告警，确保 ONNX 导出失败不会中断主强化学习训练循环
      print(f"[WARN] ONNX export failed (training continues): {e}")
