"""Utility modules and helper functions for mjlab.

mjlab 基础工具与辅助函数库 (Utility Modules)
-------------------------------------------
包含支持物理仿真、强化学习训练与可视化调试的各类底层工具模块：
1. 硬件与张量管理: `gpu.py`, `torch.py`, `random.py`, `nan_guard.py`
2. 仿真与模型规范: `mujoco.py`, `spec.py`, `spec_config.py`, `xml.py`, `actuator.py`
3. 空间与观测变换: `spaces.py`, `color.py`, `string.py`, `os.py`, `logging.py`, `wandb.py`
4. 专用子包: `buffers/` (环形延迟队列), `noise/` (噪声模型), `wrappers/` (录像包装器), `lab_api/` (Isaac 对齐接口)
"""

