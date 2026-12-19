# Stage 1 教室训练

在仓库根目录运行。训练依赖项目的 .venv、CUDA 和 data/dodge_new/train/walk 下的 NPZ 文件。

```sh
CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4 ./train_stage1.sh
```

该命令依次启动两个独立进程。A 成功完成并保存最终权重后，B 自动读取同一批次的跟踪目录。阶段切换依据训练步数，不会自动判断步态是否成熟。默认每 1000 步保存一次快照。可用以下命令分开训练，按跟踪指标选择快照。

```sh
./train_stage1a.sh
./train_stage1b.sh --checkpoint logs/stage1/tracking/<批次>/snapshots/30000
```

| 项目 | Stage 1A | Stage 1B |
| --- | --- | --- |
| 环境 | 4096 个平地跟踪环境 | 4096 个静态教室环境 |
| 控制步数 | 30000 | 50000 |
| 策略想象批量 | 4096 | 512 |
| 输入 | 本体历史、walk 参考动作 | 本体历史、五向三帧深度、相对航向和目标速度 |
| 初始化 | 从头训练 | 继承世界模型、解码器和本体归一化 |

B 重新创建视觉编码器、价值网络、优化器和回放缓冲区。前 5000 步冻结解码器，之后以视觉编码器学习率的 0.1 倍更新。可用 --freeze-steps 调整。walk 只提供初始姿态和速度。真实仿真持续规划路径、切换目标，短期想象沿回放中的当前航点更新指令，到达该航点后截断。静态家具参与 wall_cbf，动态目标相关项为零。真实仿真检测每个物理子步的桌椅接触，在当次控制步终止。碰撞项权重为 -200，在 0.02 秒控制周期下实际扣 4 分。想象轨迹用身体采样点半径近似接触。

## 验证和日志

```sh
TORCH_COMPILE_DISABLE=1 ./train_stage1.sh --smoke --wandb disabled
.venv/bin/python -m pytest -q tests/test_stage1.py
```

试跑每阶段使用 32 个环境、24 步、4 步想象长度，在 B 第 15 步解冻。正式训练保留编译，首次编译可能需要十几分钟。两个阶段分别写入 logs/stage1/tracking 和 logs/stage1/navigation。每个目录包含 run.json、wandb.json、actor.pt、world_model.pt、critic.pt 和按步数保存的 snapshots。B 使用专门的教室环境和连续指令，通用 five-view 的参考动作评估器无法直接评估该检查点。

W&B 默认项目为 SuperVisualMimic-Classroom，分组为 Stage1。认证检查失败时保留离线记录。默认在线模式会在阶段结束和切换时重试补传。可用 --wandb offline 显式指定仅离线记录。网络和认证恢复后，对已经结束的运行执行下面的命令。

```sh
.venv/bin/python -m supervisualmimic.stage1.sync logs/stage1/tracking/<批次> logs/stage1/navigation/<批次>
```
