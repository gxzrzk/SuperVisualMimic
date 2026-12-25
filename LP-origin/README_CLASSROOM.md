# G1 单帧四相机 Locomotion

在 LP-origin 目录运行。依赖由 uv 按本目录的锁文件安装，训练脚本使用 CUDA 12.8 构建的 PyTorch 和本地 TensorBoard。两阶段共享 Actor 和 Critic 的观测尺寸，不需要上层 Local Planner 或外部 SuperVisualMimic 包。

## 训练

```bash
./train_stage1.sh && ./train_stage2.sh
```

默认每阶段 1024 个并行环境，4000 次 PPO 迭代。Stage 2 从 `logs/rsl_rl/g1_depth4/` 中最近的 `*_stage1` 运行加载最新权重与优化器状态。LP 的迭代编号会接着上一阶段计数。可指定该目录下的运行名和文件名。

```bash
LOAD_RUN=2026-12-25_12-00-00_stage1 CHECKPOINT=model_3999.pt ./train_stage2.sh
```

短程验证可用以下命令。短程运行同样会被自动选中，正式训练时请重新从 Stage 1 开始或指定已训练的权重。

```bash
NUM_ENVS=32 ITERATIONS=3 ./train_stage1.sh
NUM_ENVS=32 ITERATIONS=3 ./train_stage2.sh
```

## 播放

脚本默认加载静态教室。请先将下方的环境变量设为实际 .pt 文件路径。训练回合为 15 秒，播放沿用 LP 的长回合配置。

```bash
./play_classroom.sh "$STAGE2_CHECKPOINT" --viewer viser
STAGE=1 ./play_classroom.sh "$STAGE1_CHECKPOINT" --viewer viser
```

## 任务与观测

- `Mjlab-G1-Depth4-Stage1` 在空旷平地上使用 10 × 10 米规划范围，保留 LP Pure-v6 的运动奖励。
- `Mjlab-G1-Depth4-Stage2` 使用同样的范围，加入 9 张桌子和 9 把椅子。规划和仿真共用同一份布局。沿用 LP 的身体碰撞和足部横向碰撞惩罚，权重分别为 −1 和 −0.5。
- 两阶段均通过本地移植的 GridPlanner、SpawnSampler 和 TeacherGoalCommand 选择距离 5～8 米的可达目标。进入目标 0.35 米内重新采样。航向误差单位为弧度，速度单位为米每秒。
- Actor 接收 LP 本体观测与安全指令、前后左右四张单帧深度图。相机位于 torso_link 的 (0.01, 0.01, 0.44) 米处，水平和垂直视场分别为 100° 和 110°。每张图为 32 × 48，光轴深度裁剪至 0.1～6 米并映射到 [−0.5, 0.5]。不使用旧 ToF 噪声、额外图像延迟或时间堆叠。每路沿用 LP 独立 CNN 输出 32 维，合计 128 维。Critic 保留特权高度扫描。
- Safety Filter 沿用 LP 的前向限速、转向保活和侧向抑制。后视图只输入 Actor。仿真中通过射线命中几何体编号排除地面及机器人，按机体前、左、右方向提取半宽 0.25 米范围内的水平净空。若画面底行命中桌椅上表面，近边可能落在视野外，该方向保守按零净空处理。这可能增加近距离制动。部署到真实相机时需另行提供地面、自身遮挡及表面识别。
- `Metrics/goal/` 下记录原始与过滤后的速度、航向，三个方向净空、过滤标记和到达次数。它们是 LP 在环境重置时汇总的指标。ONNX 仅包含策略网络，地图规划和指令侧过滤在环境中执行。

## 测试

```bash
uv run --extra cu128 pytest -q tests/test_classroom_navigation.py tests/test_depth4.py
```

GPU 测试覆盖真实传感器扫描、局部重置、四方向桌边距离以及安全指令。无 CUDA 时跳过仿真测试。
