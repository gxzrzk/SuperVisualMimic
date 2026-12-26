# G1 四相机三阶段训练

在 `LP-origin` 中运行。脚本用本目录的 uv 锁文件、CUDA 12.8 版 PyTorch 和本地 TensorBoard。

```bash
./train_stage1.sh && ./train_stage2.sh && ./train_stage3.sh
```

| 阶段 | LP Pure-v6 基础任务 | 场景和指令 | 新增 PPO 迭代 |
| --- | --- | --- | ---: |
| 1 | CircularGoal-Flat | 开阔平地，每 3～8 秒重采样相对航向和目标速度 | 4000 |
| 2 | ObstacleFlat-AStar | 原版平地障碍物，LP A* 路点引导 | 4000 |
| 3 | ObstacleMildRough-AStar | 以静态教室替换混合地形，继续使用 LP A* | 4500 |

三个任务分别继承原版奖励、PPO 参数、指令生成器和速度课程。训练不使用 ClassroomGoal、TeacherGoalCommand 或 GridPlanner。第三阶段只有一种地形，地形等级固定为 0。教室为 10 × 10 米，含 9 张桌子和 9 把椅子。机器人从桌列间的过道出生。A* 直接读取仿真中桌椅的几何形状，使用以教室中心为原点的 0.1 米栅格。目标采样距离限制为 2～3 米，边界裁剪和备选目标可能改变最终距离。

三个阶段共用四路单帧深度输入，顺序为前、后、左、右，光轴相对躯干水平均向下倾斜 15°，分辨率为 32 × 48。每路使用独立 CNN。安全制动保留 LP 的算法，通过前、左、右相机提取水平净空。原版测距阵列专用的相机扰动和噪声不应用于四相机。

## 训练记录与续训

默认沿用本机四相机配置的 1024 个并行环境。用 `NUM_ENVS` 调整显存占用，用 `ITERATIONS` 覆盖本阶段迭代数。新记录保存在 `logs/rsl_rl/g1_depth4_v6/`，旧的 `g1_depth4/` 不参与自动续训。请从 Stage 1 重新开始。Stage 2 和 Stage 3 默认加载上一阶段最新运行的最高编号权重，恢复优化器和课程计数。可指定同一实验目录内的运行名与文件名。

```bash
LOAD_RUN="$STAGE1_RUN" CHECKPOINT=model_3999.pt ./train_stage2.sh
```

短程验证可指定单独的实验目录，避免测试权重被正式训练选中。

```bash
for stage in 1 2 3; do
  NUM_ENVS=32 ITERATIONS=2 ./train_stage${stage}.sh --agent.experiment-name depth4_check || break
done
```

## 播放

将对应的环境变量设置为本地 `.pt` 路径。默认播放 Stage 3。端口以终端输出为准。如显存紧张，在命令末尾附加 `--device cpu`。

```bash
STAGE=1 ./play_classroom.sh "$STAGE1_CHECKPOINT" --viewer viser
STAGE=2 ./play_classroom.sh "$STAGE2_CHECKPOINT" --viewer viser
STAGE=3 ./play_classroom.sh "$STAGE3_CHECKPOINT" --viewer viser
```

## 测试

```bash
uv run --extra cu128 pytest -q tests/test_depth4.py
```

测试对比原版任务配置，验证四相机观测、环境重置、A* 占用栅格和教室桌边制动。
