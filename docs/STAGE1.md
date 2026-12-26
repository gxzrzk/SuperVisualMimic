# 教室联合训练

在仓库根目录运行。需要项目的 `.venv`、CUDA 和 `data/dodge_new/train/walk/*.npz`。

```sh
OMP_NUM_THREADS=4 ./train_stage1.sh
```

默认在同一进程中从头训练 40000 个控制步，控制频率为 50 Hz。可以用 `--iterations` 调整步数。两个编码器、共享 Decoder 和世界模型都从头更新。训练入口不加载历史权重。

| 分组 | 默认环境数 | 动作来源 | 训练信号 |
| --- | ---: | --- | --- |
| Motion | 2048 | Motion Encoder 编码本环境的 670 维参考目标，交给共享 Decoder | 动作跟踪奖励 |
| Vision | 2048 | Vision Encoder 编码深度、两维指令和本体历史，交给共享 Decoder | 同样的动作跟踪奖励，另加自身状态上的 latent BC |

[Classroom Teacher](TEACHER.md) 为全部 4096 个机器人分别采样出生点、规划路线并生成参考动作。每次重匹配都依据本环境的实际状态。两组独立采样，无需配对。到达目标后 Teacher 更新路线，目标完成数仅用于评估。

## 输入和学习过程

- Vision 策略输入包含前、后、左、右四个视角各三帧深度图（均相对躯干下俯 15°）、最近 10 帧本体观测和两个指令值，依次为相对航向角（弧度）和目标速度（米每秒）。航点、参考动作和全局路径均不进入 Vision Encoder。
- 复用原版 `MultiEncoderAE`。在 Vision 行上，用同一状态的参考目标查询共享 Motion Encoder，停止该目标的梯度。潜变量均方误差的权重固定为 0.1，BC 只更新 Vision Encoder。两组跟踪回报共同更新 Decoder。
- MuJoCo 采集两组数据，世界模型学习动力学。策略在世界模型中进行 32 步想象，每批默认 512 条，两组各占一半。`--num-envs` 和 `--batch-size` 都需要是正偶数。
- 每步保存所有机器人的 Teacher 参考窗口和两维指令。想象时沿用记录的计划，根据想象的机器人位姿重算相对目标，回放在回合边界截断。共享 Critic 使用状态、参考目标和仿真上下文。
- 默认关闭世界模型和 Critic 的 TerrainProbe 输入。可用 `--terrain-probes` 开启。深度渲染和碰撞判定始终启用。

## 奖励和终止

两个分支均使用原版动作跟踪奖励，包括根部与全身位置、姿态、全身线速度和角速度，以及动作变化和关节限位惩罚。每秒正奖励上限为 5。导航奖励函数保留在代码中，训练不调用这些函数，也不额外扣除失败分。

MuJoCo 使用原版相对参考骨盆的高度、倾斜和距离阈值。世界模型对同一组误差使用可微终止概率，平滑参数为 0.05。桌椅碰撞和越界仍硬终止，仿真按物理子步检测接触，想象用身体点和半径近似检测。回合最长 15 秒。

## 日志

- `Motion/tracking_reward` 和 `Vision/tracking_reward` 是仿真的每秒跟踪得分，`Tracking/reward_gap` 为前者减去后者。
- `Motion/` 和 `Vision/` 分别记录回合结束、失败率、碰撞率、摔倒率、越界率和目标完成数。摔倒率按相对参考高度或倾斜超限统计。失败原因可重叠，合计失败率按回合去重，也包括距离参考过远的终止。
- `Teacher/switches` 记录当前各回合累计动作切换次数的均值，`Teacher/route_valid` 记录有效路径占比。
- W&B 默认在线记录到 SuperVisualMimic-Classroom 项目的 Joint 组，运行名为 Classroom-Joint-Tracking。可用 `--wandb offline` 或 `--wandb disabled`。

## 保存与推理

默认目录为 `logs/stage1/joint/<时间戳>/`。每 1000 步保存到 `snapshots/<步数>/`，根目录保留最新权重和最终权重。完整模型包括 `world_model.pt`、`actor.pt` 和 `critic.pt`。教室任务使用专用入口，通用 four-view 跟踪评估器不适用。

`vision.pt` 是独立的 TorchScript 视觉策略，包含本体归一化、视觉编码器和 Decoder。推理时传入按训练相机顺序排列的归一化深度、两维指令和从旧到新的本体历史。返回 29 维原始策略动作，仍需执行环境的关节目标变换。

```python
policy = torch.jit.load("vision.pt", map_location="cpu").eval()
with torch.no_grad():
    goal = torch.cat((depth.flatten(1), command), dim=1)  # [B, 18434]
    action = policy(goal, history)  # history [B, 10, 93]
```

## 短测

```sh
OMP_NUM_THREADS=4 ./train_stage1.sh --smoke --wandb disabled
.venv/bin/python -m pytest -q tests/test_stage1.py tests/test_teacher.py
```

短测默认使用 32 个环境、24 个控制步、16 条想象轨迹和 4 步想象长度。短测只验证训练链路，无法判断策略是否收敛。

## 在浏览器中查看 Vision 策略

在仓库根目录启动服务，打开 [本机网页](http://127.0.0.1:8080/)。

```sh
./play_vision.sh
```

服务默认仅监听服务器本机。远程使用时，先在本地电脑建立 SSH 转发，将下面的用户名和地址换成实际登录信息，再打开上面的网页。服务没有登录认证，多个页面共享同一台机器人和控制状态。

```sh
ssh -N -L 8080:127.0.0.1:8080 用户名@服务器地址
```

- 默认选择 `logs/stage1/joint/` 下最新批次的最新完整快照。右侧选择训练批次、训练轮次，点击「加载模型」即可切换，页面顶部显示正在运行的版本。「刷新列表」可查看新快照，不会自动替换当前模型。只加载自己信任的 TorchScript 文件。
- 「暂停」冻结仿真，仍能拖动和缩放视角。「继续」恢复运行。「重置」随机生成新场景，「重复场景」还原本回合起点和初始目标。「切换目标」保留机器人状态。切换模型从当前场景起点重新开始并清空统计。
- 可切换 0.5×、1×、2×。默认跟随机器人，关闭跟随后可查看教室全景。目标圆点仅供显示，默认关闭。场景不绘制箭头。
- 「显示深度图」展示最近一次策略推理使用的四个视角，依次为前、后、左、右。可选择最新帧、历史 1、历史 2，后两帧分别早 40 和 80 毫秒。重置后第一次推理才会有图像。深度噪声默认开启。
- 服务器使用 CPU 上的原生 MuJoCo 和 `vision.pt`，不运行训练、录像或 W&B。Teacher 用于初始姿态，路径规划器提供角度和速度，关节动作完全由 Vision 策略生成。控制周期 20 毫秒，实际播放速度受 CPU 性能影响。到达目标后继续规划，碰撞、越界、根部高度低于 0.45 米、竖直方向余弦低于 0.65 或满 15 秒时自动重置。这里按绝对姿态判断摔倒，统计口径与训练的参考动作偏差判定不同。
- 可用 `./play_vision.sh --paused --port 8081 --seed 42` 指定启动暂停、端口和随机种子。关闭网页后服务仍持续运行。在启动终端按 Ctrl+C 停止。
