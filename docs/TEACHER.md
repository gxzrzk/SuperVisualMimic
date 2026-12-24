# 教室动作 Teacher

`supervisualmimic.teacher` 在 50 Hz 下生成 G1 参考姿态。它独立于训练循环和策略权重，使用 `data/dodge_new/train/walk/*.npz`。在[教室联合训练](STAGE1.md)中，Teacher 分别为 Motion 和 Vision 两组中的每个机器人生成参考动作与两维指令。

## 录制和播放

在仓库根目录执行以下命令，可在无桌面的 NVIDIA 环境中导出 15 秒回放。

```sh
MUJOCO_GL=egl .venv/bin/python -m supervisualmimic.teacher \
  --seed 42 --seconds 15 --output videos/teacher/reference.mp4
```

有图形桌面时可使用 MuJoCo 交互窗口。窗口支持旋转和缩放，视频文件额外带有状态面板。

```sh
.venv/bin/python -m supervisualmimic.teacher --live
```

视频中青线表示走过的轨迹，白线表示当前匹配片段的后续轨迹，黄色圆点表示当前最终目标。棕色为桌子，蓝色为椅子。遮挡机器人时会降低家具的不透明度。下方显示当前候选的来源、片段内帧号、速度、相对航向和最近一次匹配时预测的最小安全余量。过渡期的实际参考姿态混合了新旧两段动作。

## 批量调用

```python
from supervisualmimic.teacher import ClassroomTeacher

teacher = ClassroomTeacher(2048, device="cuda:0", seed=42)
pose = teacher.reset()
for _ in range(teacher.nav.max_steps):
    command = teacher.command.clone()
    goal = teacher.motion_goal()
    pose = teacher.step()
print(teacher.nav.state.goals_reached.float().mean())
```

- 初次调用 `reset()` 初始化所有环境。后续用 `reset(ids)` 单独重置指定行，返回对应的初始姿态。超时后保持最后姿态，等待调用方重置。导航器到达目标后会自动选择下一个目标。
- `pose` 形状为 `[N, 36]`，依次是教室局部世界坐标 xyz、wxyz 四元数、G1 的 29 个关节角。关节顺序见 `teacher.db.joints`。批量仿真若有环境原点偏移，需要先扣除偏移。
- `command` 形状为 `[N, 2]`，严格沿用当前规划器的相对航向角（弧度）和目标速度（米每秒）。它会原地更新，存回放时需要复制。不要向 Vision 额外传入路径、匹配索引或安全余量。
- `motion_goal(root)` 按跟踪目标布局输出 670 维，包含 10 帧关节角与关节速度、10 帧相对位置和 6D 姿态。采样间隔 5 个控制步，覆盖当前到未来 0.9 秒。`root` 的前 7 维应为实际机器人位姿，省略时以参考姿态为基准。未来窗口是当前计划，后续重匹配可能改变它。
- `step()` 沿参考轨迹前进一步。闭环接入时，每个控制步后调用 `step(pose, joint_velocity=dq, velocity_xy=v, support=contacts)`，传入实际姿态、关节速度（弧度每秒）、世界系平面速度（米每秒）和左右脚布尔支撑标志。后三项可省略，分别使用相邻帧差分和参考动作支撑标志。可以用 `teacher.nav.state` 读取目标和航点。
- `teacher.start`、`cursor`、`frame` 分别是窗口起始帧、窗口内进度和当前数据库帧号。`db.names[db.clip[frame]]` 对应单帧来源。仅用帧号无法复原过渡混合，后续训练需要另外保存参考窗口或完整过渡状态。

## 算法与限制

1. 初始化时按关节名重排 50 Hz NPZ，使用 MuJoCo 正运动学生成 12 个身体关键点，以踝部高度和速度估计支撑状态。每段末尾保留 60 帧供未来窗口读取，候选不会穿越动作边界。
2. 复用现有 `TeacherGoalCommand` 和教室网格规划器。根据航点、速度上限和航向生成未来 0.3、0.6、0.9、1.2 秒的局部期望位置及朝向。
3. 默认每 10 步检索一次。将关节姿态、关节速度、根部平面速度、双脚位置、支撑状态和未来轨迹组成加权特征，通过批量矩阵乘法检索。取前 12 个候选，补充低位移候选和可继续播放的原片段。用 `MatchCfg` 调整重匹配间隔、过渡长度、候选数量、继续原动作的优先级及分块大小。
4. 对每个候选以 0.1 秒间隔检查根部扫掠线段的净空，以及身体关键点到桌椅的近似距离。快速检查利用了当前规则排列的两类家具。更换为任意布局时需同步替换这部分计算。预测的最小余量 `teacher.margin` 为负时表示候选集未提供足够净空，应在接入训练时监控或剔除。该检查没有覆盖所有中间时刻、动作混合和动力学跟踪误差。
5. 按根部位置和航向对齐候选，默认用 8 帧平滑混合。通过双脚正运动学对共同支撑阶段的水平漂移进行有限修正。仍可能出现脚滑、离地或接触误差。视频逐帧写入姿态并调用 MuJoCo 正向计算检查家具接触，未使用控制器驱动机器人。

## 测试

```sh
OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q tests/test_teacher.py
```
