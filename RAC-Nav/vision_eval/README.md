# G1 VISION 联合仿真

所有命令从 RAC-Nav 根目录运行。脚本只读使用上级项目的 Python 环境、源码和 VISION 快照。依赖、下载、缓存和输出都放在 vision_eval 内。此实验使用已知静态地图和 MuJoCo 真实位姿，结果不可作为标准 PointGoal 成绩。

## 浏览器实时监控

在 RAC-Nav 根目录运行 `./vision_eval/first_live.sh` 启动仓库任务。终端打印 Monitor 网址后，打开 [本机面板](http://127.0.0.1:8765/)。以下命令可运行室外静态任务，限制在 250 步（5 秒仿真时间）。

```bash
./vision_eval/run.sh live --root vision_eval/data/dev_city --scene ModularVictorianCity \
  --index 5 --steps 250 \
  --checkpoint ../logs/stage2/20261224-182416/snapshots/30000/vision.pt
```

- 面板仅监听 127.0.0.1。远程浏览器可以使用 SSH 本地端口转发 `ssh -N -L 8765:127.0.0.1:8765 用户名@服务器`。端口冲突时可用 `--port 8766` 或 `--port 0` 自动分配，以终端输出为准。
- 暂停和终止在控制步之间生效。初始化期间发出的请求可能需要等到场景加载完成。暂停时 UE、行人和 MuJoCo 均停止推进，继续后沿用原始状态。关闭浏览器不影响运行。终止保存已有数据，结果为 `stopped`，不支持从终止位置恢复。
- 任务结束时服务自动退出。直接打开 `latest.jpg` 查看最后画面，打开 `replay.mp4` 查看完整回放。
- live 默认启用 `--web --fast`。可用 `--frame-stride 5` 降低第三人称画面与录像频率，五路策略深度仍每步采集。`--no-web` 关闭控制服务并默认每 5 步出图。`--no-fast` 使用串行相机采集并保留引擎帧率等待。机器人根节点和关节始终批量同步。
- 加速在首个 20 毫秒引擎步校准后启用官方固定时间步设置，保持 50 Hz 仿真时钟。仪表板每 150 毫秒查询状态，仅在帧号变化时加载画面。实际帧率由本机负载决定。`result.json` 中 `active_seconds` 分别记录深度、推理和物理、UE 推进与碰撞、输出和画面耗时，排除初始化及暂停等待。

## 运行

```bash
./vision_eval/run.sh test
weights=../logs/stage2/20261224-182416/snapshots/30000/vision.pt
./vision_eval/run.sh smoke --checkpoint "$weights" --steps 1250
./vision_eval/run.sh smoke --checkpoint "$weights" --steps 1250 --noisy --proprio-noise
./vision_eval/run.sh smoke --checkpoint "$weights" --scene ModularVictorianCity --root vision_eval/data/dev_city --index 5 --steps 2200
```

smoke 使用官方地图、起点、朝向和终点，机器人只看到平地与自身肢体，不执行场景碰撞、行人回放或 UE 渲染。未指定 --checkpoint 时会读取最新的完整 Stage2 快照。每次只加载一次权重，永不训练。默认关闭所有噪声，保留原视觉帧延迟。--noisy 开启深度和相机安装扰动，--proprio-noise 独立控制本体噪声。动作始终使用模型推理结果。

## UE5 安装与运行

当前工作区已安装 UnrealZoo UE5 3.1.1 Linux、独立的 Gym、UnrealCV 和示例地图数据。手动放入的安装包 SHA-256 为 `616ab4b6a967a9cdee0d1c3e44dcc5a54d8b93433ff292d446a001d704c7ee2a`，已校验并解压，无需再次下载。需要重建时运行 ./vision_eval/prepare.sh。脚本使用固定版本的 Gym 源码和 RAC-Nav 自带补丁。模拟器单独下载，执行 ./vision_eval/prepare.sh --ue 可断点续传并在 SHA-256 校验通过后解压。重复运行受到文件锁保护。安装包 71,998,086,438 字节，需要额外的解压空间。请保留 runtime 下的 .part 文件。

```bash
./vision_eval/run.sh live --checkpoint "$weights" --steps 10
./vision_eval/run.sh live --checkpoint "$weights" --level dynamic_moderate --index 9
./vision_eval/run.sh live --checkpoint "$weights" --level dynamic_high --index 9 --noisy
./vision_eval/run.sh live --checkpoint "$weights" --root vision_eval/data/dev_city --scene ModularVictorianCity --index 5
```

live 缺少引擎时直接报错。启动后使用 UE 原生场景、门配置和行人运行器。按 0.02 秒推进 UE 与 MuJoCo，官方行人每 0.1 秒更新控制。5 个方向的深度在同一暂停时刻依次采集，按原模型内参重采样，再合并躯干坐标系下的自身胶囊遮挡。启用实时面板时，第三人称画面默认每步刷新。模型看不到行人真值、未来轨迹或官方机器人路线。

UE 显示采用从 MuJoCo 身体网格简化得到的逐刚体组件，颜色和细节与原始模型会有差异。每秒回读机器人各部件及相机位姿，时钟或几何校验失败时中止。已在 Storagehouse 通过 UE5 启动、机器人姿态回读和五路深度采集检查。50 Hz 表示仿真时间的控制频率，实际运行速度受渲染与跨进程请求影响。

## 场景筛选和结果

--index 是场景、难度对应 JSONL 中从零开始的行号。Storagehouse 静态可规划行号为 0、1、2、3、5、8、9。ModularVictorianCity 开发集静态可规划行号为 3、4、5。其余行号在当前筛选中跨越高度范围或没有连通路线。筛选依据为起点连通区和地面高度正负 5 厘米，仅保证选中的路径层符合约束。城市任务将起终点外扩 50 米内的多分辨率地面样本栅格化为 10 厘米网格。其他地图可能需要额外的数据格式适配。

终止条件包括达到官方目标半径、超时、摔倒或检测到碰撞。30 个身体胶囊在 MuJoCo 子步中采样。静态碰撞通过 UE 沿胶囊轴扫球查询，对脚部留出地面容差。动态碰撞采用相邻时刻实际行人中心的线性插值和胶囊间距。检测存在几何近似和离散采样误差。碰撞后不施加反作用力。

### 默认保存内容

live 和 smoke 默认自动录制。每次运行在 `vision_eval/outputs/` 下建立独立目录，完成后保留六个文件。

| 文件 | 内容 |
| --- | --- |
| replay.mp4 | 50 FPS H.264 仪表板回放，按仿真时间播放 |
| latest.jpg | 运行时覆盖更新，结束时保留最后画面 |
| trace.jsonl | 每步位姿、动作、导航指令、目标及行人 |
| metadata.json | 场景、模型、参数和联合仿真的门体校验摘要 |
| result.json | 测试结果与耗时，offline_ 前缀表示离线测试，runtime_error 表示运行异常 |
| plan.npy | 起点局部坐标系下的全局规划折线 |

每次刷新时将画面直接送入 FFmpeg。运行过程中可见临时文件 `replay.partial.mp4`。到达、碰撞、摔倒、超时、限步或手动终止后自动封装并改名。若发生 Python 异常，程序会尝试保存已录制的部分。首帧生成前退出、强制杀进程、断电或编码失败时可能没有可播放的视频。

旧命令的 `--record` 可省略。只有显式添加 `--save-depth` 才会额外逐步保存模型输入 NPZ，常规测试请去掉此选项。

数据来自 [RAC-NavBench](https://huggingface.co/datasets/SII-ESILab/RAC-NavBench) 作者发布的任务与行人调度，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。UE5 引擎和场景来自 UnrealZoo，遵循其各自许可。

## 复现和回放

`./vision_eval/first_live.sh` 运行 Storagehouse 中等人流行号 9，固定使用第 30000 步快照并自动生成视频。默认 `--start-pose keyframe` 使用 MuJoCo 站姿与零初速。若要对齐 Stage2 原始回放的初始关节角与关节速度，可在 live 或 smoke 命令中指定 `--start-pose stage2`。该选项只读取上级项目的 dodge_v2 步行动作库，按 DodgeTeacher 的静止帧规则选取起始姿态，再对齐官方起点与朝向。

对于只保存了编号 JPG 的旧任务，以下命令仍可补生成视频，已有 MP4 时直接返回文件路径。

```bash
./vision_eval/run.sh replay vision_eval/outputs/20261225-173111-105313
```

### 本机首轮记录

`outputs/20261225-173111-105313` 为 Storagehouse 中等人流行号 9 的 Clean 联合仿真，使用 keyframe 起始姿态。规划长度 11.29 米。运行 2500 步共 50 秒后超时，离起点最远 0.096 米，结束时距目标 9.864 米，未触发碰撞或摔倒。使用已保存的输入与同一快照逐步复算，29 维动作与日志完全一致。停滞原因尚未确定。

`trajectory_check.json` 将 UE 实测行人水平位置与官方 motion.points_cm 按 motion.time_s 线性插值的位置比较。两名移动行人的最大偏差分别为 1.21 和 2.95 米。运行时使用官方行人控制器，无法保证每帧位置完全一致。其余三名站点演员水平位置保持固定。
