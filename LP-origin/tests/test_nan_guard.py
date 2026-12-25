"""Tests for NaN guard functionality / 仿真数值异常监控器（NaN Guard）测试.

本测试模块验证仿真数值监控与异常回溯抓取器（NanGuard）的功能：
- 默认静默开销：默认处于禁用状态，无额外内存与运行耗时负担；
- 异常捕获与转储：实时监测 `qpos`, `qvel` 中的 NaN / Inf，触发环形状态回溯转储（Dump to `.npz`）；
- 精准环境索引定位：正确标记触发异常的具体并行环境编号（`nan_env_ids`）；
- 物理模型二进制快照：同步保存当前编译的 MuJoCo 二进制模型（`.mjb`），支持无缝离线复现与调试；
- 复杂机器人模型兼容性（Unitree G1 等完整多自由度多关节系统）；
- 触发单次性保障：单次训练生命周期内仅在首次发生异常时转储一次，避免磁盘空间被迅速耗尽；
- 环形历史缓冲区长度限制：仅保留发生崩溃前最近 $K$ 个时步的历史动力学状态快照；
- 高索引环境自适应采样与 `nan_dump_latest.npz` / `model_latest.mjb` 软链接更新。
"""

import tempfile
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
from conftest import get_test_device

from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.utils.nan_guard import NanGuardCfg


@pytest.fixture
def simple_model():
  """Create a simple MuJoCo model for testing / 创建简易测试用 MuJoCo 模型."""
  xml = """
  <mujoco>
    <worldbody>
      <body>
        <freejoint/>
        <geom type="box" size="0.1 0.1 0.1"/>
      </body>
    </worldbody>
  </mujoco>
  """
  spec = mujoco.MjSpec.from_string(xml)
  return spec.compile()


def test_nan_guard_disabled_by_default(simple_model):
  """NaN guard should be disabled by default with no overhead.
  
  测试 NaN Guard 默认处于关闭状态且步进仿真无额外拦截开销。
  """
  cfg = SimulationCfg()
  sim = Simulation(num_envs=2, cfg=cfg, model=simple_model, device=get_test_device())

  assert not sim.nan_guard.enabled
  sim.step()  # Should not trigger any capture / 不触发任何快照记录


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Likely bug on CPU MjWarp")
def test_nan_guard_captures_and_dumps_on_nan(simple_model):
  """NaN guard should capture states and dump when NaN detected.
  
  测试检测到 NaN 注入时，自动捕获并在临时目录转储包含元数据与历史状态的 npz 文件。
  """
  with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
    cfg = SimulationCfg(
      nan_guard=NanGuardCfg(
        enabled=True,
        buffer_size=5,
        output_dir=tmpdir,
        max_envs_to_dump=2,
      )
    )
    sim = Simulation(num_envs=4, cfg=cfg, model=simple_model, device=get_test_device())

    # Run a few steps to populate buffer / 步进数步填充环形缓冲区
    for _ in range(3):
      sim.step()

    # Inject NaN into environment 1 / 向环境 1 注入 NaN
    sim.data.qpos[1, 0] = float("nan")

    # Next step should trigger dump / 下一步执行检测并触发转储
    sim.step()

    # Check that timestamped dump file was created / 检查生成时间戳命名的转储文件
    dump_files = [
      f for f in Path(tmpdir).glob("nan_dump_*.npz") if "latest" not in f.name
    ]
    assert len(dump_files) == 1

    # Load and inspect the dump / 读取并验证转储元数据
    dump = np.load(dump_files[0], allow_pickle=True)
    metadata = dump["_metadata"].item()

    assert metadata["num_envs_total"] == 4
    assert metadata["num_envs_dumped"] == 1
    assert 1 in metadata["nan_env_ids"]
    assert metadata["buffer_size"] == 4

    # Check that states were captured / 检查各时步动力学状态均已捕获
    assert "states_step_000000" in dump
    assert "states_step_000001" in dump
    assert "states_step_000002" in dump
    assert "states_step_000003" in dump

    # Verify state shape: (num_envs_dumped, state_size) / 验证状态张量形状
    state = dump["states_step_000000"]
    assert state.shape[0] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Likely bug on CPU MjWarp")
def test_nan_guard_detects_correct_env_ids(simple_model):
  """NaN guard should correctly identify which environments have NaN/Inf.
  
  测试同时向多个环境注入不同类型的数值异常（NaN 与 Inf）时，能准确解析对应环境 ID 集合。
  """
  with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
    cfg = SimulationCfg(
      nan_guard=NanGuardCfg(enabled=True, buffer_size=5, output_dir=tmpdir)
    )
    sim = Simulation(num_envs=10, cfg=cfg, model=simple_model, device=get_test_device())

    # Run a few steps to populate buffer
    for _ in range(3):
      sim.step()

    # Inject NaN/Inf into environments 2, 5, and 7 (in state variables)
    # 分别向环境 2, 5, 7 注入异常
    sim.data.qpos[2, 0] = float("nan")
    sim.data.qvel[5, 1] = float("nan")
    sim.data.qvel[7, 2] = float("inf")

    # Next step should trigger dump
    sim.step()

    # Load and inspect the dump
    dump_files = [
      f for f in Path(tmpdir).glob("nan_dump_*.npz") if "latest" not in f.name
    ]
    assert len(dump_files) == 1

    dump = np.load(dump_files[0], allow_pickle=True)
    metadata = dump["_metadata"].item()

    # Should detect exactly the environments with NaN/Inf / 验证精准捕获 2, 5, 7
    nan_env_ids = set(metadata["nan_env_ids"])
    assert nan_env_ids == {2, 5, 7}, f"Expected {{2, 5, 7}}, got {nan_env_ids}"


def test_nan_guard_saves_model(simple_model):
  """NaN guard should save model file alongside state dump.
  
  测试转储异常状态的同时保存对应的二进制模型快照（.mjb）。
  """
  with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
    cfg = SimulationCfg(
      nan_guard=NanGuardCfg(enabled=True, buffer_size=5, output_dir=tmpdir)
    )
    sim = Simulation(num_envs=2, cfg=cfg, model=simple_model, device=get_test_device())

    # Inject NaN and trigger dump / 注入 NaN 触发转储
    sim.data.qpos[0, 0] = float("nan")
    sim.step()

    # Check that both dump and model files were created / 验证数据文件与模型文件均已生成
    dump_files = [
      f for f in Path(tmpdir).glob("nan_dump_*.npz") if "latest" not in f.name
    ]
    model_files = [
      f for f in Path(tmpdir).glob("model_*.mjb") if "latest" not in f.name
    ]
    assert len(dump_files) == 1
    assert len(model_files) == 1

    # Verify model file can be loaded / 验证生成的二进制模型能够正常载入
    dump = np.load(dump_files[0], allow_pickle=True)
    metadata = dump["_metadata"].item()
    model_path = Path(tmpdir) / metadata["model_file"]
    assert model_path.exists()

    # Load model and verify it's valid / 检验加载后的模型自由度与原始一致
    loaded_model = mujoco.MjModel.from_binary_path(str(model_path))
    assert loaded_model.nq == simple_model.nq
    assert loaded_model.nv == simple_model.nv


@pytest.mark.slow
def test_nan_guard_with_complex_model():
  """NaN guard should work with complex robot model.
  
  测试 NaN Guard 在高自由度复杂仿人机器人（Unitree G1）仿真环境下的兼容性与状态回放能力。
  """
  import mjlab.tasks  # noqa: F401
  from mjlab.scene import Scene
  from mjlab.tasks.registry import load_env_cfg

  scene = Scene(
    load_env_cfg("Mjlab-CircularGoal-Flat-G1Rw-Pure-v6").scene,
    device=get_test_device(),
  )
  model = scene.compile()

  with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
    cfg = SimulationCfg(
      nan_guard=NanGuardCfg(enabled=True, buffer_size=3, output_dir=tmpdir)
    )
    sim = Simulation(num_envs=2, cfg=cfg, model=model, device=get_test_device())

    # Run a few steps / 预先推进仿真
    for _ in range(2):
      sim.step()

    # Inject NaN and trigger dump / 注入 NaN 触发快照
    sim.data.qpos[0, 0] = float("nan")
    sim.step()

    # Verify dump and model files were created / 检验转储生成
    dump_files = [
      f for f in Path(tmpdir).glob("nan_dump_*.npz") if "latest" not in f.name
    ]
    model_files = [
      f for f in Path(tmpdir).glob("model_*.mjb") if "latest" not in f.name
    ]
    assert len(dump_files) == 1
    assert len(model_files) == 1

    # Load the saved model and verify it matches
    dump = np.load(dump_files[0], allow_pickle=True)
    metadata = dump["_metadata"].item()
    model_path = Path(tmpdir) / metadata["model_file"]

    loaded_model = mujoco.MjModel.from_binary_path(str(model_path))
    assert loaded_model.nq == model.nq
    assert loaded_model.nv == model.nv
    assert loaded_model.nu == model.nu  # Check actuators too

    # Verify we can create MjData and restore a state / 验证可创建 MjData 并还原历史物理状态
    loaded_data = mujoco.MjData(loaded_model)
    state = dump["states_step_000000"][0]
    mujoco.mj_setState(
      loaded_model, loaded_data, state, mujoco.mjtState.mjSTATE_PHYSICS
    )
    mujoco.mj_forward(loaded_model, loaded_data)

    # Data should be valid (no NaN in derived quantities after forward)
    # 验证载入的状态在正向运动学计算后数值合法
    assert not np.isnan(loaded_data.qpos).any()


def test_nan_guard_only_dumps_once(simple_model):
  """NaN guard should only dump once per training run.
  
  测试 NaN Guard 在单次运行中只转储一次，后续再次发生异常时不重复生成文件。
  """
  with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
    cfg = SimulationCfg(
      nan_guard=NanGuardCfg(enabled=True, buffer_size=5, output_dir=tmpdir)
    )
    sim = Simulation(num_envs=2, cfg=cfg, model=simple_model, device=get_test_device())

    # Inject NaN / 第一次注入 NaN
    sim.data.qpos[0, 0] = float("nan")
    sim.step()

    # Should have exactly one timestamped dump / 应产生且仅产生一个转储文件
    dump_files = [
      f for f in Path(tmpdir).glob("nan_dump_*.npz") if "latest" not in f.name
    ]
    assert len(dump_files) == 1

    # Inject another NaN / 再次注入 NaN
    sim.data.qpos[1, 0] = float("nan")
    sim.step()

    # Should still have only one timestamped dump / 文件数保持为 1
    dump_files = [
      f for f in Path(tmpdir).glob("nan_dump_*.npz") if "latest" not in f.name
    ]
    assert len(dump_files) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Likely bug on CPU MjWarp")
def test_nan_guard_respects_buffer_size(simple_model):
  """NaN guard should only keep last K states in buffer.
  
  测试环形缓冲区严格按配置的 buffer_size 容量滚动保留最新的 K 步状态。
  """
  with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
    cfg = SimulationCfg(
      nan_guard=NanGuardCfg(enabled=True, buffer_size=3, output_dir=tmpdir)
    )
    sim = Simulation(num_envs=2, cfg=cfg, model=simple_model, device=get_test_device())

    # Run 10 steps / 运行 10 步
    for _ in range(10):
      sim.step()

    # Inject NaN / 注入 NaN
    sim.data.qpos[0, 0] = float("nan")
    sim.step()

    # Load dump / 检验转储内容
    dump_files = [
      f for f in Path(tmpdir).glob("nan_dump_*.npz") if "latest" not in f.name
    ]
    dump = np.load(dump_files[0], allow_pickle=True)

    # Should only have 3 states (buffer size) / 仅保留 3 个时步
    state_keys = [k for k in dump.keys() if k.startswith("states_step_")]
    assert len(state_keys) == 3

    # Should be the last 3 steps (steps 8, 9, 10 where step 10 has NaN)
    assert "states_step_000008" in dump
    assert "states_step_000009" in dump
    assert "states_step_000010" in dump


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Likely bug on CPU MjWarp")
def test_nan_guard_captures_high_indexed_envs(simple_model):
  """NaN guard should capture NaN in high-indexed environments beyond max_envs_to_dump.
  
  测试当高环境编号（如索引 7）发生 NaN 时，即使大于 max_envs_to_dump 也能正确采纳该环境并转储。
  """
  with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
    cfg = SimulationCfg(
      nan_guard=NanGuardCfg(
        enabled=True, buffer_size=5, output_dir=tmpdir, max_envs_to_dump=3
      )
    )
    sim = Simulation(num_envs=10, cfg=cfg, model=simple_model, device=get_test_device())

    for _ in range(3):
      sim.step()

    sim.data.qpos[7, 0] = float("nan")
    sim.step()

    dump_files = [
      f for f in Path(tmpdir).glob("nan_dump_*.npz") if "latest" not in f.name
    ]
    assert len(dump_files) == 1

    dump = np.load(dump_files[0], allow_pickle=True)
    metadata = dump["_metadata"].item()

    assert 7 in metadata["nan_env_ids"]
    assert 7 in metadata["dumped_env_ids"]
    assert metadata["num_envs_total"] == 10
    assert metadata["num_envs_dumped"] == 1

    state = dump["states_step_000000"]
    assert state.shape[0] == 1


def test_nan_guard_creates_latest_symlinks(simple_model):
  """NaN guard should create latest symlinks that work correctly.
  
  测试 NanGuard 自动创建指向最新崩溃转储与模型的软链接（nan_dump_latest.npz & model_latest.mjb）。
  """
  with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
    cfg = SimulationCfg(
      nan_guard=NanGuardCfg(enabled=True, buffer_size=5, output_dir=tmpdir)
    )
    sim = Simulation(num_envs=2, cfg=cfg, model=simple_model, device=get_test_device())

    sim.data.qpos[0, 0] = float("nan")
    sim.step()

    latest_dump = Path(tmpdir) / "nan_dump_latest.npz"
    latest_model = Path(tmpdir) / "model_latest.mjb"

    # Verify symlinks exist / 验证软链接已创建
    assert latest_dump.exists()
    assert latest_model.exists()
    assert latest_dump.is_symlink()
    assert latest_model.is_symlink()

    # Load via symlink and verify it works / 通过软链接读取内容
    dump = np.load(latest_dump, allow_pickle=True)
    metadata = dump["_metadata"].item()

    # Metadata should reference the timestamped model file / 元数据记录指向实际模型文件
    assert metadata["model_file"].startswith("model_")
    assert metadata["model_file"].endswith(".mjb")
    assert (Path(tmpdir) / metadata["model_file"]).exists()

    # Loading via symlink should work / 软链接加载模型有效
    loaded_model = mujoco.MjModel.from_binary_path(str(latest_model))
    assert loaded_model.nq == simple_model.nq
