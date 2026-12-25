"""Shared test fixtures and utilities.

单元测试共享固件与辅助构建工具 (Pytest Fixtures)
-----------------------------------------------
为单元测试和集成测试提供轻量级环境配置、模型资产注入与仿真初始化固件：
1. `configure_test_environment`: 全局会话级固件，自动开启 Warp quiet 模式避免控制台输出冗长编译信息
2. `get_test_device`: 自动探测并返回首选计算设备 (CUDA优先，支持环境变量 FORCE_CPU=1)
3. `load_fixture_xml` / `create_entity_from_fixture`: 从 fixtures 目录动态读取测试用 MJCF XML 模型
4. `initialize_entity`: 便捷构造并编译 `Simulation` 仿真器，并将实体绑定至 GPU/CPU 显存
5. 预置机器人与环境 XML: `fixed_base_box_xml`, `floating_base_box_xml`, `biped_xml` 等
"""

import os
from pathlib import Path

import mujoco
import pytest
import torch
import warp as wp

from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.sim.sim import Simulation, SimulationCfg


@pytest.fixture(scope="session", autouse=True)
def configure_test_environment():
  """Configure test environment settings automatically for all tests.

  自动静音 Warp JIT 编译日志，保持测试控制台整洁。
  """
  wp.config.quiet = True


def get_test_device() -> str:
  """Get device for testing, preferring CUDA if available.

  获取用于测试的计算设备字符串，支持通过环境变量 FORCE_CPU=1 强制走 CPU 逻辑。

  Can be overridden with FORCE_CPU=1 environment variable to test
  CPU-only behavior on GPU machines.
  """
  if os.environ.get("FORCE_CPU") == "1":
    return "cpu"
  return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture
def fixtures_dir() -> Path:
  """Path to test fixtures directory. 测试资源夹路径。"""
  return Path(__file__).parent / "fixtures"


def load_fixture_xml(fixture_name: str) -> str:
  """Load XML content from fixture file.

  读取指定名字的测试 MJCF XML 文本。

  Args:
    fixture_name: Name of the fixture file (without .xml extension) or full path.

  Returns:
    XML content as string.
  """
  fixtures_path = Path(__file__).parent / "fixtures"
  if not fixture_name.endswith(".xml"):
    fixture_name = f"{fixture_name}.xml"
  fixture_file = fixtures_path / fixture_name
  return fixture_file.read_text()


def create_entity_with_actuator(xml_string: str, actuator_cfg):
  """Create entity with actuator from XML string.

  根据 XML 文本与执行器配置创建受驱机器人实体。

  Args:
    xml_string: MuJoCo XML model string.
    actuator_cfg: Actuator configuration.

  Returns:
    Entity instance.
  """
  cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(xml_string),
    articulation=EntityArticulationInfoCfg(actuators=(actuator_cfg,)),
  )
  return Entity(cfg)


def create_entity_from_fixture(fixture_name: str, actuator_cfg=None):
  """Create entity from fixture file.

  根据固件文件名快速加载实体。

  Args:
    fixture_name: Name of the fixture file (without .xml extension).
    actuator_cfg: Optional actuator configuration.

  Returns:
    Entity instance.
  """
  xml_string = load_fixture_xml(fixture_name)
  if actuator_cfg is not None:
    return create_entity_with_actuator(xml_string, actuator_cfg)
  cfg = EntityCfg(spec_fn=lambda: mujoco.MjSpec.from_string(xml_string))
  return Entity(cfg)


def initialize_entity(entity: Entity, device: str, num_envs: int = 1):
  """Initialize entity with simulation.

  编译实体并初始化绑定 Simulation 仿真实例。

  Args:
    entity: Entity to initialize.
    device: Device to use ("cpu" or "cuda").
    num_envs: Number of environments.

  Returns:
    Tuple of (entity, simulation).
  """
  model = entity.compile()
  sim_cfg = SimulationCfg()
  sim = Simulation(num_envs=num_envs, cfg=sim_cfg, model=model, device=device)
  entity.initialize(model, sim.model, sim.data, device)
  return entity, sim


# =============================================================================
# XML Fixture Loaders (内置 XML 固件生成器)
# =============================================================================


@pytest.fixture
def fixed_base_box_xml() -> str:
  """Load fixed base box XML fixture. 固定底座方块 XML。"""
  return load_fixture_xml("fixed_base_box")


@pytest.fixture
def floating_base_box_xml() -> str:
  """Load floating base box XML fixture. 浮动底座方块 XML。"""
  return load_fixture_xml("floating_base_box")


@pytest.fixture
def fixed_base_articulated_xml() -> str:
  """Load fixed base articulated robot XML fixture. 固定底座多连杆关节机器人 XML。"""
  return load_fixture_xml("fixed_base_articulated")


@pytest.fixture
def floating_base_articulated_xml() -> str:
  """Load floating base articulated robot XML fixture. 浮动基座多连杆机器人 XML。"""
  return load_fixture_xml("floating_base_articulated")


@pytest.fixture
def biped_xml() -> str:
  """Load biped robot XML fixture with ground plane. 双足机器人测试 XML。"""
  return load_fixture_xml("biped")


@pytest.fixture
def robot_with_floor_xml() -> str:
  """XML for a floating body above a ground plane. 悬浮于地面上方的刚体 XML。"""
  return """
    <mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="10 10 0.1" pos="0 0 0"/>
        <body name="base" pos="0 0 2">
          <freejoint name="free_joint"/>
          <geom name="base_geom" type="box" size="0.2 0.2 0.1" mass="5.0"/>
          <site name="base_site" pos="0 0 -0.1"/>
        </body>
      </worldbody>
    </mujoco>
  """


@pytest.fixture
def falling_box_xml() -> str:
  """XML for a box that can fall onto a ground plane. 可自由坠落到地面的小球方块 XML。"""
  return """
    <mujoco>
      <worldbody>
        <body name="ground" pos="0 0 0">
          <geom name="ground_geom" type="plane" size="5 5 0.1" rgba="0.5 0.5 0.5 1"/>
        </body>
        <body name="box" pos="0 0 0.5">
          <freejoint name="box_joint"/>
          <geom name="box_geom" type="box" size="0.1 0.1 0.1" rgba="0.8 0.3 0.3 1"
            mass="1.0"/>
        </body>
      </worldbody>
    </mujoco>
  """
