r"""Tests for builtin_sensor.py (内置传感器测试).

本测试模块验证 MuJoCo 原生内置传感器（BuiltinSensor）的配置构建与数据解析能力：
1. 关节位置传感器（jointpos）和加速度计传感器（accelerometer）等内置传感器的初始化与张量输出形状。
2. 多传感器在场景（Scene）中的编排与协同更新。
3. 传感器对象引用配置（ObjRef）的合法性检验（如 joint 类型、site 类型、body 类型的绑定约束）。
4. XML 原生预定义传感器的自动发现（Auto-discovery）机制与重名冲突校验。
5. 传感器参数（如低通滤波截止频率 `cutoff`）的下发验证。
"""

from __future__ import annotations

import mujoco
import pytest
import torch
from conftest import get_test_device

from mjlab.entity import EntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sensor.builtin_sensor import BuiltinSensorCfg, ObjRef
from mjlab.sim.sim import Simulation, SimulationCfg


@pytest.fixture(scope="module")
def device():
  """Test device fixture (测试运行设备)."""
  return get_test_device()


@pytest.fixture(scope="module")
def articulated_robot_xml():
  """XML for a simple articulated robot with joints (简单铰接机器人 XML 描述)."""
  return """
    <mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1" pos="0 0 0"/>
        <body name="base" pos="0 0 1">
          <freejoint name="free_joint"/>
          <geom name="base_geom" type="box" size="0.2 0.2 0.1" mass="5.0"/>
          <site name="base_site" pos="0 0 0"/>
          <body name="link1" pos="0.3 0 0">
            <joint name="joint1" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
            <geom name="link1_geom" type="box" size="0.1 0.1 0.1" mass="1.0"/>
            <site name="link1_site" pos="0 0 0"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
  """


@pytest.fixture(scope="module")
def robot_with_xml_sensors():
  """XML for robot with sensors already defined in the XML (自带 XML 传感器的机器人模型)."""
  return """
    <mujoco>
      <worldbody>
        <body name="base" pos="0 0 1">
          <freejoint name="free_joint"/>
          <geom name="base_geom" type="box" size="0.2 0.2 0.1" mass="5.0"/>
          <site name="base_site" pos="0 0 0"/>
          <body name="link1" pos="0.3 0 0">
            <joint name="joint1" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
            <geom name="link1_geom" type="box" size="0.1 0.1 0.1" mass="1.0"/>
            <site name="link1_site" pos="0 0 0"/>
          </body>
        </body>
      </worldbody>
      <sensor>
        <jointpos name="xml_joint_sensor" joint="joint1"/>
        <accelerometer name="xml_accel_sensor" site="base_site"/>
        <gyro name="xml_gyro_sensor" site="link1_site"/>
      </sensor>
    </mujoco>
  """


def test_jointpos_sensor(articulated_robot_xml, device):
  """Verify joint pos sensor returns correctly shaped tensor for scalar joint values.
  
  验证关节位置传感器在标量关节上能够返回形状正确的张量 (num_envs, 1)。
  """
  entity_cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(articulated_robot_xml)
  )

  jointpos_sensor_cfg = BuiltinSensorCfg(
    name="joint1_pos",
    sensor_type="jointpos",
    obj=ObjRef(type="joint", name="joint1", entity="robot"),
  )

  scene_cfg = SceneCfg(
    num_envs=2,
    env_spacing=3.0,
    entities={"robot": entity_cfg},
    sensors=(jointpos_sensor_cfg,),
  )

  scene = Scene(scene_cfg, device)
  model = scene.compile()
  sim_cfg = SimulationCfg(njmax=20)
  sim = Simulation(num_envs=2, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)

  sensor = scene["robot/joint1_pos"]
  sim.step()
  data = sensor.data

  assert isinstance(data, torch.Tensor)
  assert data.shape == (2, 1)


def test_accelerometer_sensor(articulated_robot_xml, device):
  """Verify accelerometer reads non-zero acceleration when robot is on floor.
  
  验证加速度计传感器能够感知重力加速度与接触冲击，输出形状为 (num_envs, 3) 且具有非零数值。
  """
  entity_cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(articulated_robot_xml)
  )

  accel_sensor_cfg = BuiltinSensorCfg(
    name="base_accel",
    sensor_type="accelerometer",
    obj=ObjRef(type="site", name="base_site", entity="robot"),
  )

  scene_cfg = SceneCfg(
    num_envs=2,
    env_spacing=3.0,
    entities={"robot": entity_cfg},
    sensors=(accel_sensor_cfg,),
  )

  scene = Scene(scene_cfg, device)
  model = scene.compile()
  sim_cfg = SimulationCfg(njmax=20)
  sim = Simulation(num_envs=2, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)

  sensor = scene["robot/base_accel"]

  # Step to make robot fall (步进仿真使机器人下落碰撞地面).
  for _ in range(100):
    sim.step()

  data = sensor.data

  assert isinstance(data, torch.Tensor)
  assert data.shape == (2, 3)
  assert torch.any(torch.abs(data) > 0)


def test_multiple_sensors(articulated_robot_xml, device):
  """Verify multiple sensors can be registered and return correctly shaped data.
  
  验证场景中同时注册多个不同类型传感器（jointpos, jointvel, gyro）时的数据解析正确性。
  """
  entity_cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(articulated_robot_xml)
  )

  jointpos_cfg = BuiltinSensorCfg(
    name="joint1_pos",
    sensor_type="jointpos",
    obj=ObjRef(type="joint", name="joint1", entity="robot"),
  )
  jointvel_cfg = BuiltinSensorCfg(
    name="joint1_vel",
    sensor_type="jointvel",
    obj=ObjRef(type="joint", name="joint1", entity="robot"),
  )
  gyro_cfg = BuiltinSensorCfg(
    name="base_gyro",
    sensor_type="gyro",
    obj=ObjRef(type="site", name="base_site", entity="robot"),
  )

  scene_cfg = SceneCfg(
    num_envs=1,
    env_spacing=3.0,
    entities={"robot": entity_cfg},
    sensors=(jointpos_cfg, jointvel_cfg, gyro_cfg),
  )

  scene = Scene(scene_cfg, device)
  model = scene.compile()
  sim_cfg = SimulationCfg(njmax=20)
  sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)

  jointpos_sensor = scene["robot/joint1_pos"]
  jointvel_sensor = scene["robot/joint1_vel"]
  gyro_sensor = scene["robot/base_gyro"]

  sim.step()

  pos_data = jointpos_sensor.data
  vel_data = jointvel_sensor.data
  gyro_data = gyro_sensor.data

  assert pos_data.shape == (1, 1)
  assert vel_data.shape == (1, 1)
  assert gyro_data.shape == (1, 3)


def test_error_on_invalid_ref():
  """Verify ValueError is raised when ref provided for unsupported sensor type.
  
  验证对于不支持相对参考系 (ref) 的传感器类型配置了 ref 时正确抛出 ValueError。
  """
  with pytest.raises(ValueError, match="does not support ref specification"):
    BuiltinSensorCfg(
      name="invalid_sensor",
      sensor_type="jointpos",
      obj=ObjRef(type="joint", name="joint1", entity="robot"),
      ref=ObjRef(type="body", name="base"),
    )


def test_error_on_missing_obj():
  """Verify ValueError is raised when obj is not provided for required sensor type.
  
  验证必需指定绑定对象 (obj) 的传感器类型未传 obj 时抛出 ValueError。
  """
  with pytest.raises(ValueError, match="requires obj with type='joint'"):
    BuiltinSensorCfg(
      name="invalid_sensor",
      sensor_type="jointpos",
    )


def test_error_on_wrong_obj_type_for_site_sensor():
  """Verify ValueError is raised when wrong obj type is used for site sensor.
  
  验证加速度计等基于 site 的传感器绑定非 site 对象时抛出类型错误异常。
  """
  with pytest.raises(ValueError, match="requires obj.type='site'"):
    BuiltinSensorCfg(
      name="invalid_sensor",
      sensor_type="accelerometer",
      obj=ObjRef(type="body", name="base"),
    )


def test_error_on_wrong_obj_type_for_body_sensor():
  """Verify ValueError is raised when wrong obj type is used for body sensor.
  
  验证基于 body 的传感器（如 subtreecom）绑定非 body 对象时抛出类型错误异常。
  """
  with pytest.raises(ValueError, match="requires obj.type='body'"):
    BuiltinSensorCfg(
      name="invalid_sensor",
      sensor_type="subtreecom",
      obj=ObjRef(type="site", name="base"),
    )


def test_error_on_wrong_obj_type_for_joint_sensor():
  """Verify ValueError is raised when wrong obj type is used for joint sensor.
  
  验证关节传感器（如 jointvel）绑定非 joint 对象时抛出异常。
  """
  with pytest.raises(ValueError, match="requires obj.type='joint'"):
    BuiltinSensorCfg(
      name="invalid_sensor",
      sensor_type="jointvel",
      obj=ObjRef(type="body", name="base"),
    )


def test_spatial_frame_sensor_accepts_multiple_types():
  """Verify spatial frame sensors accept body, xbody, geom, site, camera.
  
  验证空间坐标系传感器（framepos 等）允许绑定多种类型的几何载体（body, xbody, geom, site, camera）。
  """
  BuiltinSensorCfg(
    name="frame_sensor_body",
    sensor_type="framepos",
    obj=ObjRef(type="body", name="test"),
  )
  BuiltinSensorCfg(
    name="frame_sensor_xbody",
    sensor_type="framepos",
    obj=ObjRef(type="xbody", name="test"),
  )
  BuiltinSensorCfg(
    name="frame_sensor_geom",
    sensor_type="framepos",
    obj=ObjRef(type="geom", name="test"),
  )
  BuiltinSensorCfg(
    name="frame_sensor_site",
    sensor_type="framepos",
    obj=ObjRef(type="site", name="test"),
  )
  BuiltinSensorCfg(
    name="frame_sensor_camera",
    sensor_type="framepos",
    obj=ObjRef(type="camera", name="test"),
  )


def test_xml_sensors_auto_discovered(robot_with_xml_sensors, device):
  """Verify sensors defined in entity XML are automatically discovered and exposed.
  
  验证实体 XML 中已经显式声明的 `<sensor>` 元素能够被场景模块自动发现并封装为传感器对象。
  """
  entity_cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(robot_with_xml_sensors)
  )

  scene_cfg = SceneCfg(
    num_envs=2,
    env_spacing=3.0,
    entities={"robot": entity_cfg},
    sensors=(),
  )

  scene = Scene(scene_cfg, device)
  model = scene.compile()
  sim_cfg = SimulationCfg(njmax=20)
  sim = Simulation(num_envs=2, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)

  joint_sensor = scene["robot/xml_joint_sensor"]
  accel_sensor = scene["robot/xml_accel_sensor"]
  gyro_sensor = scene["robot/xml_gyro_sensor"]

  sim.step()

  joint_data = joint_sensor.data
  accel_data = accel_sensor.data
  gyro_data = gyro_sensor.data

  assert isinstance(joint_data, torch.Tensor)
  assert joint_data.shape == (2, 1)
  assert isinstance(accel_data, torch.Tensor)
  assert accel_data.shape == (2, 3)
  assert isinstance(gyro_data, torch.Tensor)
  assert gyro_data.shape == (2, 3)


def test_builtin_sensor_errors_on_duplicate_name(robot_with_xml_sensors, device):
  """Verify BuiltinSensorCfg throws error when name conflicts with XML sensor.
  
  验证当 SceneCfg 中添加的 BuiltinSensorCfg 名称与 XML 中已定义的传感器名称发生冲突时抛出 ValueError。
  """
  entity_cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(robot_with_xml_sensors)
  )

  duplicate_sensor_cfg = BuiltinSensorCfg(
    name="xml_joint_sensor",
    sensor_type="jointpos",
    obj=ObjRef(type="joint", name="joint1", entity="robot"),
  )

  scene_cfg = SceneCfg(
    num_envs=2,
    env_spacing=3.0,
    entities={"robot": entity_cfg},
    sensors=(duplicate_sensor_cfg,),
  )

  with pytest.raises(ValueError, match="defined in both entity XML and scene config"):
    Scene(scene_cfg, device)


def test_cutoff_parameter(articulated_robot_xml, device):
  """Verify cutoff parameter propagates to MuJoCo model.
  
  验证配置中的低通滤波器截止频率 (cutoff) 正确传递至编译后的底层 MuJoCo 模型。
  """
  entity_cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(articulated_robot_xml)
  )

  sensor_cfg = BuiltinSensorCfg(
    name="joint1_pos",
    sensor_type="jointpos",
    obj=ObjRef(type="joint", name="joint1", entity="robot"),
    cutoff=0.01,
  )

  scene_cfg = SceneCfg(
    num_envs=1,
    env_spacing=3.0,
    entities={"robot": entity_cfg},
    sensors=(sensor_cfg,),
  )

  scene = Scene(scene_cfg, device)
  model = scene.compile()
  sim_cfg = SimulationCfg(njmax=20)
  sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)

  sensor = sim.mj_model.sensor("robot/joint1_pos")
  assert sensor.cutoff[0] == 0.01
