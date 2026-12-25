"""Simulation module for MuJoCo and Warp physical dynamics.

MuJoCo 物理仿真与 Warp GPU 动力学桥接模块：
- ``SimulationCfg`` / ``MujocoCfg``: 仿真器与 MuJoCo 物理求解器参数配置；
- ``Simulation``: 多环境向量化仿真主控制器；
- ``TorchArray`` / ``WarpBridge``: 物理状态与 PyTorch/Warp 张量的高效零拷贝桥接接口。
"""

from mjlab.sim.sim import MujocoCfg as MujocoCfg
from mjlab.sim.sim import Simulation as Simulation
from mjlab.sim.sim import SimulationCfg as SimulationCfg
from mjlab.sim.sim_data import TorchArray as TorchArray
from mjlab.sim.sim_data import WarpBridge as WarpBridge
