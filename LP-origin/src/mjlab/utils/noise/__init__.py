"""Noise models and noise configurations for observations.

传感器与观测噪声模型包 (Observation Noise Models)
------------------------------------------------
提供面向 Sim-to-Real 的多样化观测噪声注入机制：
1. 噪声配置项 (Noise Configurations):
   - `ConstantNoiseCfg`: 恒定偏置噪声项
   - `UniformNoiseCfg`: 均匀分布随机噪声项
   - `GaussianNoiseCfg`: 高斯正态分布随机噪声项
2. 复合噪声模型 (Noise Models):
   - `NoiseModel`: 瞬时时变白噪声模型 (时步级独立采样)
   - `NoiseModelWithAdditiveBias`: 回合恒定偏置 + 瞬时白噪声组合模型 (模拟传感器硬件零漂 + 高斯测量噪声)
"""

from mjlab.utils.noise.noise_cfg import ConstantNoiseCfg as ConstantNoiseCfg
from mjlab.utils.noise.noise_cfg import GaussianNoiseCfg as GaussianNoiseCfg
from mjlab.utils.noise.noise_cfg import NoiseCfg as NoiseCfg
from mjlab.utils.noise.noise_cfg import NoiseModelCfg as NoiseModelCfg
from mjlab.utils.noise.noise_cfg import (
  NoiseModelWithAdditiveBiasCfg as NoiseModelWithAdditiveBiasCfg,
)
from mjlab.utils.noise.noise_cfg import UniformNoiseCfg as UniformNoiseCfg
from mjlab.utils.noise.noise_model import NoiseModel as NoiseModel
from mjlab.utils.noise.noise_model import (
  NoiseModelWithAdditiveBias as NoiseModelWithAdditiveBias,
)
