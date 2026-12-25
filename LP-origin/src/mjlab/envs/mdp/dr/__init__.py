"""Domain randomization functions.

领域随机化 (Domain Randomization, DR) 核心接口模块
--------------------------------------------------
提供面向 Sim-to-Real 的多物理维度参数随机化功能集：
1. 算子与分布 (Types & Distributions):
   - `Operation` (abs, scale, add), `Distribution` (uniform, log_uniform, gaussian)
2. 几何碰撞体属性 (Geom DR):
   - `geom_friction` (摩擦系数), `geom_pos`, `geom_quat`, `geom_rgba`, `geom_size`
3. 刚体动力学参数 (Body DR):
   - `body_mass` (质量), `body_ipos`/`body_com_offset` (质心偏移), `pseudo_inertia` (伪惯量张量), `body_pos`, `body_quat`
4. 关节与自由度动力学 (Joint / DOF DR):
   - `joint_damping`/`dof_damping` (阻尼), `joint_armature`/`dof_armature` (转子电枢惯量),
   - `joint_friction`/`dof_frictionloss` (静/动干摩擦损失), `joint_stiffness` (刚度),
   - `encoder_bias` (关节编码器零点偏置), `joint_limits`, `joint_default_pos`
5. 肌腱动力学 (Tendon DR):
   - `tendon_stiffness`, `tendon_damping`, `tendon_frictionloss`, `tendon_armature`
6. 传感器与视觉相机 (Camera DR):
   - `cam_pos`, `cam_quat`, `cam_fovy`, `cam_intrinsic` (内参扰动)
7. 环境光照与材质外观 (Light & Material DR):
   - `light_pos`, `light_dir`, `mat_rgba` (颜色与反光率纹理)
8. 执行机构与通信延迟 (Actuator DR):
   - `pd_gains` ($k_p, k_d$ 增益), `effort_limits` (最大输出力矩截断), `sync_actuator_delays` (延迟步数随机化)
"""

# Types and built-in instances.
# isort: split
from ._types import Distribution as Distribution
from ._types import Operation as Operation
from ._types import abs as abs
from ._types import add as add
from ._types import gaussian as gaussian
from ._types import log_uniform as log_uniform
from ._types import scale as scale
from ._types import uniform as uniform

# Geom.
# isort: split
from .geom import geom_friction as geom_friction
from .geom import geom_pos as geom_pos
from .geom import geom_quat as geom_quat
from .geom import geom_rgba as geom_rgba
from .geom import geom_size as geom_size

# Body.
# isort: split
from .body import body_com_offset as body_com_offset
from .body import body_ipos as body_ipos
from .body import body_mass as body_mass
from .body import body_pos as body_pos
from .body import body_quat as body_quat
from .body import pseudo_inertia as pseudo_inertia

# Joint / DOF.
# isort: split
from .joint import dof_armature as dof_armature
from .joint import dof_damping as dof_damping
from .joint import dof_frictionloss as dof_frictionloss
from .joint import encoder_bias as encoder_bias
from .joint import jnt_range as jnt_range
from .joint import jnt_stiffness as jnt_stiffness
from .joint import joint_armature as joint_armature
from .joint import joint_damping as joint_damping
from .joint import joint_default_pos as joint_default_pos
from .joint import joint_friction as joint_friction
from .joint import joint_limits as joint_limits
from .joint import joint_stiffness as joint_stiffness
from .joint import qpos0 as qpos0

# Site.
# isort: split
from .site import site_pos as site_pos
from .site import site_quat as site_quat

# Tendon.
# isort: split
from .tendon import tendon_armature as tendon_armature
from .tendon import tendon_damping as tendon_damping
from .tendon import tendon_friction as tendon_friction
from .tendon import tendon_frictionloss as tendon_frictionloss
from .tendon import tendon_stiffness as tendon_stiffness

# Camera.
# isort: split
from .camera import cam_fovy as cam_fovy
from .camera import cam_intrinsic as cam_intrinsic
from .camera import cam_pos as cam_pos
from .camera import cam_quat as cam_quat

# Light.
# isort: split
from .light import light_dir as light_dir
from .light import light_pos as light_pos

# Material.
# isort: split
from .material import mat_rgba as mat_rgba

# Actuator.
# isort: split
from .actuator import effort_limits as effort_limits
from .actuator import pd_gains as pd_gains
from .actuator import sync_actuator_delays as sync_actuator_delays
