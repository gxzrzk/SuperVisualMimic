"""Buffer utilities.

历史观测与延迟时间序列缓冲区工具模块 (Buffer Utilities)
-------------------------------------------------------
提供强化学习时序观测与硬件通信延迟建模专用的张量环形缓冲区：
1. `CircularBuffer`: 定长批量环形历史缓冲区（支持首次推入自动回填、独立分环境重置、LIFO 逆序检索）
2. `DelayBuffer`: 随机时延观测模拟器（基于 CircularBuffer，支持步进周期更新、相位错位与保持概率）
"""

from mjlab.utils.buffers.circular_buffer import CircularBuffer as CircularBuffer
from mjlab.utils.buffers.delay_buffer import DelayBuffer as DelayBuffer
