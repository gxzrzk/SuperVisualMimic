"""Environment wrappers for mjlab.

环境包装器扩展包 (Environment Wrappers)
-------------------------------------
提供强化学习交互环境的外层功能包装：
- `VideoRecorder`: 自动交互视频录制包装器（支持步数/回合触发器、环境 0 画面捕获与 mediapy 视频写入）
"""

from mjlab.utils.wrappers.video_recorder import VideoRecorder as VideoRecorder
