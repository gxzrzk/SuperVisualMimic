"""Logging utilities for colored terminal output.

彩色终端输出与日志工具模块 (Logging Utilities)
----------------------------------------------
提供终端 ANSI 彩色高亮打印辅助函数：
- `print_info`: 根据标准终端 TTY 检测自动启用安全 ANSI 着色 (green, red, yellow, blue 等)
"""

import sys


def print_info(message: str, color: str = "green") -> None:
  """Print information message with color.

  打印带 ANSI 颜色的终端日志信息。

  Args:
    message: The message to print. 日志内容字符串。
    color: Color name ('green', 'red', 'yellow', 'blue', 'cyan', 'magenta'). 颜色名称。
  """
  colors = {
    "green": "\033[92m",
    "red": "\033[91m",
    "yellow": "\033[93m",
    "blue": "\033[94m",
    "cyan": "\033[96m",
    "magenta": "\033[95m",
  }

  if sys.stdout.isatty() and color in colors:
    print(f"{colors[color]}{message}\033[0m")
  else:
    print(message)
