"""Script to list mjlab environments.

列出 mjlab 中所有已注册仿真任务环境的实用脚本。
支持关键字过滤与格式化 PrettyTable 表格终端输出。
"""

import tyro
from prettytable import PrettyTable

import mjlab
import mjlab.tasks  # noqa: F401
from mjlab.tasks.registry import list_tasks


def list_environments(keyword: str | None = None):
  """List all registered environments.

  列出所有已注册的环境名称。

  Args:
    keyword: Optional filter to only show environments containing this keyword.
             可选的关键字过滤器，仅显示名称中包含该关键字的环境。
  """
  table = PrettyTable(["#", "Task ID"])
  table.title = "Available Environments in mjlab"
  table.align["Task ID"] = "l"

  all_tasks = list_tasks()
  idx = 0
  for task_id in all_tasks:
    try:
      # Optionally filter by keyword.
      if keyword and keyword.lower() not in task_id.lower():
        continue

      table.add_row([idx + 1, task_id])
      idx += 1
    except Exception:
      continue

  print(table)
  if idx == 0:
    msg = "[INFO] No tasks matched"
    if keyword:
      msg += f" keyword '{keyword}'"
    print(msg)
  return idx


def main():
  """CLI entry point parsed by tyro.

  命令行主入口（使用 tyro 自动解析参数）。
  """
  return tyro.cli(list_environments, config=mjlab.TYRO_FLAGS)


if __name__ == "__main__":
  main()
