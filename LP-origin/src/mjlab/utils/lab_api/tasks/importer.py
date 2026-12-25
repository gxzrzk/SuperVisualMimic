# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sub-module with utility for importing all modules in a package recursively.

递归模块自动导入工具 (Recursive Package Importer)
-----------------------------------------------
用于遍历导入指定包下的所有子模块，触发其中的强化学习环境注册装饰器（如 gymnasium.register），
免除在 package `__init__.py` 中手动罗列长篇 import 语句。
"""

from __future__ import annotations

import importlib
import pkgutil
import sys


def import_packages(package_name: str, blacklist_pkgs: list[str] | None = None):
  """Import all sub-packages in a package recursively.

  递归导入指定包下的所有子包与子模块。

  It is easier to use this function to import all sub-packages in a package recursively
  than to manually import each sub-package.

  It replaces the need of the following code snippet on the top of each package's ``__init__.py`` file:

  .. code-block:: python

      import .locomotion.velocity
      import .manipulation.reach
      import .manipulation.lift

  Args:
      package_name: The package name. 顶层目标包名（如 'mjlab.tasks'）。
      blacklist_pkgs: The list of blacklisted packages to skip. Defaults to None,
          which means no packages are blacklisted. 跳过导入的模块黑名单。
  """
  # Default blacklist
  if blacklist_pkgs is None:
    blacklist_pkgs = []
  # Import the package itself
  package = importlib.import_module(package_name)
  # Import all Python files
  for _ in _walk_packages(
    package.__path__, package.__name__ + ".", blacklist_pkgs=blacklist_pkgs
  ):
    pass


def _walk_packages(
  path: str | None = None,
  prefix: str = "",
  onerror: callable | None = None,
  blacklist_pkgs: list[str] | None = None,
):
  """Yields ModuleInfo for all modules recursively on path, or, if path is None, all accessible modules.

  递归迭代指定路径下的所有可用 Python 模块（跳过黑名单包）。

  Note:
      This function is a modified version of the original ``pkgutil.walk_packages`` function. It adds
      the `blacklist_pkgs` argument to skip blacklisted packages. Please refer to the original
      ``pkgutil.walk_packages`` function for more details.
  """
  if blacklist_pkgs is None:
    blacklist_pkgs = []

  def seen(p, m={}):
    if p in m:
      return True
    m[p] = True  # noqa: R503

  for info in pkgutil.iter_modules(path, prefix):
    # check blacklisted
    if any([black_pkg_name in info.name for black_pkg_name in blacklist_pkgs]):
      continue

    # yield the module info
    yield info

    if info.ispkg:
      try:
        __import__(info.name)
      except Exception:
        if onerror is not None:
          onerror(info.name)
        else:
          raise
      else:
        path = getattr(sys.modules[info.name], "__path__", None) or []

        # don't traverse path items we've seen before
        path = [p for p in path if not seen(p)]

        yield from _walk_packages(path, info.name + ".", onerror, blacklist_pkgs)
