"""Tasks package for mjlab environments.
mjlab 强化学习与仿真任务定义包。

通过自动扫描并导入子包，将所有注册的任务配置载入全局注册表。
"""

from mjlab.utils.lab_api.tasks.importer import import_packages

_BLACKLIST_PKGS = ["utils", ".mdp"]

import_packages(__name__, _BLACKLIST_PKGS)
