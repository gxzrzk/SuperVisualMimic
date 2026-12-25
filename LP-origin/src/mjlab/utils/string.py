"""String and regular expression resolution utilities for mjlab.

正则表达式与模式映射解析工具模块 (String Utilities)
--------------------------------------------------
提供基于正则模式对实体名称进行批量过滤与属性值解析：
1. `resolve_expr`: 根据正则映射字典匹配部件名称并提取对应属性值
2. `filter_exp`: 根据一组正则表达式过滤筛选匹配的部件名称子集
3. `resolve_field`: 统一解析标量值或正则字典映射，生成对应所有目标部件的元组
"""

import re
from typing import Any


def resolve_expr(
  pattern_map: dict[str, Any],
  names: tuple[str, ...],
  default_val: Any = None,
) -> tuple[Any, ...]:
  """Resolve a field value (scalar or dict) to a tuple of values matched by patterns.

  根据模式字典 (pattern_map) 的正则规则匹配部件名称，提取每个部件匹配的值。
  """
  patterns = [(re.compile(pat), val) for pat, val in pattern_map.items()]

  result = []
  for name in names:
    for pat, val in patterns:
      if pat.match(name):
        result.append(val)
        break
    else:
      result.append(default_val)
  return tuple(result)


def filter_exp(
  exprs: list[str] | tuple[str, ...], names: tuple[str, ...]
) -> tuple[str, ...]:
  """Filter names based on regex patterns.

  根据一组正则表达式从名称元组中过滤提取所有命中的名称集合。
  """
  patterns = [re.compile(expr) for expr in exprs]
  return tuple(name for name in names if any(pat.match(name) for pat in patterns))


def resolve_field(
  field: Any, names: tuple[str, ...], default_val: Any = None
) -> tuple[Any, ...]:
  """统一解析属性字段：若为字典则按模式解析，若为标量则复制扩展为与 names 等长的元组。"""
  if isinstance(field, dict):
    return resolve_expr(field, names, default_val)
  else:
    return tuple([field] * len(names))
