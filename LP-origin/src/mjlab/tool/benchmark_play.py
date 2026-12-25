#!/usr/bin/env python3
"""Compatibility wrapper for the experiments benchmark module.

纯主干网络 (Backbone-Only) 评估基准兼容入口脚本
-----------------------------------------------
转发命令行调用至 `mjlab.tool.experiments.benchmark_play.main`。
"""

from mjlab.tool.experiments.benchmark_play import main

if __name__ == "__main__":
  main()
