#!/usr/bin/env python3
"""Compatibility wrapper for the experiments benchmark module.

局部规划器性能评测兼容入口脚本 (Local Planner Benchmark Entry)
------------------------------------------------------------
转发命令行调用至 `mjlab.tool.experiments.benchmark_local_planner.main`。
"""

from mjlab.tool.experiments.benchmark_local_planner import main

if __name__ == "__main__":
  main()
