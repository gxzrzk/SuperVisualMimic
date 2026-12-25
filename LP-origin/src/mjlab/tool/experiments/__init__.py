"""Experiment and benchmark helpers for paper-scale evaluations.

论文级避障导航评估实验与基准测试工具包 (Paper Benchmark Suite)
------------------------------------------------------------
包含论文实验设计、基线性能测试与结果分析全套工具链：
1. `benchmark_local_planner.py`: 局部规划器多任务全自动批量性能基准评估
2. `benchmark_play.py`: 仅依靠主干网络 (Backbone-only) 的消融实验评估
3. `eval_utils.py`: 评估核心调度器、多环境并发收集与指标统计汇总工具
4. `run_paper_experiments.py`: 论文全部实验矩阵与基线对比一键全量运行管线
5. `export_alpha_timeseries.py`: 避障航向修正系数 $\alpha$ 动态时间序列导出
6. `plot_paper_results.py`: 论文级高清晰度出版图表自动绘制脚本
7. `restat_paper_results.py` / `recompute_direct_diagnostics.py`: 实验日志后处理与置信区间统计
"""
