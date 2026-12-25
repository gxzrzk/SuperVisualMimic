# ==============================================================================
# LP-NavOA Automation Makefile / 项目自动化管理 Makefile
# Provides targets for environment sync, code formatting, typing, tests, and build.
# 提供开发环境同步、代码格式化、类型检查、测试运行与打包构建目标。
# ==============================================================================

.PHONY: sync
# Synchronize uv environment with CUDA 12.8 extras and dev group dependencies.
# 同步 uv 虚拟环境依赖（启用 CUDA 12.8 扩展与 dev 开发依赖组）。
sync:
	uv sync --extra cu128 --group dev

.PHONY: format
# Auto-format and fix lint errors using Ruff.
# 使用 Ruff 执行代码自动格式化与静态检查修复。
format:
	uv run ruff format
	uv run ruff check --fix

.PHONY: type
# Run static type checking with ty and pyright.
# 使用 ty 与 pyright 执行静态类型推导与检查。
type:
	uv run ty check
	uv run pyright

.PHONY: check
# Run all checks: formatting, linting, and typing.
# 运行代码规范全量检查：格式化、语法规范与类型安全。
check: format type

.PHONY: test
# Run all pytest test suites (including GPU and slow tests).
# 运行完整 pytest 单元测试套件（包含 GPU 加速与慢速用例）。
test:
	uv run pytest

.PHONY: test-fast
# Run fast tests only, skipping slow marks.
# 仅运行快速测试用例（跳过标记为 slow 的耗时用例）。
test-fast:
	uv run pytest -m "not slow"

.PHONY: test-cpu
# Run all pytest suites forced on CPU.
# 强制在 CPU 模式下运行完整 pytest 测试套件。
test-cpu:
	FORCE_CPU=1 uv run pytest

.PHONY: test-cpu-fast
# Run fast tests only forced on CPU.
# 强制在 CPU 模式下仅运行快速测试用例。
test-cpu-fast:
	FORCE_CPU=1 uv run pytest -m "not slow"

.PHONY: test-all
# Run full check (format + type) and full test suite.
# 运行全套检查与全量单元测试。
test-all: check test

.PHONY: build
# Build wheel and source distributions, and run isolated smoke tests.
# 构建 wheel 和源码发布包，并在隔离环境中运行冒烟测试。
build:
	uv build
	uv run --isolated --no-project --with dist/*.whl tests/smoke_test.py
	uv run --isolated --no-project --with dist/*.tar.gz tests/smoke_test.py
	@echo "Build and import test successful"

.PHONY: docker-build
# Build deployment Docker image for LP-NavOA.
# 构建 LP-NavOA 项目的部署 Docker 镜像。
docker-build:
	docker build -t lp-navao:latest .
