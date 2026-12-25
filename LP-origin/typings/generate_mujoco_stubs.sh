#!/usr/bin/env bash

# ==============================================================================
# Generate type stubs for MuJoCo using pybind11-stubgen
# 使用 pybind11-stubgen 生成 MuJoCo 的 Python 类型存根 (.pyi 文件)
# This helps suppress pyright errors for MuJoCo's C++ bindings
# 用于消除 pyright/mypy 静态分析工具对 MuJoCo C++ 绑定接口报出的缺失警告
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 安装 pybind11-stubgen 工具（如果未安装）
echo "Installing pybind11-stubgen if not already installed..."
uv pip install -q pybind11-stubgen

# 生成 mujoco 核心模块与 viewer 模块的类型存根
echo "Generating MuJoCo type stubs..."
uv run pybind11-stubgen mujoco -o "$SCRIPT_DIR" --ignore-all-errors
uv run pybind11-stubgen mujoco.viewer -o "$SCRIPT_DIR" --ignore-all-errors

echo "MuJoCo stubs generated successfully in $SCRIPT_DIR/mujoco/"
echo ""
echo "Make sure your pyproject.toml includes:"
echo "  [tool.pyright]"
echo "  stubPath = \"typings\""
