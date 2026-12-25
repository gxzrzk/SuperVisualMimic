#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
root="$PWD/vision_eval"
mkdir -p "$root"/{.cache,.tmp,outputs,runtime}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/../src:$root/runtime/packages:$root/runtime/unrealzoo-gym"
export XDG_CACHE_HOME="$root/.cache" TMPDIR="$root/.tmp" OMP_NUM_THREADS=2
export HOME="$root/runtime" NUMBA_CACHE_DIR="$root/.cache/numba" MPLCONFIGDIR="$root/.cache/mpl"
export X_NAVDP_UNREAL_LAUNCH_LOCK_DIR="$root/.tmp" CUDA_CACHE_PATH="$root/.cache/cuda"
if [[ "${1:-}" == replay ]]; then shift; exec ../.venv/bin/python -B -m vision_eval.replay "$@"; fi
if [[ "${1:-}" == test ]]; then exec ../.venv/bin/python -B -m unittest -v vision_eval.test_eval; fi
exec ../.venv/bin/python -B -m vision_eval.main "$@"
