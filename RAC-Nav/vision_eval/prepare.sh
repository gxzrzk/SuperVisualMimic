#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD/vision_eval"
mkdir -p "$root"/{runtime,.tmp,.cache}
export HOME="$root/runtime" TMPDIR="$root/.tmp" UV_CACHE_DIR="$root/.cache/uv" XDG_CACHE_HOME="$root/.cache"
export PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never
py=../.venv/bin/python
if [[ "${1:-}" == --ue ]]; then
  exec 9>"$root/.tmp/ue.lock"
  flock -n 9 || { echo "A download is already running"; exit 1; }
  "$py" vision_eval/fetch.py --ue
  package="$root/runtime/UnrealZoo_UE5_7_Linux_v3.1.1"
  mkdir -p "$package"
  unzip -qo "$package.zip" -d "$root/runtime"
  find "$package" -type f -name UnrealZoo_UE5_7 -exec chmod u+x '{}' +
  exit 0
fi
uv pip install --python "$py" --target "$root/runtime/packages" --no-deps gym==0.10.9 unrealcv==1.3.2 opencv-python-headless psutil shapely osqp pyglet future cloudpickle six tqdm docker setuptools==80.9.0
"$py" vision_eval/gym_source.py
"$py" vision_eval/fetch.py
