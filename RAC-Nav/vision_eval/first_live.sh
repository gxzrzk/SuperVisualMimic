#!/usr/bin/env bash
# Wait for the active installation, then exercise a single official dynamic task.
set -euo pipefail
cd "$(dirname "$0")/.."
export TMPDIR="$PWD/vision_eval/.tmp"
mkdir -p "$TMPDIR"
exec 9>"$TMPDIR/ue.lock"
flock 9
package=vision_eval/runtime/UnrealZoo_UE5_7_Linux_v3.1.1
if [[ ! -s "$package.zip" || ! -d "$package" ]]; then
  echo "Installation incomplete. Resume with ./vision_eval/prepare.sh --ue"
  exit 1
fi
flock -u 9
exec ./vision_eval/run.sh live --level dynamic_moderate --index 9 \
  --checkpoint ../logs/stage2/20261224-182416/snapshots/30000/vision.pt
