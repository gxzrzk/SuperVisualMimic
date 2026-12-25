#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${STAGE:-2}" in
  1|2) ;;
  *) echo 'STAGE must be 1 or 2' >&2; exit 2 ;;
esac
exec uv run --frozen --no-dev --extra cu128 play "Mjlab-G1-Depth4-Stage${STAGE:-2}" \
  --num-envs 1 --checkpoint-file "${1:?Specify a local model_N.pt}" "${@:2}"
