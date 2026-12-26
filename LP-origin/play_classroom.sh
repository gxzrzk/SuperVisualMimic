#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${STAGE:-3}" in
  1|2|3) ;;
  *) echo 'STAGE must be 1, 2 or 3' >&2; exit 2 ;;
esac
exec uv run --frozen --no-dev --extra cu128 play "Mjlab-G1-Depth4-Stage${STAGE:-3}" \
  --num-envs 1 --checkpoint-file "${1:?Specify a local model_N.pt}" "${@:2}"
