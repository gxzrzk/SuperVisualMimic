#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec uv run --frozen --no-dev --extra cu128 train Mjlab-G1-Depth4-Stage1 \
  --agent.run-name stage1 --agent.logger tensorboard \
  --env.scene.num-envs "${NUM_ENVS:-1024}" --agent.max-iterations "${ITERATIONS:-4000}" "$@"
