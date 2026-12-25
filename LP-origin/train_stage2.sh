#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec uv run --frozen --no-dev --extra cu128 train Mjlab-G1-Depth4-Stage2 \
  --agent.run-name stage2 --agent.logger tensorboard --agent.resume True \
  --agent.load-run "${LOAD_RUN:-.*_stage1$}" --agent.load-checkpoint "${CHECKPOINT:-model_.*.pt}" \
  --env.scene.num-envs "${NUM_ENVS:-1024}" --agent.max-iterations "${ITERATIONS:-4000}" "$@"
