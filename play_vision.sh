#!/bin/sh
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
exec .venv/bin/python -u -m supervisualmimic.stage1.play_vision "$@"
