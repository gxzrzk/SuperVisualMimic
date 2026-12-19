#!/bin/sh
set -eu
cd "$(dirname "$0")"
stamp=$(date +%Y%m%d-%H%M%S)-$$
a=logs/stage1/tracking/$stamp
b=logs/stage1/navigation/$stamp
./train_stage1a.sh "$@" --output "$a"
exec ./train_stage1b.sh "$@" --checkpoint "$a" --output "$b"
