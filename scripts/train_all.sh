#!/usr/bin/env bash
# Train and evaluate every encoder variant in sequence (CPU, ~3 h each), then the artefact head.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
run() { echo "== $(date '+%F %T') $*"; nice -n 10 uv run romanwatch "$@"; }
{
  run train-encoder --augment physics --seed 0
  run train-encoder --augment standard --seed 0
  run artefact-head --ckpt artifacts/encoder/simclr_physics_s0/encoder.pt
  run artefact-head --ckpt artifacts/encoder/simclr_standard_s0/encoder.pt
  run train-encoder --augment physics --seed 1
  run train-encoder --augment physics --seed 2
  echo "== $(date '+%F %T') done"
} 2>&1 | grep --line-buffered -vE "Warning|warn\(" | tee logs/train_all.log
