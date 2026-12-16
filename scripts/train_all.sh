#!/usr/bin/env bash
# Train and evaluate every encoder variant in sequence, then the artefact heads.
# Re-running skips anything already finished, so it is safe to restart after a stop.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
run() { echo "== $(date '+%F %T') $*"; nice -n 10 uv run roman-explorer "$@"; }
encoder() {  # encoder <augment> <seed>
  local name="simclr_$1_s$2"
  if [[ -f "artifacts/encoder/$name/eval/test_summary.json" ]]; then
    echo "== skip $name (done)"
  else
    run train-encoder --augment "$1" --seed "$2"
  fi
}
artefact_head() {  # artefact_head <encoder run name>
  if [[ -f "artifacts/artefact_head/$1/test.json" ]]; then
    echo "== skip artefact head on $1 (done)"
  else
    run artefact-head --ckpt "artifacts/encoder/$1/encoder.pt"
  fi
}
{
  encoder physics 0
  encoder standard 0
  artefact_head simclr_physics_s0
  artefact_head simclr_standard_s0
  encoder physics 1
  encoder physics 2
  encoder standard 1
  encoder standard 2
  echo "== $(date '+%F %T') done"
} 2>&1 | grep --line-buffered -vE "Warning|warn\(" | tee -a logs/train_all.log
