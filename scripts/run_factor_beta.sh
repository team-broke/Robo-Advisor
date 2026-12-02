#!/usr/bin/env bash
# Run two opt-in factor-beta arms on their registered 11-asset W2 preflights.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
ROOT="${1:?Usage: scripts/run_factor_beta.sh /private/research-root}"
ROOT="$(cd "$ROOT" && pwd)"
W2_PYTHON="${W2_PYTHON:-python}"
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MODELS_DIR="$ROOT/models" ARTIFACTS_DIR="$ROOT/artifacts"
mkdir -p "$ROOT/logs" "$ROOT/comparisons"

run_one() {
  local mode="$1" seed="$2" run entry preflight config manifest checkpoint output spec
  run="w2-11asset-2008-sharpe-seed$seed-beta-$mode-v1"
  entry="sharpe-s$seed-beta-$mode"
  preflight="$ROOT/input/preflight-$entry.json"
  config="$ROOT/input/training_config-$entry.json"
  manifest="$ARTIFACTS_DIR/training/$run/manifest.json"
  checkpoint="$MODELS_DIR/$run/best_model.zip"
  output="$ROOT/comparisons/$run"
  spec="$output.spec.json"
  if [[ ! -f "$manifest" ]] || ! grep -q '"status": "completed"' "$manifest"; then
    "$W2_PYTHON" -m robo_advisor.rl.train --config "$config" --dataset-dir "$ROOT/input/native" \
      --preflight-spec "$preflight" --run-id "$run" 2>&1 \
      | tee "$ROOT/logs/$run.train.log" | sed -u "s/^/[$mode seed $seed] /"
  fi
  if [[ ! -f "$output/manifest.json" ]]; then
    "$W2_PYTHON" - "$ROOT" "$preflight" "$manifest" "$checkpoint" "$spec" <<'PY'
from pathlib import Path
import sys

from robo_advisor.ops.ppo_preflight import json_bytes, sha256

root, preflight, manifest, checkpoint, spec = map(Path, sys.argv[1:])
files = {"preflight": preflight, "training_manifest": manifest, "checkpoint": checkpoint}
spec.write_bytes(json_bytes({
    key: {"path": str(path.relative_to(root)), "sha256": sha256(path.read_bytes())}
    for key, path in files.items()
}))
PY
    "$W2_PYTHON" -m robo_advisor.backtest.next_open_comparison --root "$ROOT" \
      --spec "$spec" --output "$output" 2>&1 \
      | tee "$ROOT/logs/$run.compare.log" | sed -u "s/^/[$mode seed $seed] /"
  fi
  printf '[%s seed %s] 학습·비교 완료\n' "$mode" "$seed"
}

for mode in observe reward; do
  pids=()
  for seed in 42 123 2024; do
    run_one "$mode" "$seed" &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  if (( status != 0 )); then exit "$status"; fi
done
