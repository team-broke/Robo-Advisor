#!/usr/bin/env bash
# Run the registered W2 11-asset training pair for each seed, then compare on 2025.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
ROOT="${1:?Usage: scripts/run_historical_w2.sh /absolute/private/research-root [2008|2018]}"
ROOT="$(cd "$ROOT" && pwd)"
W2_PYTHON="${W2_PYTHON:-python}"
case "${2:-}" in
  "") years=(2008 2018) ;;
  2008|2018) years=("$2") ;;
  *) printf 'Unknown start year: %s\n' "$2" >&2; exit 2 ;;
esac
export MODELS_DIR="$ROOT/models" ARTIFACTS_DIR="$ROOT/artifacts"
mkdir -p "$ROOT/comparisons" "$ROOT/logs"

for seed in 42 123 2024; do
  for year in "${years[@]}"; do
    INPUT="$ROOT/approved-$year"
    RUN="w2-11asset-$year-sharpe-seed$seed-v1"
    PREFLIGHT="$INPUT/preflight-sharpe-s$seed.json"
    CONFIG="$INPUT/training_config-sharpe-s$seed.json"
    MANIFEST="$ARTIFACTS_DIR/training/$RUN/manifest.json"
    CHECKPOINT="$MODELS_DIR/$RUN/best_model.zip"
    OUTPUT="$ROOT/comparisons/$RUN"
    SPEC="$ROOT/comparisons/$RUN.spec.json"

    if [[ ! -f "$MANIFEST" ]] || ! grep -q '"status": "completed"' "$MANIFEST"; then
      printf '%s %s 학습 시작\n' "$(date -Is)" "$RUN"
      "$W2_PYTHON" -m robo_advisor.rl.train --config "$CONFIG" --dataset-dir "$INPUT/native" \
        --preflight-spec "$PREFLIGHT" --run-id "$RUN" > "$ROOT/logs/$RUN.train.log" 2>&1
    fi

    if [[ ! -f "$OUTPUT/manifest.json" ]]; then
      "$W2_PYTHON" - "$ROOT" "$PREFLIGHT" "$MANIFEST" "$CHECKPOINT" "$SPEC" <<'PY'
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
        --spec "$SPEC" --output "$OUTPUT" > "$ROOT/logs/$RUN.compare.log" 2>&1
    fi
    printf '%s %s 비교 완료\n' "$(date -Is)" "$RUN"
  done
done
