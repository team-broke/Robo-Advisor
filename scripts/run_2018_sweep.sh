#!/usr/bin/env bash
# 2018년부터의 W1·W2 보상 3종 × seed 3개(#187): 학습(완료된 실험은 건너뜀) → 비교 스펙 → Test 비교.
# W1 Test는 2024, W2 Test는 2025다. 입력은 ~/w2long-inputs/approved-<윈도우>-2018에 있다.
set -uo pipefail
cd ~/ra-w2
export PYTHONPATH=$PWD/src MODELS_DIR=$HOME/ra-runs/models ARTIFACTS_DIR=$HOME/ra-runs/artifacts
PY=$HOME/Robo-Advisor/.venv/bin/python
LOG=$HOME/ra-runs/sweep-2018.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
mkdir -p ~/ra-runs/comparisons ~/ra-runs/sweep-out
n=0
for window in W2 W1; do
  IN=$HOME/w2long-inputs/approved-$window-2018
  lower=$(echo "$window" | tr 'W' 'w')
  for reward in return sharpe mdd_penalty; do
    for seed in 42 123 2024; do
      n=$((n + 1)); RUN=$lower-2018-$reward-seed$seed-v1
      if [ "$reward" = return ] && [ "$seed" = 42 ]; then PRE=$IN/preflight.json; CFG=$IN/training_config.json
      else PRE=$IN/preflight-$reward-s$seed.json; CFG=$IN/training_config-$reward-s$seed.json; fi
      MAN=$HOME/ra-runs/artifacts/training/$RUN/manifest.json
      if [ -f "$MAN" ] && grep -q '"status": "completed"' "$MAN"; then
        say "[$n/18] $RUN 학습 이미 완료 → 건너뜀"
      else
        say "[$n/18] $RUN 학습 시작"
        start=$(date +%s)
        if ! $PY -W ignore -m robo_advisor.rl.train --config "$CFG" --dataset-dir "$IN/native" \
            --preflight-spec "$PRE" --run-id "$RUN" > ~/ra-runs/sweep-out/$RUN.train.out 2>&1; then
          say "[$n/18] $RUN 학습 실패 → sweep-out/$RUN.train.out"; continue
        fi
        say "[$n/18] $RUN 학습 완료 ($(( $(date +%s) - start ))초)"
      fi
      SPEC=$HOME/ra-runs/comparisons/$RUN.spec.json
      $PY - "$PRE" "$MAN" "$HOME/ra-runs/models/$RUN/best_model.zip" "$SPEC" <<'PY'
import hashlib, json, sys
from pathlib import Path
home = Path.home()
def pin(path):
    path = Path(path)
    return {"path": str(path.relative_to(home)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
pre, man, ckpt, out = sys.argv[1:]
Path(out).write_text(json.dumps({"preflight": pin(pre), "training_manifest": pin(man), "checkpoint": pin(ckpt)}, indent=2) + "\n")
PY
      OUT=$HOME/ra-runs/comparisons/$RUN
      rm -rf "$OUT"
      if $PY -W ignore -m robo_advisor.backtest.next_open_comparison --root ~ --spec "$SPEC" --output "$OUT" \
          > ~/ra-runs/sweep-out/$RUN.compare.out 2>&1; then
        summary=$($PY - "$OUT" "$MAN" <<'PY'
import json, sys, pandas as pd
out, man = sys.argv[1:]
m = pd.read_csv(f"{out}/strategy_metrics.csv").set_index("strategy")
best = json.load(open(man))["validation"]["best"]
print(f"Validation 최고 {best['score']:.3f}@{best['timesteps']} · Test PPO Sharpe {m.at['ppo','sharpe']:.3f} 누적 {m.at['ppo','cumulative_return']*100:+.1f}% · EW {m.at['equal_weight','sharpe']:.3f} · MVO {m.at['mvo','sharpe']:.3f}")
PY
)
        say "[$n/18] $RUN 비교 완료 · $summary"
      else
        say "[$n/18] $RUN 비교 실패 → sweep-out/$RUN.compare.out"
      fi
    done
  done
done
say "SWEEP DONE"
