"""Measure the frozen model over every eligible, non-training interval in the requested range."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.data.next_open_assets import W2_HISTORICAL_ASSETS
from robo_advisor.ops.ppo_preflight import json_bytes, sha256
from robo_advisor.rl.market_execution_input import read_execution
from robo_advisor.rl.training import TrainingDataset
from scripts.build_historical_w2 import _source_frame
from scripts.evaluate_frozen_2026 import SEOUL, extend_tape, new_env
from scripts.run_walk_forward_mix import _authorized, replay
from scripts.run_walk_forward_recovery import action_weights, recovery_signals

REQUIRED_CONTEXT = 252


def pretraining_coverage(raw, earliest_model_input):
    """Count complete daily observations before any original model-input context."""
    source_paths = {name: raw / f"{name}.csv" for name in (*W2_HISTORICAL_ASSETS, "^KS11", "^GSPC")}
    dates = {name: _source_frame(path).index for name, path in source_paths.items()}
    common = dates["SPY"]
    for index in dates.values():
        common = common.intersection(index)
    cutoff = earliest_model_input.tz_convert(SEOUL).date()
    earlier = common[common < cutoff]
    intervals = max(0, len(earlier) - 1)
    if intervals > REQUIRED_CONTEXT:
        raise ValueError(
            "earlier data may have enough warmup for this checkpoint and needs evaluation"
        )
    return {
        "first_common_source_date": common[0].isoformat() if len(common) else None,
        "last_pretraining_source_date": earlier[-1].isoformat() if len(earlier) else None,
        "earliest_original_model_input": earliest_model_input.isoformat(),
        "available_close_to_close_intervals_upper_bound": intervals,
        "required_warmup_intervals": REQUIRED_CONTEXT,
        "status": "insufficient_history",
        "source_sha256": {name: sha256(path.read_bytes()) for name, path in source_paths.items()},
    }


def summarize(daily, role):
    daily = daily[["ppo", "equal", "market"]]
    if not daily.index.is_unique or not np.isfinite(daily.to_numpy()).all():
        raise ValueError(f"unmatched daily returns in {role}")
    raw = {name: calculate_metrics(daily[name], daily["market"]) for name in daily}
    clean = {
        name: {metric: value if np.isfinite(value) else None for metric, value in values.items()}
        for name, values in raw.items()
    }
    return {
        "role": role,
        "first_valuation": daily.index[0].isoformat(),
        "last_valuation": daily.index[-1].isoformat(),
        "intervals": len(daily),
        "metrics": clean,
        "sharpe_delta_equal_weight": raw["ppo"]["sharpe"] - raw["equal"]["sharpe"],
        "cumulative_return_delta_market": (
            raw["ppo"]["cumulative_return"] - raw["market"]["cumulative_return"]
        ),
    }


def continuous_replay(args, freeze, model, cfg, start):
    split = pd.Timestamp(freeze["test_start_inclusive_seoul"], tz=SEOUL)
    end = pd.Timestamp(freeze["test_end_exclusive_seoul"], tz=SEOUL)
    tape_path = args.preflight.parent / "native" / "market_execution.json"
    tape, market = extend_tape(
        tape_path, args.holdout_sources, args.historical_indexes, freeze, split.date(), end.date()
    )
    execution = read_execution(tape, tuple(tape["asset_order"]))
    data = TrainingDataset(*execution.frames(), (), {}, execution)
    signals = recovery_signals(execution, trend_modes=True)
    ppo_env = new_env(data, cfg, (start, end), signals)
    equal_env = new_env(data, cfg, (start, end), signals, safeguard=False)
    try:
        ppo, _, _ = replay(ppo_env, lambda obs: action_weights(model, obs))
        equal, _, _ = replay(equal_env, lambda _: "equal")
        guard_events = ppo_env.guard_events
    finally:
        ppo_env.close()
        equal_env.close()
    if not ppo.index.equals(equal.index):
        raise ValueError("continuous evaluation dates differ")
    return (
        pd.DataFrame(
            {"ppo": ppo["return"], "equal": equal["return"], "market": market.reindex(ppo.index)}
        ),
        guard_events,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "freeze",
        "model",
        "preflight",
        "replay_2025",
        "holdout_2026",
        "holdout_sources",
        "historical_indexes",
        "pretraining_sources",
        "output",
    ):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    freeze_bytes = args.freeze.read_bytes()
    freeze = json.loads(freeze_bytes)
    if sha256(args.model.read_bytes()) != freeze["model_sha256"]:
        raise ValueError("model differs from the frozen plan")
    torch.set_num_threads(1)
    cfg, _, checked, bounds = _authorized("2025-replay", args.preflight)
    if (cfg.env.commission_rate, cfg.env.slippage_rate) != (
        freeze["commission_rate"],
        freeze["slippage_rate"],
    ):
        raise ValueError("costs differ from the frozen plan")
    coverage = pretraining_coverage(
        args.pretraining_sources, checked.dataset.execution.decisions[0]
    )
    print(
        "PRETRAIN_COVERAGE",
        {key: value for key, value in coverage.items() if key != "source_sha256"},
        flush=True,
    )

    replay_2025 = pd.read_parquet(args.replay_2025)[["ppo", "equal", "market"]]
    holdout = pd.read_parquet(args.holdout_2026)[["ppo", "equal", "market"]]
    continuous, guards = continuous_replay(
        args, freeze, PPO.load(args.model, device="cpu"), cfg, bounds[-1][0]
    )
    periods = {
        "2025": summarize(replay_2025, "retrospective replay; seen during strategy research"),
        "2026": summarize(holdout, "frozen holdout; initialized separately"),
        "2025-2026": summarize(
            continuous, "continuous retrospective check with portfolio state carried across years"
        ),
    }
    result = {
        "freeze_sha256": sha256(freeze_bytes),
        "model_sha256": freeze["model_sha256"],
        "requested_range": ["2001-01-01", "2026-11-30"],
        "training_and_selection_bounds": [[a.isoformat(), b.isoformat()] for a, b in bounds[:2]],
        "pretraining_coverage": coverage,
        "continuous_guard_events": guards,
        "periods": periods,
    }
    args.output.write_bytes(json_bytes(result))
    for name, period in periods.items():
        print(
            name,
            period["first_valuation"],
            period["last_valuation"],
            period["intervals"],
            period["metrics"]["ppo"]["sharpe"],
            period["metrics"]["ppo"]["cumulative_return"],
            period["sharpe_delta_equal_weight"],
            period["cumulative_return_delta_market"],
        )


if __name__ == "__main__":
    main()
