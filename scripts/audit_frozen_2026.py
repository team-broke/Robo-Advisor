"""Check frozen-holdout PPO against matched fixed allocations and paired uncertainty."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from robo_advisor.ops.ppo_preflight import json_bytes, sha256
from robo_advisor.rl.market_execution_input import read_execution
from robo_advisor.rl.training import TrainingDataset
from scripts.evaluate_frozen_2026 import SEOUL, extend_tape, new_env
from scripts.run_walk_forward_mix import _authorized, replay
from scripts.run_walk_forward_recovery import TREND_MODES, action_weights, recovery_signals
from scripts.run_walk_forward_regime import metrics

BLOCK_LENGTHS = (10, 21, 42)
DRAWS = 10_000
SEED = 1782
COMPARISONS = (
    "sharpe_ppo_minus_equal",
    "return_ppo_minus_market",
    "sharpe_ppo_minus_mvo",
    "return_ppo_minus_mvo",
)
BASELINES = ("mvo", "balanced", "slow_trend", "fast_trend")


def paired_intervals(daily, block, *, draws=DRAWS, seed=SEED):
    """Resample the same contiguous date blocks across all four return series."""
    values = daily[["ppo", "equal", "market", "mvo"]].to_numpy(dtype=float)
    count = len(values)
    if not 2 <= block <= count or not np.isfinite(values).all():
        raise ValueError("paired bootstrap needs finite matched returns and a valid block length")
    if draws < 1:
        raise ValueError("paired bootstrap needs at least one draw")
    rng = np.random.default_rng(seed)
    all_samples = []
    for offset in range(0, draws, 500):
        batch = min(500, draws - offset)
        starts = rng.integers(0, count - block + 1, size=(batch, (count + block - 1) // block))
        positions = (starts[:, :, None] + np.arange(block)).reshape(batch, -1)[:, :count]
        sample = values[positions]
        sharpe = np.sqrt(252) * sample.mean(axis=1) / sample.std(axis=1, ddof=1)
        compounded = np.prod(1 + sample, axis=1) - 1
        all_samples.append(
            np.column_stack(
                (
                    sharpe[:, 0] - sharpe[:, 1],
                    compounded[:, 0] - compounded[:, 2],
                    sharpe[:, 0] - sharpe[:, 3],
                    compounded[:, 0] - compounded[:, 3],
                )
            )
        )
    differences = np.vstack(all_samples)
    if not np.isfinite(differences).all():
        raise ValueError("paired bootstrap produced undefined metrics")
    low, high = np.quantile(differences, (0.025, 0.975), axis=0)
    return {name: [float(a), float(b)] for name, a, b in zip(COMPARISONS, low, high)}


def audit(args):
    freeze_bytes = args.freeze.read_bytes()
    freeze = json.loads(freeze_bytes)
    score_bytes = args.holdout_scorecard.read_bytes()
    score = json.loads(score_bytes)
    freeze_hash = sha256(freeze_bytes)
    if (
        sha256(args.model.read_bytes()) != freeze["model_sha256"]
        or score["model_sha256"] != freeze["model_sha256"]
        or score["freeze_sha256"] != freeze_hash
    ):
        raise ValueError("checkpoint or prior scorecard does not match the freeze")
    for filename, expected in score["source_sha256"].items():
        if sha256((args.sources / filename).read_bytes()) != expected:
            raise ValueError(f"source differs from the scored holdout: {filename}")

    cfg, _, _, _ = _authorized("2025-replay", args.preflight)
    start = pd.Timestamp(freeze["test_start_inclusive_seoul"], tz=SEOUL)
    end = pd.Timestamp(freeze["test_end_exclusive_seoul"], tz=SEOUL)
    pinned_tape = args.preflight.parent / "native" / "market_execution.json"
    if sha256(pinned_tape.read_bytes()) != score["historical_tape_sha256"]:
        raise ValueError("historical execution tape differs from the scored holdout")
    tape, market = extend_tape(
        pinned_tape, args.sources, args.historical_indexes, freeze, start.date(), end.date()
    )
    execution = read_execution(tape, tuple(tape["asset_order"]))
    dataset = TrainingDataset(*execution.frames(), (), {}, execution)
    env = new_env(dataset, cfg, (start, end), recovery_signals(execution, trend_modes=True))
    ledger = pd.read_parquet(args.holdout_daily)[["ppo", "equal", "market"]]
    torch.set_num_threads(1)
    model = PPO.load(args.model, device="cpu")
    fixed_metrics = {}
    guards = {}
    try:
        ppo, _, choices = replay(env, lambda obs: action_weights(model, obs))
        if not ledger.index.equals(ppo.index) or len(ledger) != score["observations"]:
            raise ValueError("frozen daily ledger differs from the scored holdout dates")
        np.testing.assert_allclose(ppo["return"], ledger["ppo"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            market.reindex(ledger.index), ledger["market"], rtol=0, atol=1e-12
        )
        guards["ppo"] = env.guard_events
        actions = Counter(TREND_MODES[int(np.argmax(action))] for action in choices)
        for mode in BASELINES:
            daily, _, _ = replay(env, lambda _, mode=mode: mode)
            if not daily.index.equals(ledger.index):
                raise ValueError(f"unmatched comparison dates for {mode}")
            ledger[mode] = daily["return"]
            fixed_metrics[mode] = metrics(ledger[mode])
            guards[mode] = env.guard_events
    finally:
        env.close()

    ppo_metrics = metrics(ledger["ppo"])
    return {
        "freeze_sha256": freeze_hash,
        "holdout_scorecard_sha256": sha256(score_bytes),
        "model_sha256": freeze["model_sha256"],
        "observations": len(ledger),
        "ppo_monthly_actions": dict(actions),
        "ppo_metrics": ppo_metrics,
        "fixed_baselines": fixed_metrics,
        "guard_events": guards,
        "max_abs_daily_return_difference_ppo_mvo": float(
            (ledger["ppo"] - ledger["mvo"]).abs().max()
        ),
        "ppo_delta_vs_mvo": {
            name: ppo_metrics[name] - fixed_metrics["mvo"][name]
            for name in ("sharpe", "cumulative_return", "mdd")
        },
        "paired_moving_block_bootstrap": {
            "draws": DRAWS,
            "seed": SEED,
            "confidence_level": 0.95,
            "intervals": {
                str(length): paired_intervals(ledger, length) for length in BLOCK_LENGTHS
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "freeze",
        "model",
        "preflight",
        "sources",
        "historical_indexes",
        "holdout_scorecard",
        "holdout_daily",
        "output",
    ):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = audit(args)
    args.output.write_bytes(json_bytes(result))
    print("HOLDOUT_AUDIT", result["ppo_monthly_actions"], result["ppo_delta_vs_mvo"])
    print("21_DAY_INTERVALS", result["paired_moving_block_bootstrap"]["intervals"]["21"])


if __name__ == "__main__":
    main()
