"""Evaluate the frozen regional PPO on the sealed 2026 period without fitting."""

from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from robo_advisor.data.next_open_assets import W2_HISTORICAL_ASSETS
from robo_advisor.ops.ppo_preflight import json_bytes, sha256
from robo_advisor.rl.market_execution_input import read_execution
from robo_advisor.rl.training import TrainingDataset
from scripts.benchmark_returns import _index, benchmark_returns
from scripts.build_historical_w2 import _check_ohlc, _source_frame
from scripts.build_next_open_tape import (
    CSAT,
    _iso,
    decisions,
    krx_sessions,
    quote_asset,
    us_sessions,
)
from scripts.run_walk_forward_mix import _authorized, replay
from scripts.run_walk_forward_recovery import (
    TREND_MODES,
    TREND_PROTOCOL,
    RecoveryRegime,
    action_weights,
    recovery_signals,
)
from scripts.run_walk_forward_regime import metrics, scorecard

SEOUL = "Asia/Seoul"
NEW_YORK = "America/New_York"


def load_vintages(directory, after, end):
    """Use the first available in-range ALFRED vintage for each new observation."""
    observations = {}
    paths = sorted(directory.glob("DEXKOUS-*.csv"))
    if not paths:
        raise ValueError("missing ALFRED DEXKOUS vintages")
    for path in paths:
        key = path.stem.rsplit("-", 1)[-1]
        vintage = pd.to_datetime(key, format="%Y%m%d").date()
        if vintage >= end:
            continue
        frame = pd.read_csv(path, index_col="observation_date", parse_dates=True)
        series = pd.to_numeric(frame[f"DEXKOUS_{key}"], errors="raise").dropna()
        usable = pd.Timestamp(f"{vintage} 16:15", tz=NEW_YORK).to_pydatetime()
        for timestamp, value in series.items():
            day = timestamp.date()
            if not after <= day < vintage:
                continue
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"invalid ALFRED observation for {day}")
            reference = pd.Timestamp(f"{day} 12:00", tz=NEW_YORK).to_pydatetime()
            observations.setdefault(
                day,
                {
                    "assumed_usable_at": _iso(usable),
                    "available_at": None,
                    "reference_at": _iso(reference),
                    "release_id": key,
                    "value": float(value),
                },
            )
    return [observations[day] for day in sorted(observations)]


def index_prices(raw, historical_indexes):
    results = []
    for future, past in (("^KS11.csv", "KOSPI.csv"), ("^GSPC.csv", "SP500.csv")):
        fresh, old = _index(raw / future), _index(historical_indexes / past)
        joined = pd.concat([old, fresh])
        results.append(joined[~joined.index.duplicated(keep="first")].sort_index())
    return results


def extend_tape(pinned, raw, historical_indexes, freeze, start, end):
    warmup = pd.Timestamp(freeze["history_start_for_observations"], tz=SEOUL)
    asset_history_from = warmup - pd.Timedelta(days=30)
    fx_history_from = warmup - pd.Timedelta(days=60)
    tape = json.loads(pinned.read_bytes())
    if tape["asset_order"] != list(W2_HISTORICAL_ASSETS):
        raise ValueError("2025 ETF universe differs from the holdout universe")
    kospi, sp500 = index_prices(raw, historical_indexes)
    opens = {}
    for frame, market in ((kospi, "KRX"), (sp500, "US")):
        opens[market] = pd.Index([day for day in frame.index if start <= day < end])
        if not len(opens[market]) or opens[market][-1] != end - timedelta(days=1):
            raise ValueError(f"incomplete index source for {market}")

    # KRX market notice 20261105000216 sets 10:00–16:30 on 2026-11-19.
    exam = pd.Timestamp("2026-11-19").date()
    krx = krx_sessions(opens["KRX"])
    if exam not in CSAT:
        krx = [
            (
                (day, opening + timedelta(hours=1), closing + timedelta(hours=1))
                if day == exam
                else (day, opening, closing)
            )
            for day, opening, closing in krx
        ]
    us = us_sessions(opens["US"])
    for asset in W2_HISTORICAL_ASSETS:
        domestic = asset == "KODEX_200"
        market, sessions = ("KRX", krx) if domestic else ("US", us)
        frame = _source_frame(raw / f"{asset}.csv")
        _check_ohlc(asset, frame, opens[market])
        prices = dict(zip(frame.index, frame[["Open", "Close"]].itertuples(index=False, name=None)))
        new = quote_asset(asset, prices, sessions, domestic=domestic)
        previous = tape["assets"][asset]
        for name in ("opens", "closes"):
            context = [
                row
                for row in previous[name]["rows"]
                if pd.Timestamp(row["reference_at"]) >= asset_history_from
            ]
            previous[name]["rows"] = context + new[name]["rows"]

    for market, sessions in (("KRX", krx), ("US", us)):
        tape["sessions"][market] = [
            row
            for row in tape["sessions"][market]
            if pd.Timestamp(row["open_at"]) >= asset_history_from
        ] + [
            {"open_at": _iso(opening), "close_at": _iso(closing)}
            for _, opening, closing in sessions
        ]
    # decisions() drops the first KRX row only because a standalone tape has no prior mark.
    # The merged tape already provides that mark from 2025.
    first_kr = krx[0]
    old_context = (first_kr[0] - timedelta(days=1), first_kr[1], first_kr[2])
    tape["decisions"] = [at for at in tape["decisions"] if pd.Timestamp(at) >= warmup] + [
        _iso(at) for at in decisions([old_context, *krx], opens["US"])
    ]

    vintage_start = start - timedelta(days=17)
    tape["fx"]["rows"] = [
        row
        for row in tape["fx"]["rows"]
        if fx_history_from <= pd.Timestamp(row["reference_at"])
        and pd.Timestamp(row["reference_at"]).tz_convert(NEW_YORK).date() < vintage_start
    ] + load_vintages(raw / "alfred", vintage_start, end)

    # Benchmark needs only warmup context and the actual holdout decisions.
    missing = []
    market = benchmark_returns(tape, kospi, sp500, missing)
    if missing:
        raise ValueError(f"missing {len(missing)} index sessions: {missing[:5]}")
    return tape, market


def new_env(dataset, cfg, bounds, signals, *, safeguard=True):
    return RecoveryRegime(
        dataset, cfg.env, *bounds, signals, safeguard=safeguard, modes=TREND_MODES
    )


def check_reference(cfg, checked, bounds, model, reference_daily_path):
    signals = recovery_signals(checked.dataset.execution, trend_modes=True)
    reference = pd.read_parquet(reference_daily_path)["ppo"]
    env = new_env(checked.dataset, cfg, bounds, signals)
    try:
        replayed, _, _ = replay(env, lambda obs: action_weights(model, obs))
    finally:
        env.close()
    if not reference.index.equals(replayed.index):
        raise ValueError("frozen checkpoint cannot reproduce the 2025 evaluation dates")
    np.testing.assert_allclose(replayed["return"], reference, rtol=0, atol=1e-12)


def evaluate(args):
    freeze_bytes = args.freeze.read_bytes()
    freeze = json.loads(freeze_bytes)
    if (
        sha256(args.model.read_bytes()) != freeze["model_sha256"]
        or freeze["protocol"] != TREND_PROTOCOL
    ):
        raise ValueError("model or protocol does not match the frozen plan")
    start = pd.Timestamp(freeze["test_start_inclusive_seoul"], tz=SEOUL)
    end = pd.Timestamp(freeze["test_end_exclusive_seoul"], tz=SEOUL)
    cfg, _, checked, bounds = _authorized("2025-replay", args.preflight)
    if (cfg.env.commission_rate, cfg.env.slippage_rate) != (
        freeze["commission_rate"],
        freeze["slippage_rate"],
    ):
        raise ValueError("trading costs differ from the freeze")
    torch.set_num_threads(1)
    model = PPO.load(args.model, device="cpu")
    check_reference(cfg, checked, bounds[-1], model, args.reference_daily)
    print("REFERENCE_REPLAY_MATCHED", flush=True)

    pinned_tape = args.preflight.parent / "native" / "market_execution.json"
    tape, market = extend_tape(
        pinned_tape, args.sources, args.historical_indexes, freeze, start.date(), end.date()
    )
    execution = read_execution(tape, tuple(tape["asset_order"]))
    dataset = TrainingDataset(*execution.frames(), (), {}, execution)
    signals = recovery_signals(execution, trend_modes=True)
    env = new_env(dataset, cfg, (start, end), signals)
    comparator = new_env(dataset, cfg, (start, end), signals, safeguard=False)
    try:
        ppo, _, _ = replay(env, lambda obs: action_weights(model, obs))
        equal, _, _ = replay(comparator, lambda _: "equal")
        guards = env.guard_events
    finally:
        env.close()
        comparator.close()
    if not ppo.index.equals(equal.index):
        raise ValueError("PPO and equal-weight evaluation dates differ")
    ledger = pd.DataFrame(
        {"ppo": ppo["return"], "equal": equal["return"], "market": market.reindex(ppo.index)}
    )
    if not np.isfinite(ledger.to_numpy()).all() or ledger.index[-1].tz_convert(SEOUL).date() != (
        end.date() - timedelta(days=1)
    ):
        raise ValueError("incomplete matched holdout valuation interval")

    score = scorecard({name: metrics(ledger[name]) for name in ledger})
    payload = {
        "experiment": freeze["experiment"],
        "freeze_sha256": sha256(freeze_bytes),
        "model_sha256": freeze["model_sha256"],
        "reference_replay": "daily net returns matched within 1e-12",
        "first_valuation": ledger.index[0].isoformat(),
        "last_valuation": ledger.index[-1].isoformat(),
        "observations": len(ledger),
        "source_sha256": {
            str(p.relative_to(args.sources)): sha256(p.read_bytes())
            for p in sorted(args.sources.rglob("*.csv"))
        },
        "historical_tape_sha256": sha256(pinned_tape.read_bytes()),
        "guard_events": guards,
        "score": score,
        "sharpe_pass": score["ppo"]["sharpe_delta"] >= freeze["sharpe_delta_threshold"],
        "return_pass": score["ppo"]["return_delta"] >= freeze["cumulative_return_delta_threshold"],
    }
    args.output.mkdir(mode=0o700)
    ledger.to_parquet(args.output / "private-daily.parquet")
    (args.output / "scorecard.json").write_bytes(json_bytes(payload))
    print(
        "HOLDOUT_RESULT", {key: value for key, value in payload.items() if key != "source_sha256"}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "freeze",
        "model",
        "preflight",
        "reference_daily",
        "sources",
        "historical_indexes",
        "output",
    ):
        parser.add_argument(name, type=Path)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
