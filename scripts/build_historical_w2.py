"""Build the 2008 and 2018 W2 variants on the same 11-asset next-open tape."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from robo_advisor.data.next_open_assets import W2_HISTORICAL_ASSETS, W2_HISTORICAL_DATASETS
from robo_advisor.data.research_source_use import LOCAL_ACADEMIC_POLICY
from robo_advisor.ops.ppo_preflight import json_bytes, sha256
from scripts.build_next_open_tape import (
    ASSUMPTIONS,
    WindowRecipe,
    assemble_tape,
    quote_asset,
    verify,
    write_window_recipe,
)
from scripts.collect_historical_w2 import CALENDAR_VERSION, END, NAVER_PRICE_URL, START

LIMITATIONS = [
    "Local noncommercial academic research; source-use permissions remain unverified.",
    "Historical quote and FX release times are assumed. H.10 maximum age is 14 days.",
    "Price-only returns omit distributions. Historical vintages are unverified.",
    "Historical sessions use XKRX/XNYS schedules with documented closure and exam-day corrections.",
]
HISTORICAL_ASSUMPTIONS = {
    **ASSUMPTIONS,
    "calendar": (
        f"exchange-calendars {CALENDAR_VERSION} XKRX/XNYS with closure and exam-day corrections"
    ),
    "decision_clock": "15:30 Asia/Seoul on common KRX/US trading days",
    "fx": "H.10 assumed available the following non-federal-holiday Monday or later at 16:15 ET",
    "price_basis": (
        "Yahoo split-adjusted US OHLC with auto_adjust=False; Naver 069500 daily trading OHLC. "
        "Omit cash distributions."
    ),
}


def _source_frame(path):
    frame = pd.read_csv(path, index_col="Date", float_precision="round_trip")
    frame.index = pd.Index([date.fromisoformat(day) for day in frame.index])
    if frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{path.name} must contain unique, increasing trading dates")
    return frame


def _check_ohlc(asset, frame, expected):
    missing = expected.difference(frame.index)
    unexpected = frame.index.difference(expected)
    if len(missing) or len(unexpected):
        raise ValueError(
            f"{asset}: calendar mismatch; missing={list(missing)}, extra={list(unexpected)}"
        )
    ohlc = frame[["Open", "High", "Low", "Close"]]
    middle = ohlc[["Open", "Close"]]
    if (
        not np.isfinite(ohlc).to_numpy().all()
        or ohlc.le(0).any().any()
        or middle.lt(ohlc["Low"], axis=0).any().any()
        or middle.gt(ohlc["High"], axis=0).any().any()
    ):
        raise ValueError(f"{asset}: nonpositive, nonfinite or inconsistent OHLC")


def build_historical_tape(raw):
    paths = {
        key: raw / f"{key}.csv"
        for key in (*W2_HISTORICAL_ASSETS, "DEXKOUS", "KRX_sessions", "US_sessions")
    }
    calendars = {market: _source_frame(paths[f"{market}_sessions"]) for market in ("KRX", "US")}
    sessions = {
        market: [
            (day, pd.Timestamp(row.open), pd.Timestamp(row.close))
            for day, row in schedule.iterrows()
        ]
        for market, schedule in calendars.items()
    }
    fx = pd.read_csv(paths["DEXKOUS"], index_col="observation_date")
    if not fx.index.is_unique or not fx.index.is_monotonic_increasing:
        raise ValueError("DEXKOUS must contain unique increasing reference dates")
    rates = pd.to_numeric(fx["DEXKOUS"], errors="raise").dropna()
    if not np.isfinite(rates).all() or rates.le(0).any():
        raise ValueError("DEXKOUS observations must be finite and positive")

    assets, coverage = {}, {}
    for asset in W2_HISTORICAL_ASSETS:
        domestic = asset == "KODEX_200"
        market = "KRX" if domestic else "US"
        frame = _source_frame(paths[asset])
        _check_ohlc(asset, frame, calendars[market].index)
        coverage[asset] = {
            "first_date": frame.index[0].isoformat(),
            "last_date": frame.index[-1].isoformat(),
            "rows": len(frame),
        }
        prices = dict(zip(frame.index, frame[["Open", "Close"]].itertuples(index=False, name=None)))
        assets[asset] = quote_asset(asset, prices, sessions[market], domestic=domestic)
    tape = assemble_tape(
        assets,
        sessions["KRX"],
        sessions["US"],
        paths["DEXKOUS"],
        date.fromisoformat(START),
        date.fromisoformat(END),
    )
    hashes = {path.name: sha256(path.read_bytes()) for path in paths.values()}
    sources = {
        asset: {
            "acquisition_sha256": hashes[f"{asset}.csv"],
            "source_ref": (
                NAVER_PRICE_URL
                if asset == "KODEX_200"
                else f"https://finance.yahoo.com/quote/{asset}/history"
            ),
            "status": "unverified",
        }
        for asset in W2_HISTORICAL_ASSETS
    }
    sources["FX"] = {
        "acquisition_sha256": hashes["DEXKOUS.csv"],
        "source_ref": "https://fred.stlouisfed.org/series/DEXKOUS",
        "status": "unverified",
    }
    return tape, sources, hashes, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--approval-ref", required=True)
    parser.add_argument("--w2-training-config", type=Path, required=True)
    parser.add_argument(
        "--verify", type=Path, required=True, help="Existing 2018 W2 execution tape"
    )
    args = parser.parse_args()

    tape, sources, hashes, coverage = build_historical_tape(args.raw)
    comparison = verify(tape, json.loads(args.verify.read_bytes()))
    lineage = {
        "asset_order": list(W2_HISTORICAL_ASSETS),
        "dataset_kind": "experimental_real",
        "training_approved": False,
        "builder": "scripts/build_historical_w2.py",
        "builder_sha256": sha256(Path(__file__).read_bytes()),
        "source_files": hashes,
        "first_warmup_at": tape["decisions"][0],
        "assumptions": HISTORICAL_ASSUMPTIONS,
        "limitations": LIMITATIONS,
        "source_coverage": coverage,
        "verification_against_w2_2018": comparison,
    }
    config = json.loads(args.w2_training_config.read_bytes())
    config["env"]["mvo_observation"] = False
    args.output.mkdir(mode=0o700, parents=True)
    tape_bytes, lineage_bytes = json_bytes(tape), json_bytes(lineage)
    for year, start in (("2008", "2008-01-01"), ("2018", "2018-02-01")):
        dataset_id = W2_HISTORICAL_DATASETS[year]
        window = WindowRecipe(
            directory=year,
            window_id="W2",
            bounds=(start, "2024-01-01", "2025-01-01", END),
            dataset_id=dataset_id,
            calendar_source=HISTORICAL_ASSUMPTIONS["calendar"],
            policy_version=dataset_id,
            source_policy=LOCAL_ACADEMIC_POLICY,
            assumptions=HISTORICAL_ASSUMPTIONS,
            limitations=LIMITATIONS,
        )
        write_window_recipe(
            args.output, window, tape_bytes, tape, lineage_bytes, sources, args.approval_ref, config
        )
    print(json.dumps({"source_coverage": coverage, "verification": comparison}, indent=2))


if __name__ == "__main__":
    main()
