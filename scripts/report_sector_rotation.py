"""Evaluate a fixed relative-strength sector hypothesis with reviewed next-open accounting."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.backtest.next_open_comparison import _monthly
from robo_advisor.ops.ppo_preflight import execution_period
from robo_advisor.rl.market_execution_input import read_execution
from robo_advisor.rl.training import EnvironmentConfig, TrainingDataset
from scripts.build_historical_w2 import _check_ohlc, _source_frame
from scripts.build_next_open_tape import assemble_tape, quote_asset
from scripts.collect_sector_rotation import END, SECTORS, START
from scripts.report_w2_market_exposure import load_benchmark

ASSETS = ("SPY", *SECTORS, "KODEX_200")
YEARS = tuple(range(2018, 2026))


def sector_ranks(prices):
    """Use 252- through 21-session-old adjusted closes and a stable tie-break."""
    scores = (
        prices.loc[:, sorted(SECTORS)].shift(21) / prices.loc[:, sorted(SECTORS)].shift(252) - 1
    )
    return scores.dropna().rank(axis=1, ascending=False, method="first")


def allocation(names):
    weights = dict.fromkeys(names, 0.50 / len(names))
    weights["KODEX_200"] = 0.50
    return np.array([weights.get(asset, 0.0) for asset in ASSETS] + [0.0])


def build_inputs(raw, reference):
    paths = {
        asset: (reference if asset == "KODEX_200" else raw) / f"{asset}.csv" for asset in ASSETS
    }
    paths.update(
        {key: reference / f"{key}.csv" for key in ("DEXKOUS", "KRX_sessions", "US_sessions")}
    )
    calendars = {key: _source_frame(paths[f"{key}_sessions"]) for key in ("KRX", "US")}
    sessions = {
        key: [
            (day, pd.Timestamp(row.open), pd.Timestamp(row.close)) for day, row in panel.iterrows()
        ]
        for key, panel in calendars.items()
    }
    prices, assets, coverage = {}, {}, {}
    for asset in ASSETS:
        domestic = asset == "KODEX_200"
        market = "KRX" if domestic else "US"
        frame = _source_frame(paths[asset])
        _check_ohlc(asset, frame, calendars[market].index)
        coverage[asset] = {
            "start": str(frame.index[0]),
            "end": str(frame.index[-1]),
            "sessions": len(frame),
        }
        if asset in SECTORS:
            adjusted = frame["Adj Close"]
            if not np.isfinite(adjusted).all() or adjusted.le(0).any():
                raise ValueError(f"{asset}: invalid adjusted close")
            prices[asset] = adjusted
        opens_closes = dict(
            zip(frame.index, frame[["Open", "Close"]].itertuples(index=False, name=None))
        )
        assets[asset] = quote_asset(asset, opens_closes, sessions[market], domestic=domestic)
    tape = assemble_tape(
        assets,
        sessions["KRX"],
        sessions["US"],
        paths["DEXKOUS"],
        date.fromisoformat(START),
        date.fromisoformat(END),
    )
    execution = read_execution(tape, ASSETS)
    returns, rsi, macd = execution.frames()
    checksums = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    adjusted = pd.DataFrame(prices)
    adjusted.index = pd.DatetimeIndex(calendars["US"].close) + pd.Timedelta(hours=2)
    return (
        TrainingDataset(returns, rsi, macd, (), checksums, execution),
        sector_ranks(adjusted),
        coverage,
    )


def replay(env, dates, actor, benchmark):
    _, initial = env.reset(seed=0)
    if initial["timestamp"] != dates[0]:
        raise ValueError("initial decision date does not match")
    nav = initial["nav"]
    rows = []
    for at, valuation in zip(dates[:-1], dates[1:]):
        order = actor(at, valuation)
        _, _, terminated, truncated, info = env.step_target(order)
        if (info["reward_start_at"], info["reward_end_at"]) != (at, valuation):
            raise ValueError("replay dates do not match")
        rows.append(
            (
                at,
                valuation,
                info["nav"] / nav - 1,
                info["turnover"],
                info["cost"],
                (
                    ""
                    if order is None
                    else "|".join(asset for asset, weight in zip(ASSETS, order) if weight > 0)
                ),
            )
        )
        nav = info["nav"]
        if terminated or truncated:
            break
    path = pd.DataFrame(
        rows, columns=("return_start", "return_end", "return", "turnover", "cost", "order_assets")
    )
    complete = (
        len(path) == len(dates) - 1
        and info["execution_complete"]
        and info["reason"] == "data_exhausted"
    )
    returns = path.set_index("return_end")["return"]
    metrics = calculate_metrics(returns, benchmark) if complete else {}
    return path, dict(complete=bool(complete), reason=info["reason"], days=len(path), **metrics)


def qualifies(results):
    def wins(table, metric):
        sector = table.loc["sector_top3"]
        return bool(
            sector["complete"]
            and all(
                table.loc[name, "complete"] and sector[metric] > table.loc[name, metric]
                for name in ("etf_50_50", "sector_equal_weight")
            )
        )

    validation = results.loc[2024]
    historical_wins = sum(
        wins(results.loc[year], "sharpe") and wins(results.loc[year], "cumulative_return")
        for year in range(2018, 2024)
    )
    return {
        "historical_wins": historical_wins,
        "validation_sharpe_wins": wins(validation, "sharpe"),
        "validation_return_wins": wins(validation, "cumulative_return"),
        "promote": historical_wins >= 4
        and wins(validation, "sharpe")
        and wins(validation, "cumulative_return"),
    }


def run(raw, reference, benchmark, output):
    output.mkdir(parents=True, exist_ok=True)
    data, ranks, coverage = build_inputs(raw, reference)
    bench = load_benchmark(benchmark)
    config = EnvironmentConfig(mdd_limit=0.15, commission_rate=0.00015, slippage_rate=0.0005)
    rows, paths = [], []

    def top3(at):
        offset = ranks.index.searchsorted(at, side="left") - 1
        if offset < 0:
            raise ValueError("sector signal does not have sufficient known history")
        return allocation(tuple(ranks.columns[ranks.iloc[offset].le(3)]))

    for year in YEARS:
        start, end = (pd.Timestamp(f"{y}-01-01", tz="Asia/Seoul") for y in (year, year + 1))
        subset = execution_period(data, start, end, config.lookback)
        dates = subset.returns.index[config.lookback - 1 :]
        matching = bench.loc[dates[1:]]
        if not pd.DatetimeIndex(matching.return_start).equals(dates[:-1]):
            raise ValueError(f"{year}: market benchmark intervals do not align")
        ref = matching["return"]
        rows.append(
            dict(
                year=year,
                strategy="market",
                complete=True,
                reason="index",
                days=len(ref),
                **calculate_metrics(ref),
            )
        )
        controls = {
            "etf_50_50": lambda _: allocation(("SPY",)),
            "sector_equal_weight": lambda _: allocation(SECTORS),
            "sector_top3": top3,
            "universe_equal_weight": lambda _: np.r_[np.full(len(ASSETS), 1 / len(ASSETS)), 0.0],
        }
        with data.execution.environment(subset.returns.index, config, subset.risk_tags) as env:
            for name, weights in controls.items():
                path, metrics = replay(env, dates, _monthly(weights), ref)
                paths.append(path.assign(year=year, strategy=name))
                rows.append(dict(year=year, strategy=name, **metrics))
        print(f"{year}: {len(ref)} intervals", flush=True)
    result = pd.DataFrame(rows).set_index(["year", "strategy"])
    result.to_csv(output / "metrics.csv")
    pd.concat(paths, ignore_index=True).to_csv(output / "daily.csv", index=False)
    gate = qualifies(result)
    payload = {
        "coverage": coverage,
        "input_hashes": data.file_sha256,
        "gate": gate,
        "benchmark_sha256": hashlib.sha256(benchmark.read_bytes()).hexdigest(),
    }
    (output / "metadata.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(result[["complete", "sharpe", "cumulative_return", "mdd"]].round(4).to_string())
    print(gate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "reference", "benchmark", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args.raw, args.reference, args.benchmark, args.output)


if __name__ == "__main__":
    main()
