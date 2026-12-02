"""Align the annual research replays and report calendar-matched relative metrics."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from robo_advisor.backtest.metrics import calculate_metrics
from scripts.benchmark_returns import _index, benchmark_returns
from scripts.report_w2_market_exposure import load_benchmark
from scripts.run_w2_annual_walk_forward import SEEDS

START = "2007-01-01"
END = "2026-01-01"
STRATEGIES = ("equal_weight", "mvo")


def _fetch(symbol, path):
    if path.exists():
        return
    frame = yf.Ticker(symbol).history(start=START, end=END, auto_adjust=False, timeout=30)
    if frame.empty:
        raise ValueError(f"missing index history for {symbol}")
    frame.index = frame.index.date
    frame.to_csv(path, index_label="Date")


def build_benchmark(tape, legacy, output):
    output.mkdir(parents=True, exist_ok=True)
    indices = [output / f"{name}.csv" for name in ("kospi", "sp500")]
    for symbol, path in zip(("^KS11", "^GSPC"), indices):
        _fetch(symbol, path)
    missing = []
    data = json.loads(tape.read_bytes())
    series = benchmark_returns(data, *(_index(path) for path in indices), missing)
    if not np.isfinite(series).all():
        raise ValueError("nonfinite extended market returns")
    old = load_benchmark(legacy)["return"]
    overlap = series.index.intersection(old.index)
    if not len(overlap):
        raise ValueError("the legacy market tape does not overlap the extension")
    difference = abs(series.loc[overlap] - old.loc[overlap])
    # Keep the original reviewed return tape for the already published dates.
    series.loc[overlap] = old.loc[overlap]
    series.rename("return").to_csv(output / "market.csv")
    payload = {
        "history": [str(series.index[0]), str(series.index[-1])],
        "legacy_overlap_days": len(overlap),
        "max_abs_difference": float(difference.max()),
        "source_gaps": missing,
        "sha256": {
            file.name: hashlib.sha256(file.read_bytes()).hexdigest()
            for file in [*indices, legacy, tape]
        },
    }
    (output / "market-sources.json").write_text(json.dumps(payload, indent=2) + "\n")


def _relative(row, file, market):
    if not row["complete"]:
        return {}
    frame = pd.read_csv(file, parse_dates=["return_start", "return_end"])
    starts = pd.DatetimeIndex(frame.return_start)
    returns = frame.set_index("return_end")["return"]
    matched = market.loc[returns.index]
    if not starts.equals(pd.DatetimeIndex(matched.return_start)):
        raise ValueError(f"{file}: benchmark intervals do not match")
    benchmark = matched["return"]
    metrics = calculate_metrics(returns, benchmark)
    reference = calculate_metrics(benchmark)
    return {
        **metrics,
        "market_sharpe": reference["sharpe"],
        "market_return": reference["cumulative_return"],
        "delta_market_return": metrics["cumulative_return"] - reference["cumulative_return"],
        "delta_market_sharpe": metrics["sharpe"] - reference["sharpe"],
    }


def summarize(output, benchmark):
    market = load_benchmark(benchmark)
    rows = []
    for path in sorted(output.glob("*/summary.json")):
        data = json.loads(path.read_text())
        year, arm = data["year"], data["arm"]
        if arm == "baselines":
            for key in STRATEGIES:
                stats = data[key]
                rows.append(
                    dict(year=year, arm=key, seed=None, reward=None, **stats)
                    | _relative(stats, path.parent / f"{key}.csv", market)
                )
        else:
            stats = data["test"]
            val_complete = any(candidate["complete"] for candidate in data["validation"])
            rows.append(
                dict(
                    year=year,
                    arm=arm,
                    seed=data["seed"],
                    reward=data["reward"],
                    validation_complete=val_complete,
                    selected_steps=data["selected_steps"],
                    **stats,
                )
                | _relative(stats, path.parent / "test.csv", market)
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "annual-individual.csv", index=False)
    ppo = frame[frame.seed.notna()]
    controls = frame[frame.seed.isna()].set_index(["year", "arm"])
    summaries = []
    for (year, arm, reward), group in ppo.groupby(["year", "arm", "reward"]):
        complete = group[group.complete]
        result = {
            "year": year,
            "arm": arm,
            "reward": reward,
            "runs": len(group),
            "test_complete": len(complete),
            "validation_complete": int(group.validation_complete.sum()),
            "mdd_stops": int(group.reason.eq("mdd_limit_exceeded").sum()),
        }
        if len(complete) == len(group) == len(SEEDS):
            result.update(
                {
                    key: float(complete[key].mean())
                    for key in (
                        "sharpe",
                        "cumulative_return",
                        "mdd",
                        "delta_market_return",
                        "delta_market_sharpe",
                    )
                }
            )
            for baseline in STRATEGIES:
                ref = controls.loc[(year, baseline)]
                if ref["complete"]:
                    result[f"delta_{baseline}_sharpe"] = result["sharpe"] - ref["sharpe"]
        summaries.append(result)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "annual-summary.csv", index=False)
    threshold_fields = {
        "assignment_sharpe": ("delta_equal_weight_sharpe", 0.2),
        "assignment_return": ("delta_market_return", 0.10),
        "team_sharpe": ("delta_market_sharpe", 0.2),
    }
    scorecard = summary[["year", "arm", "reward", "test_complete"]].copy()
    for label, (column, threshold) in threshold_fields.items():
        observed = summary.reindex(columns=[column])[column]
        scorecard[label] = observed.ge(threshold).astype("boolean").where(observed.notna())
    scorecard["assignment_both"] = (
        scorecard.assignment_sharpe & scorecard.assignment_return
    ).where(scorecard.assignment_sharpe.notna() & scorecard.assignment_return.notna())
    scorecard.to_csv(output / "annual-scorecard.csv", index=False)
    starts = ("expanding_2008", "expanding_2018")
    fields = ("complete", "sharpe", "cumulative_return")
    expand = ppo[ppo.arm.isin(starts)].reindex(columns=["year", "seed", "arm", *fields])
    if len(expand):
        paired = expand.pivot(index=["year", "seed"], columns="arm", values=list(fields))
        paired = paired.reindex(columns=pd.MultiIndex.from_product([fields, starts]))
        both_complete = paired[("complete", "expanding_2008")].eq(True) & paired[
            ("complete", "expanding_2018")
        ].eq(True)
        comparison = pd.DataFrame({"both_complete": both_complete})
        for metric in ("sharpe", "cumulative_return"):
            comparison[f"delta_2008_{metric}"] = (
                paired[(metric, "expanding_2008")] - paired[(metric, "expanding_2018")]
            ).where(both_complete)
        comparison.to_csv(output / "annual-start-comparison.csv")
    print(f"{len(ppo)} trained runs, {len(controls)} controls, {len(summary)} annual groups")
    print(summary.tail(10).round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    collect = mode.add_parser("benchmark")
    for key in ("tape", "legacy", "output"):
        collect.add_argument(f"--{key}", type=Path, required=True)
    report = mode.add_parser("summarize")
    for key in ("output", "benchmark"):
        report.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "benchmark":
        build_benchmark(args.tape, args.legacy, args.output)
    else:
        summarize(args.output, args.benchmark)


if __name__ == "__main__":
    main()
