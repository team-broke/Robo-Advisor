"""Replay fixed and risk-managed allocation controls on the reviewed W2 tape."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.backtest.next_open_comparison import (
    _monthly,
    _rollout,
    evaluation_environment,
    load_reviewed_checkpoint,
    replay_period,
)
from robo_advisor.ops.ppo_preflight import execution_period

if __package__:
    from .w2_credit_signal import BASE_EQUITY, credit_month_at, load_credit_signal
else:
    from w2_credit_signal import BASE_EQUITY, credit_month_at, load_credit_signal

EQUITY = ("SPY", "IWM", "EFA", "EEM", "VNQ", "KODEX_200")
DEFENSIVE = ("IEF", "TIP", "LQD", "GLD", "DBC")
SEEDS = (42, 123, 2024)
HISTORICAL_YEARS = (2021, 2022, 2023)


def volatility_target(returns):
    """Size the equity sleeve using marks available at each decision."""
    volatility = returns[list(EQUITY)].mean(axis=1, skipna=False).rolling(20).std()
    normal = volatility.shift(1).rolling(252).median()
    ratio = normal / volatility.where(volatility > 0)
    return (BASE_EQUITY * ratio).clip(0.35, 0.85).fillna(BASE_EQUITY)


def load_benchmark(path):
    frame = pd.read_csv(path)
    frame["return_end"] = pd.to_datetime(frame["return_end"], utc=True)
    if not frame["return_end"].is_monotonic_increasing:
        raise ValueError("market benchmark timestamps must be increasing")
    frame["return_start"] = frame["return_end"].shift()
    return frame.set_index("return_end", verify_integrity=True)


def record(rows, ledgers, period, strategy, path, dates, reference, complete=True, reason=None):
    ends = pd.DatetimeIndex(path["return_end"])
    starts = pd.DatetimeIndex(path["return_start"])
    if not (starts.equals(dates[: len(path)]) and ends.equals(dates[1 : len(path) + 1])):
        raise ValueError(f"{period} {strategy}: replay date mismatch")
    if complete and len(path) != len(dates) - 1:
        raise ValueError(f"{period} {strategy}: missing transitions from complete replay")
    stats = calculate_metrics(path.set_index("return_end")["return"], reference) if complete else {}
    if strategy != "market_benchmark":
        stats.update(
            equity_weight=path[list(EQUITY)].sum(axis=1).mean(),
            turnover=path["turnover"].sum(),
            fees_initial_nav=path["cost"].sum(),
        )
    rows.append(
        dict(
            period=period,
            strategy=strategy,
            complete=complete,
            reason=reason,
            days=len(path),
            **stats,
        )
    )
    ledgers.append(path.assign(period=period, strategy=strategy))


def controls(assets, equity_targets, *, historical, credit_targets=None, dates=None):
    def target(allocation):
        return np.array([allocation.get(asset, 0.0) for asset in assets] + [0.0])

    def group(equity):
        return target(
            dict.fromkeys(EQUITY, equity / len(EQUITY))
            | dict.fromkeys(DEFENSIVE, (1 - equity) / len(DEFENSIVE))
        )

    yield "group_60_40_monthly", _monthly(lambda at: group(BASE_EQUITY))
    yield "group_volatility_monthly", _monthly(lambda at: group(equity_targets.loc[at]))
    if credit_targets is not None:
        valuations = dict(zip(dates[:-1], dates[1:]))

        def credit(at):
            month = credit_month_at(credit_targets, at, valuations[at])
            return group(credit_targets[month])

        yield "group_credit_monthly", _monthly(credit)
    if historical:
        return
    market = target({"SPY": 0.5, "KODEX_200": 0.5})
    equal = target(dict.fromkeys(assets, 1 / len(assets)))
    yield "etf_50_50_monthly", _monthly(lambda at: market)
    yield "etf_50_50_daily", lambda at, valuation: market
    yield "equal_weight_monthly", _monthly(lambda at: equal)


def historical_periods(checked):
    dataset = checked.dataset
    for year in HISTORICAL_YEARS:
        start = pd.Timestamp(f"{year}-01-01", tz="Asia/Seoul")
        end = pd.Timestamp(f"{year + 1}-01-01", tz="Asia/Seoul")
        lookback = checked.config.env.lookback
        subset = execution_period(dataset, start, end, lookback)
        yield str(year), subset, subset.returns.index[lookback - 1 :]


def verify_original(path, run_dir, assets, dates):
    original = pd.read_csv(run_dir / "allocation_history.csv").query("strategy == 'ppo'")
    for column, expected in (("return_start", dates[:-1]), ("return_end", dates[1:])):
        if not pd.DatetimeIndex(pd.to_datetime(original[column], utc=True)).equals(expected):
            raise ValueError("original PPO ledger dates do not match")
    for column in ("return", "cost", "turnover", *assets):
        np.testing.assert_allclose(path[column], original[column], rtol=1e-7, atol=1e-10)


def run_report(root, benchmark, output, *, credit_vintages=None):
    bench = load_benchmark(benchmark)
    credit_targets, credit_evidence = (
        load_credit_signal(credit_vintages) if credit_vintages is not None else (None, [])
    )
    rows, ledgers, checkpoints = [], [], []
    for seed in SEEDS:
        run_dir = root / "comparisons" / f"w2-11asset-2008-sharpe-seed{seed}-v1"
        spec = json.loads(run_dir.with_suffix(".spec.json").read_text())
        checked, model, _, binding = load_reviewed_checkpoint(spec, root)
        checkpoints.append(binding)

        config, safeguard = evaluation_environment(checked)
        if (config.commission_rate, config.slippage_rate, config.mdd_limit) != (
            0.00015,
            0.0005,
            0.15,
        ):
            raise ValueError("expected the reviewed costs and 15% evaluation safeguard")
        assets = tuple(checked.dataset.returns.columns)
        if set(assets) != set(EQUITY + DEFENSIVE):
            raise ValueError("expected the reviewed 11-asset universe")
        periods = [
            (period.name, *replay_period(checked, period)) for period in checked.periods[-2:]
        ]
        if seed == SEEDS[0]:
            equity_targets = volatility_target(checked.dataset.returns)
            periods.extend(historical_periods(checked))
        for period, dataset, dates in periods:
            reference_rows = bench.loc[dates[1:]].rename_axis("return_end")
            if not pd.DatetimeIndex(reference_rows["return_start"]).equals(dates[:-1]):
                raise ValueError(f"{period}: benchmark dates do not match")
            reference = reference_rows["return"]
            historical = period.isdigit()
            if seed == SEEDS[0]:
                print(f"{period}: {len(dates) - 1} transitions", flush=True)
                record(
                    rows,
                    ledgers,
                    period,
                    "market_benchmark",
                    reference_rows.reset_index(),
                    dates,
                    reference,
                )
                for name, actor in controls(
                    assets,
                    equity_targets,
                    historical=historical,
                    credit_targets=credit_targets,
                    dates=dates,
                ):
                    path, _, complete, reason = _rollout(dataset, config, dates, actor)
                    record(rows, ledgers, period, name, path, dates, reference, complete, reason)
                if not historical:
                    free = config.model_copy(update={"commission_rate": 0.0, "slippage_rate": 0.0})
                    for name, actor in controls(assets, equity_targets, historical=False):
                        if name == "group_volatility_monthly":
                            continue
                        path, _, complete, reason = _rollout(dataset, free, dates, actor)
                        record(
                            rows,
                            ledgers,
                            period,
                            name + "_no_cost",
                            path,
                            dates,
                            reference,
                            complete,
                            reason,
                        )
            if not historical:
                path, _, complete, reason = _rollout(dataset, config, dates, model=model)
                record(
                    rows, ledgers, period, f"ppo_{seed}", path, dates, reference, complete, reason
                )
                if period == "test":
                    verify_original(path, run_dir, assets, dates)

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    pd.concat(ledgers, ignore_index=True).to_csv(output / "daily_ledgers.csv", index=False)
    metadata = {
        "benchmark_sha256": hashlib.sha256(benchmark.read_bytes()).hexdigest(),
        "commission_rate": config.commission_rate,
        "slippage_rate": config.slippage_rate,
        "safeguard": safeguard,
        "mdd_limit": config.mdd_limit,
        "equity_assets": EQUITY,
        "defensive_assets": DEFENSIVE,
        "checkpoints": checkpoints,
        **({"credit_vintages": credit_evidence} if credit_evidence else {}),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Reviewed W2 experiment root")
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--credit-vintages", type=Path, help="Validated ALFRED snapshot directory")
    args = parser.parse_args()
    run_report(args.root, args.benchmark, args.output, credit_vintages=args.credit_vintages)


if __name__ == "__main__":
    main()
