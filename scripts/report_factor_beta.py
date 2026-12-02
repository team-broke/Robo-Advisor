"""Compare the matched 11-asset PPO ablation and a deterministic daily factor rule."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.backtest.next_open_comparison import _rollout, evaluation_environment
from robo_advisor.ops.ppo_preflight import execution_period, object_json
from robo_advisor.rl.factor_beta import factor_beta_panel
from robo_advisor.rl.training import load_training_config
from robo_advisor.rl.training_gate import authorize_research

SEEDS = (42, 123, 2024)
LABELS = {"base": "기존 PPO", "observe": "팩터 베타 관측 PPO", "reward": "팩터 베타 관측·보상 PPO"}


def _fixed_controls(input_dir):
    config = load_training_config(
        input_dir / "training_config-sharpe-s42.json",
        dataset_dir=input_dir / "native",
        research_preflight=True,
    )
    _, checked = authorize_research(config, input_dir / "preflight-sharpe-s42.json")
    environment, _ = evaluation_environment(checked)
    execution = checked.dataset.execution
    _, factor_scores = factor_beta_panel(execution.frames()[0])
    scores = pd.DataFrame(factor_scores, index=execution.decisions)
    n_assets = len(checked.dataset.returns.columns)

    def plain(at, _):
        return np.r_[np.full(n_assets, 1 / n_assets), 0.0]

    def factor(at, _):
        score = scores.loc[at].to_numpy()
        tilt = 0.25 * score / max(1.0, float(np.abs(score).max()))
        return np.r_[(1 + tilt) / n_assets, 0.0]

    rows = {}
    for period in checked.periods[1:]:
        data = execution_period(
            checked.dataset,
            pd.Timestamp(period.start),
            pd.Timestamp(period.end),
            config.env.lookback,
        )
        decisions = data.returns.index[config.env.lookback - 1 :]
        for name, actor in (("일간 동일가중", plain), ("일간 팩터 고정 규칙", factor)):
            ledger, _, complete, reason = _rollout(data, environment, decisions, actor=actor)
            if not complete:
                raise ValueError(f"{period.name} {name} did not cover all dates: {reason}")
            rows[period.name, name] = ledger.set_index("return_end")["return"]
    return rows


def _training_signature(config):
    env = config["env"].copy()
    mode = env.pop("factor_beta_mode", "off")
    env.setdefault("training_safeguard", "terminate")
    data = {key: value for key, value in config["data"].items() if key != "dataset_dir"}
    signature = {key: value for key, value in config.items() if key != "seed"}
    return {**signature, "env": env, "data": data}, mode


def report(root, baseline, benchmark=None):
    reference = None
    rows = []
    for mode in LABELS:
        parent = baseline if mode == "base" else root
        for seed in SEEDS:
            tag = "" if mode == "base" else f"-beta-{mode}"
            run = f"w2-11asset-2008-sharpe-seed{seed}{tag}-v1"
            folder = parent / "comparisons" / run
            training = object_json(
                (parent / "artifacts" / "training" / run / "manifest.json").read_bytes()
            )
            evaluation = object_json((folder / "manifest.json").read_bytes())
            metrics = pd.read_csv(folder / "strategy_metrics.csv").set_index("strategy")
            daily = pd.read_csv(folder / "daily_returns.csv").set_index("strategy")
            dates = pd.DatetimeIndex(pd.to_datetime(daily.loc["ppo", "return_end"], utc=True))
            if reference is None:
                reference = dates
                comparator = metrics.loc[
                    ["equal_weight", "mvo"], ["sharpe", "cumulative_return", "mdd"]
                ]
                baseline_config, _ = _training_signature(training["config"])
                hashes = training["data_file_sha256"]
            if (
                not dates.equals(reference)
                or not evaluation["strategy_dates_match"]
                or training["status"] != "completed"
                or training["data_file_sha256"] != hashes
                or training["actual_timesteps"] != 102400
                or not metrics.loc["ppo", "complete"]
            ):
                raise ValueError(f"{run} differs from the experiment coverage or inputs")
            current, observed_mode = _training_signature(training["config"])
            if current != baseline_config or observed_mode != ("off" if mode == "base" else mode):
                raise ValueError(f"{run} differs in settings other than factor mode")
            pd.testing.assert_frame_equal(
                comparator, metrics.loc[["equal_weight", "mvo"], comparator.columns]
            )
            best = training["validation"]["best"]
            row = metrics.loc["ppo"]
            rows.append(
                (
                    mode,
                    seed,
                    best["score"],
                    best["timesteps"],
                    row.sharpe,
                    row.cumulative_return,
                    row.mdd,
                )
            )
    values = pd.DataFrame(
        rows, columns=["mode", "seed", "validation", "steps", "sharpe", "return", "mdd"]
    )
    fixed = _fixed_controls(root / "input")
    for (period, _), series in fixed.items():
        if period == "test" and not series.index.equals(reference):
            raise ValueError("fixed control uses different test dates")

    print("# 2008년 시작 11종 W2 동적 팩터 베타 비교\n")
    print("| 전략 | seed | Validation Sharpe | 선택 스텝 | Test Sharpe | 누적수익률 | MDD |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for mode, seed, validation, steps, sharpe, ret, mdd in rows:
        print(
            f"| {LABELS[mode]} | {seed} | {validation:.3f} | {steps:,} | "
            f"{sharpe:.3f} | {ret:.2%} | {mdd:.2%} |"
        )
    print("\n| 전략 | Validation Sharpe | Test Sharpe | 누적수익률 | MDD |")
    print("|---|---:|---:|---:|---:|")
    for mode, group in values.groupby("mode", sort=False):
        v, s, r, m = group[["validation", "sharpe", "return", "mdd"]].mean()
        print(f"| {LABELS[mode]} 평균 | {v:.3f} | {s:.3f} | {r:.2%} | {m:.2%} |")
    for key, label in (("equal_weight", "월간 동일가중"), ("mvo", "월간 MVO")):
        s, r, m = comparator.loc[key]
        print(f"| {label} | — | {s:.3f} | {r:.2%} | {m:.2%} |")
    for name in ("일간 동일가중", "일간 팩터 고정 규칙"):
        v = calculate_metrics(fixed["validation", name])["sharpe"]
        s = calculate_metrics(fixed["test", name])
        print(
            f"| {name} | {v:.3f} | {s['sharpe']:.3f} | "
            f"{s['cumulative_return']:.2%} | {s['mdd']:.2%} |"
        )
    if benchmark is not None:
        market = pd.read_csv(benchmark, index_col="return_end")["return"]
        market.index = pd.to_datetime(market.index, utc=True)
        market = market.loc[reference]
        if not market.index.equals(reference):
            raise ValueError("benchmark uses different test dates")
        s = calculate_metrics(market)
        print(
            f"| 시장 50:50 | — | {s['sharpe']:.3f} | "
            f"{s['cumulative_return']:.2%} | {s['mdd']:.2%} |"
        )
    print(
        f"\nTest 수익 구간 {len(reference)}개의 날짜가 모든 전략에서 일치했다. 2025년은 기존에 확인한 진단 구간이다."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--benchmark", type=Path)
    args = parser.parse_args()
    report(args.root, args.baseline, args.benchmark)


if __name__ == "__main__":
    main()
