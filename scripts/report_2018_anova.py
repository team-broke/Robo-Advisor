"""2018년부터 확장한 W0·W1·W2 보상 3종 × seed 3개 실험의 ANOVA 검정 1·2·3과 보고서용 표·그림(#187, #215).

입력은 학습 PC에서 가져온 파생 결과(실행별 일별 수익률·전략 지표·검증 점수)와, 로컬에만 두는
시장 벤치마크 수익률(``scripts/benchmark_returns.py``)이다. 벤치마크 일별 수익률은 출력하지 않고
집계 지표와 국면 라벨만 쓴다.

    <runs>/<run_id>/daily_returns.csv, strategy_metrics.csv
    <runs>/training.json   # {run_id: {window, reward, seed, validation_best, ...}}

- 검정 1: 보상 3종 One-way. 표본은 보상·seed·윈도우별 Test Sharpe(그룹당 9개).
- 보상 선택: 보상별 seed·윈도우 평균 Validation Sharpe 최대(Test로 고르지 않음).
- 검정 2: 전략 One-way. 세 윈도우의 21거래일 블록 Sharpe, PPO는 선택 보상의 seed 평균 수익률.
- W0(Test 2022)은 하락 국면 표본을 확보하려고 추가한 창이다(#215). 학습은 약 3년이다.
- 검정 3: 전략 × 국면 Two-way. 국면은 블록 직전 60거래일 벤치마크 복리수익률 ±5%(8절).

    python scripts/report_2018_anova.py --runs artifacts/sweep-2018 \\
        --benchmark ~/w2long-inputs/benchmark-returns.csv --output docs/report
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.formula.api import ols  # noqa: E402
from statsmodels.stats.anova import anova_lm  # noqa: E402

from robo_advisor.backtest.metrics import calculate_metrics  # noqa: E402
from robo_advisor.experiments.anova import (  # noqa: E402
    reward_anova,
    save_anova,
    strategy_anova,
    strategy_regime_anova,
)
from robo_advisor.experiments.anova_samples import (  # noqa: E402
    average_seed_returns,
    block_samples,
    regime_block_samples,
    reward_samples,
)
from scripts.report_w2 import INK, INK_2, SERIES, STRATEGIES, savefig, style  # noqa: E402
from scripts.report_w2_anova import effects, load_runs, power  # noqa: E402

REWARDS = ("return", "sharpe", "mdd_penalty")
WINDOWS = {"W0": "Test 2022", "W1": "Test 2024", "W2": "Test 2025"}
METRICS = ("cumulative_return", "sharpe", "mdd", "volatility")


def run_table(runs):
    rows = []
    for run_id, run in runs.items():
        ppo = run["metrics"].loc["ppo"]
        rows.append(
            {
                "run_id": run_id,
                "window": run["window"],
                "reward": run["reward"],
                "seed": int(run["seed"]),
                "validation_sharpe": run["validation_best"]["score"],
                "validation_step": run["validation_best"]["timesteps"],
                **{f"test_{m}": float(ppo[m]) for m in METRICS},
                "complete": bool(ppo["complete"]),
            }
        )
    order = {name: i for i, name in enumerate(REWARDS)}
    frame = pd.DataFrame(rows)
    frame["_order"] = frame.reward.map(order)
    return frame.sort_values(["window", "_order", "seed"]).drop(columns="_order")


def window_baselines(runs):
    """MVO·동일가중은 결정론적이므로 같은 윈도우의 실행마다 같은 경로여야 한다."""
    out = {}
    for window in WINDOWS:
        chosen = [run for run in runs.values() if run["window"] == window]
        frames = [run["returns"][["mvo", "equal_weight"]] for run in chosen]
        if not all(frame.equals(frames[0]) for frame in frames[1:]):
            raise ValueError(f"{window} baselines differ across runs")
        out[window] = chosen[0]
    return out


def block_sensitivity(blocks):
    """확률화 블록 모형(블록 = 윈도우 × 블록 번호)과 Friedman 검정."""
    data = blocks.assign(block=blocks.window + "-" + blocks.block_id.astype(str))
    model = ols("sharpe ~ C(strategy) + C(block)", data=data).fit()
    table = anova_lm(model, typ=2)
    total = float(((data.sharpe - data.sharpe.mean()) ** 2).sum())
    result = {}
    for name, key in (("C(strategy)", "strategy"), ("C(block)", "block")):
        row = table.loc[name]
        result[key] = {
            "df": float(row["df"]),
            "F": float(row["F"]),
            "p": float(row["PR(>F)"]),
            "eta_squared": float(row["sum_sq"]) / total,
        }
    wide = data.pivot(index="block", columns="strategy", values="sharpe")[list(STRATEGIES)]
    friedman = stats.friedmanchisquare(*(wide[c] for c in wide.columns))
    return {
        "randomized_block_anova": result,
        "friedman": {"statistic": float(friedman.statistic), "p": float(friedman.pvalue)},
    }


def market_table(table, baselines, benchmark, selected):
    """윈도우별 PPO(선택 보상 seed 평균 지표)·MVO·동일가중·시장 벤치마크 비교."""
    out = {}
    for window, first in baselines.items():
        index = first["returns"].index
        market = benchmark.reindex(index)
        if market.isna().any():
            raise ValueError(f"{window} benchmark misses Test transitions")
        stats_ = calculate_metrics(market)
        ppo = table[table.window.eq(window) & table.reward.eq(selected)]
        rows = {
            "ppo": {m: float(ppo[f"test_{m}"].mean()) for m in METRICS},
            "mvo": {m: float(first["metrics"].at["mvo", m]) for m in METRICS},
            "equal_weight": {m: float(first["metrics"].at["equal_weight", m]) for m in METRICS},
            "market_50_50": {m: float(stats_[m]) for m in METRICS},
        }
        runs_ = table[table.window.eq(window)]
        out[window] = {
            "transitions": int(len(index)),
            "start": str(index[0]),
            "end": str(index[-1]),
            "strategies": rows,
            "ppo_minus_market": {
                "sharpe": rows["ppo"]["sharpe"] - rows["market_50_50"]["sharpe"],
                "cumulative_return": rows["ppo"]["cumulative_return"]
                - rows["market_50_50"]["cumulative_return"],
            },
            "ppo_minus_equal_weight_sharpe": rows["ppo"]["sharpe"] - rows["equal_weight"]["sharpe"],
            "runs_beating_equal_weight_sharpe": int(
                (runs_.test_sharpe > rows["equal_weight"]["sharpe"]).sum()
            ),
            "runs_beating_market_target": int(
                (
                    (runs_.test_sharpe >= rows["market_50_50"]["sharpe"] + 0.2)
                    & (
                        runs_.test_cumulative_return
                        >= rows["market_50_50"]["cumulative_return"] + 0.10
                    )
                ).sum()
            ),
            "runs": int(len(runs_)),
        }
    return out


def figures(out, table, blocks, regimes, selected):
    style()
    out.mkdir(parents=True, exist_ok=True)
    # 12) 윈도우·보상별 seed Test Sharpe
    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(4.5 * len(WINDOWS), 4.2), sharey=True)
    for ax, window in zip(axes, WINDOWS):
        for i, (reward, color) in enumerate(zip(REWARDS, SERIES)):
            values = table[table.window.eq(window) & table.reward.eq(reward)].test_sharpe
            ax.scatter([i] * len(values), values, color=color, s=46, zorder=3)
            ax.hlines(values.mean(), i - 0.25, i + 0.25, color=INK, linewidth=2)
            ax.annotate(f"{values.mean():.2f}", (i + 0.28, values.mean()), va="center", color=INK)
        ax.set_xticks(range(len(REWARDS)), [f"{r}{' ★' if r == selected else ''}" for r in REWARDS])
        ax.set_xlim(-0.5, len(REWARDS) - 0.2)
        ax.set_title(f"{window} · {WINDOWS[window]}", fontsize=11)
    axes[0].set_ylabel("PPO Test Sharpe")
    fig.suptitle(
        "그림 12. 2018년부터 학습한 PPO의 보상별 Test Sharpe · 점 = seed, 선 = 평균, ★ = 선택 보상",
        x=0.02,
        ha="left",
        fontsize=12,
        fontweight="bold",
        color=INK,
    )
    savefig(fig, out / "fig12-2018-reward-sharpe.png")

    # 13) 전략별 블록 Sharpe(두 윈도우)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (key, color) in enumerate(zip(STRATEGIES, SERIES)):
        values = blocks[blocks.strategy.eq(key)].sharpe
        jitter = np.linspace(-0.12, 0.12, len(values))
        ax.scatter(i + jitter, values, color=color, s=26, zorder=3, alpha=0.9)
        ax.hlines(values.mean(), i - 0.3, i + 0.3, color=INK, linewidth=2)
        ax.annotate(f"평균 {values.mean():.2f}", (i + 0.32, values.mean()), va="center", color=INK)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(range(len(STRATEGIES)), list(STRATEGIES.values()))
    ax.set_xlim(-0.5, len(STRATEGIES) - 0.1)
    ax.set_ylabel("블록 Sharpe(연환산)")
    ax.set_title(
        f"그림 13. {'·'.join(WINDOWS)} 21거래일 블록 Sharpe · PPO = {selected} seed 평균 (검정 2 표본)"
    )
    savefig(fig, out / "fig13-2018-block-sharpe.png")

    # 14) 국면 × 전략 셀 평균(검정 3)
    if regimes is not None and len(regimes):
        cells = regimes.groupby(["regime", "strategy"]).sharpe.agg(["mean", "count"])
        order = [r for r in ("up", "sideways", "down") if r in cells.index.get_level_values(0)]
        fig, ax = plt.subplots(figsize=(8, 4.2))
        width = 0.26
        for j, (key, color) in enumerate(zip(STRATEGIES, SERIES)):
            means = [cells.loc[(r, key), "mean"] for r in order]
            xs = np.arange(len(order)) + (j - 1) * width
            ax.bar(xs, means, width - 0.02, color=color, label=STRATEGIES[key])
        labels = {"up": "상승", "sideways": "횡보", "down": "하락"}
        counts = {r: int(cells.loc[(r, "ppo"), "count"]) for r in order}
        ax.set_xticks(range(len(order)), [f"{labels[r]} (블록 {counts[r]})" for r in order])
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_ylabel("블록 Sharpe 평균")
        ax.legend(frameon=False, ncol=3)
        ax.set_title("그림 14. 시장 국면별 전략 블록 Sharpe 평균 (검정 3 표본)")
        savefig(fig, out / "fig14-2018-regime.png")


def save(result, target):
    if target.exists():
        shutil.rmtree(target)
    save_anova(result, target)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = load_runs(args.runs)
    if not all(run["metrics"].loc["ppo", "complete"] for run in runs.values()):
        raise ValueError("every run must complete the Test period")
    baselines = window_baselines(runs)
    table = run_table(runs)
    benchmark = pd.read_csv(args.benchmark, index_col=0, parse_dates=True)["return"]

    samples1 = reward_samples(
        {
            (run["reward"], int(run["seed"]), run["window"]): run["returns"]["ppo"]
            for run in runs.values()
        }
    )
    test1 = reward_anova(samples1, "sharpe")

    validation = table.groupby("reward").validation_sharpe.mean()
    selected = str(validation.idxmax())

    frames = {}
    for window, first in baselines.items():
        chosen = [
            run for run in runs.values() if run["window"] == window and run["reward"] == selected
        ]
        ppo = average_seed_returns(
            pd.DataFrame({run["seed"]: run["returns"]["ppo"] for run in chosen})
        )
        frames[window] = pd.DataFrame(
            {
                "ppo": ppo,
                "mvo": first["returns"]["mvo"],
                "equal_weight": first["returns"]["equal_weight"],
            }
        )
    blocks = block_samples(frames, block_size=21)
    test2 = strategy_anova(blocks, "sharpe")

    regime = regime_block_samples(blocks, {window: benchmark for window in WINDOWS})
    test3 = strategy_regime_anova(regime.samples, "sharpe") if regime.feasible else None
    # 프로토콜 검정이 불가능하면 표본이 충분한 국면만 남긴 탐색 분석을 따로 보고한다.
    short = {r for _, r in regime.insufficient_cells}
    kept = regime.samples[~regime.samples.regime.isin(short)]
    exploratory = (
        strategy_regime_anova(kept, "sharpe")
        if test3 is None and kept.regime.nunique() >= 2
        else None
    )

    anova_dir = args.output / "anova-2018"
    save(test1, anova_dir / "test1-reward")
    save(test2, anova_dir / "test2-strategy")
    if test3 is not None:
        save(test3, anova_dir / "test3-strategy-regime")
    if exploratory is not None:
        save(exploratory, anova_dir / "test3-exploratory-without-short-regimes")
    figures(args.output / "figures", table, blocks, regime.samples, selected)

    labels = (
        regime.samples.drop_duplicates(["window", "block_id"])
        .groupby(["window", "regime"])
        .size()
        .unstack(fill_value=0)
    )
    summary = {
        "design": {
            "windows": {
                "W0": "Train 2018-02–2020-12 · Validation 2021 · Test 2022",
                "W1": "Train 2018-02–2022-12 · Validation 2023 · Test 2024",
                "W2": "Train 2018-02–2023-12 · Validation 2024 · Test 2025",
            },
            "rewards": list(REWARDS),
            "seeds": sorted({int(s) for s in table.seed}),
            "protocol_deviation": (
                "그룹당 n=9(seed 3 × 윈도우 3). 프로토콜 기준은 10(seed 5 × 윈도우 2). "
                "W0 학습은 약 3년으로 과제 예시(4년)보다 짧다."
            ),
        },
        "runs": json.loads(table.to_json(orient="records")),
        "reward_means": {
            f"{window}/{reward}": {
                f"{column}_{stat}": round(float(value), 4) for (column, stat), value in row.items()
            }
            for (window, reward), row in table.groupby(["window", "reward"])[
                ["validation_sharpe", "test_sharpe", "test_cumulative_return", "test_mdd"]
            ]
            .agg(["mean", "std"])
            .iterrows()
        },
        "selection": {
            "rule": "보상별 seed·윈도우 평균 Validation Sharpe 최대",
            "validation_mean": validation.round(4).to_dict(),
            "selected_reward": selected,
        },
        "test1_reward": {
            "samples": json.loads(samples1.to_json(orient="records")),
            "effects": effects(test1),
            "diagnostics": json.loads(test1.diagnostics.to_json(orient="records")),
            "power": power(test1, len(samples1)),
        },
        "test2_strategy": {
            "blocks": int(len(blocks) // len(STRATEGIES)),
            "block_means": blocks.groupby("strategy")
            .sharpe.agg(["mean", "std"])
            .round(4)
            .to_dict(),
            "effects": effects(test2),
            "diagnostics": json.loads(test2.diagnostics.to_json(orient="records")),
            "tukey": json.loads(test2.tukey.to_json(orient="records")),
            "sensitivity": block_sensitivity(blocks),
            "power": power(test2, len(blocks)),
        },
        "test3_strategy_regime": {
            "feasible": bool(regime.feasible),
            "rules": regime.rules,
            "excluded_unknown_blocks": int(regime.excluded_unknown_blocks),
            "regime_blocks_by_window": json.loads(labels.to_json(orient="index")),
            "insufficient_cells": [list(cell) for cell in regime.insufficient_cells],
            **(
                {
                    "cell_means": {
                        f"{r}/{s}": round(float(v), 4)
                        for (r, s), v in regime.samples.groupby(["regime", "strategy"])
                        .sharpe.mean()
                        .items()
                    },
                    "effects": effects(test3),
                    "diagnostics": json.loads(test3.diagnostics.to_json(orient="records")),
                }
                if test3 is not None
                else {}
            ),
            "exploratory_without_short_regimes": (
                {
                    "note": "프로토콜 외 탐색 분석. 표본이 2개 미만인 국면을 빼고 남은 국면만 비교했다.",
                    "dropped_regimes": sorted(short),
                    "kept_blocks_per_strategy": int(len(kept) // len(STRATEGIES)),
                    "effects": effects(exploratory),
                    "diagnostics": json.loads(exploratory.diagnostics.to_json(orient="records")),
                }
                if exploratory is not None
                else None
            ),
        },
        "market_comparison": market_table(table, baselines, benchmark, selected),
    }
    path = args.output / "2018-sweep-summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
