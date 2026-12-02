"""W2 보상 3종 × seed 3개 실험의 ANOVA(평가 프로토콜 7절)와 보고서용 표·그림.

입력은 학습 PC에서 가져온 파생 결과뿐이다(실행별 포트폴리오 일별 수익률·전략 지표·검증 점수).
원천 가격·관측·모델 가중치는 쓰지 않는다.

    <runs>/<run_id>/daily_returns.csv, strategy_metrics.csv
    <runs>/training.json   # {run_id: {reward, seed, validation_best, validation_history, ...}}

- 검정 1: 보상 3종 One-way. 표본은 보상·seed별 Test 구간 Sharpe(윈도우 W2 하나).
- 보상 선택: 검정 1 뒤 보상별 seed 평균 Validation Sharpe가 가장 높은 보상(Test로 고르지 않음).
- 검정 2: 전략 One-way. 21거래일 블록 Sharpe, PPO는 선택 보상 seed 평균 일별 수익률.
- 검정 3: 국면은 벤치마크로 정하는데 대응 벤치마크가 없어 수행 불가로 보고한다.

    python scripts/report_w2_anova.py --runs artifacts/sweep --output docs/report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.formula.api import ols  # noqa: E402
from statsmodels.stats.anova import anova_lm  # noqa: E402
from statsmodels.stats.power import FTestAnovaPower  # noqa: E402

from robo_advisor.experiments.anova import reward_anova, save_anova, strategy_anova  # noqa: E402
from robo_advisor.experiments.anova_samples import (  # noqa: E402
    average_seed_returns,
    block_samples,
    reward_samples,
)
from scripts.report_w2 import INK, INK_2, SERIES, STRATEGIES, savefig, style  # noqa: E402

REWARDS = {"return": "return", "sharpe": "sharpe", "mdd_penalty": "mdd_penalty"}
WINDOW = "W2"


def load_runs(root):
    training = json.loads((root / "training.json").read_text(encoding="utf-8"))
    runs = {}
    for run_id, meta in training.items():
        daily = pd.read_csv(root / run_id / "daily_returns.csv", parse_dates=["return_end"])
        metrics = pd.read_csv(root / run_id / "strategy_metrics.csv").set_index("strategy")
        returns = daily.pivot(index="return_end", columns="strategy", values="return").sort_index()
        runs[run_id] = {**meta, "returns": returns, "metrics": metrics}
    return runs


def run_table(runs):
    rows = []
    for run_id, run in runs.items():
        ppo = run["metrics"].loc["ppo"]
        rows.append(
            {
                "run_id": run_id,
                "reward": run["reward"],
                "seed": run["seed"],
                "validation_sharpe": run["validation_best"]["score"],
                "validation_step": run["validation_best"]["timesteps"],
                "test_sharpe": float(ppo["sharpe"]),
                "test_cumulative_return": float(ppo["cumulative_return"]),
                "test_mdd": float(ppo["mdd"]),
                "test_volatility": float(ppo["volatility"]),
                "complete": bool(ppo["complete"]),
            }
        )
    order = {name: i for i, name in enumerate(REWARDS)}
    return pd.DataFrame(rows).sort_values(
        ["reward", "seed"], key=lambda s: s.map(order) if s.name == "reward" else s
    )


def baselines_identical(runs):
    """MVO·동일가중은 결정론적이므로 실행마다 같은 경로여야 한다."""
    frames = [run["returns"][["mvo", "equal_weight"]] for run in runs.values()]
    return all(frame.equals(frames[0]) for frame in frames[1:])


def figures(out, table, blocks, selected):
    style()
    out.mkdir(parents=True, exist_ok=True)
    # 7) 보상별 seed Test Sharpe(점)와 평균(선), 옆에 Validation Sharpe
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=False)
    for ax, column, title in (
        (axes[0], "validation_sharpe", "Validation 2024 (선택 기준) · y축 확대"),
        (axes[1], "test_sharpe", "Test 2025 (검정 1 표본) · y축 확대"),
    ):
        for i, (reward, color) in enumerate(zip(REWARDS, SERIES)):
            values = table[table.reward.eq(reward)][column]
            ax.scatter([i] * len(values), values, color=color, s=46, zorder=3)
            ax.hlines(values.mean(), i - 0.25, i + 0.25, color=INK, linewidth=2)
            ax.annotate(f"{values.mean():.2f}", (i + 0.28, values.mean()), va="center", color=INK)
        ax.set_xticks(range(len(REWARDS)), [f"{r}{' ★' if r == selected else ''}" for r in REWARDS])
        ax.set_title(title, fontsize=11)
        ax.set_xlim(-0.5, len(REWARDS) - 0.2)
    axes[0].set_ylabel("PPO Sharpe")
    fig.suptitle(
        "그림 7. 보상별 PPO Sharpe · 점 = seed(42·123·2024), 선 = 평균, ★ = 선택 보상",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    savefig(fig, out / "fig7-reward-sharpe.png")

    # 8) 전략별 21거래일 블록 Sharpe(검정 2 표본)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (key, color) in enumerate(zip(STRATEGIES, SERIES)):
        values = blocks[blocks.strategy.eq(key)].sharpe
        jitter = np.linspace(-0.12, 0.12, len(values))
        ax.scatter(i + jitter, values, color=color, s=30, zorder=3, alpha=0.9)
        ax.hlines(values.mean(), i - 0.3, i + 0.3, color=INK, linewidth=2)
        ax.annotate(f"평균 {values.mean():.2f}", (i + 0.32, values.mean()), va="center", color=INK)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(range(len(STRATEGIES)), list(STRATEGIES.values()))
    ax.set_xlim(-0.5, len(STRATEGIES) - 0.1)
    ax.set_ylabel("블록 Sharpe(연환산)")
    ax.set_title(f"그림 8. 21거래일 블록 Sharpe · PPO = {selected} seed 평균 (검정 2 표본)")
    savefig(fig, out / "fig8-block-sharpe.png")


def block_sensitivity(blocks):
    """프로토콜 7절의 민감도: 블록을 요인으로 넣은 확률화 블록 모형과 비모수 검정.

    세 전략이 같은 블록을 공유하므로 블록 효과를 빼면 전략 비교의 잔차가 줄어든다.
    셀(전략 × 블록)마다 관측이 하나라 상호작용은 넣지 않는다(가법 모형).
    Friedman은 같은 블록 설계의 비모수 검정, Kruskal-Wallis는 독립 표본 가정이라 참고로만 본다.
    """
    model = ols("sharpe ~ C(strategy) + C(block_id)", data=blocks).fit()
    table = anova_lm(model, typ=2)
    total = float(((blocks.sharpe - blocks.sharpe.mean()) ** 2).sum())
    effect = {}
    for name, key in (("C(strategy)", "strategy"), ("C(block_id)", "block")):
        row = table.loc[name]
        effect[key] = {
            "df": float(row["df"]),
            "F": float(row["F"]),
            "p": float(row["PR(>F)"]),
            "eta_squared": float(row["sum_sq"]) / total,
        }
    effect["residual_df"] = float(table.loc["Residual", "df"])
    wide = blocks.pivot(index="block_id", columns="strategy", values="sharpe")[list(STRATEGIES)]
    friedman = stats.friedmanchisquare(*(wide[c] for c in wide.columns))
    kruskal = stats.kruskal(*(wide[c] for c in wide.columns))
    return {
        "randomized_block_anova": effect,
        "friedman": {"statistic": float(friedman.statistic), "p": float(friedman.pvalue)},
        "kruskal_wallis_reference": {
            "statistic": float(kruskal.statistic),
            "p": float(kruskal.pvalue),
        },
    }


def power(result, n_total, groups=3, alpha=0.05):
    """관측 효과 크기(η² → Cohen's f)에서의 검정력과 80% 검정력에 필요한 표본 수."""
    eta = float(result.effects.loc[result.effects.effect_id.eq("factor_0"), "eta_squared"].iloc[0])
    f = (eta / (1 - eta)) ** 0.5
    analysis = FTestAnovaPower()
    need = analysis.solve_power(effect_size=f, alpha=alpha, power=0.8, k_groups=groups)
    return {
        "cohens_f": f,
        "observed_power": float(
            analysis.power(effect_size=f, nobs=n_total, alpha=alpha, k_groups=groups)
        ),
        "n_total_for_80pct": float(need),
        "n_per_group_for_80pct": float(need / groups),
    }


def effects(result):
    frame = result.effects.copy()
    return json.loads(frame.to_json(orient="records"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = load_runs(args.runs)
    if not all(run["metrics"].loc["ppo", "complete"] for run in runs.values()):
        raise ValueError("every run must complete the Test period")
    if not baselines_identical(runs):
        raise ValueError("MVO and equal weight must be identical across runs")
    table = run_table(runs)

    # 검정 1: 보상 One-way(표본 = 보상·seed별 Test Sharpe)
    samples1 = reward_samples(
        {(run["reward"], int(run["seed"]), WINDOW): run["returns"]["ppo"] for run in runs.values()}
    )
    test1 = reward_anova(samples1, "sharpe")

    # 보상 선택: Validation Sharpe의 seed 평균(Test는 쓰지 않는다)
    validation = table.groupby("reward").validation_sharpe.mean()
    selected = str(validation.idxmax())

    # 검정 2: 전략 One-way(21거래일 블록, PPO = 선택 보상 seed 평균 수익률)
    chosen = [run for run in runs.values() if run["reward"] == selected]
    ppo = average_seed_returns(pd.DataFrame({run["seed"]: run["returns"]["ppo"] for run in chosen}))
    first = chosen[0]["returns"]
    first_metrics = chosen[0]["metrics"]
    frame = pd.DataFrame({"ppo": ppo, "mvo": first["mvo"], "equal_weight": first["equal_weight"]})
    blocks = block_samples({WINDOW: frame}, block_size=21)
    test2 = strategy_anova(blocks, "sharpe")

    anova_dir = args.output / "anova"
    for name, result in (("test1-reward", test1), ("test2-strategy", test2)):
        target = anova_dir / name
        if target.exists():
            import shutil

            shutil.rmtree(target)
        save_anova(result, target)
    figures(args.output / "figures", table, blocks, selected)

    summary = {
        "design": {
            "window": WINDOW,
            "rewards": list(REWARDS),
            "seeds": sorted({int(s) for s in table.seed}),
            "protocol_deviation": "그룹당 n=3(seed 3 × 윈도우 1). 프로토콜 기준은 10(seed 5 × 윈도우 2).",
        },
        "runs": json.loads(table.to_json(orient="records")),
        "reward_means": {
            reward: {
                f"{column}_{stat}": round(float(value), 4) for (column, stat), value in row.items()
            }
            for reward, row in table.groupby("reward")[
                ["validation_sharpe", "test_sharpe", "test_cumulative_return", "test_mdd"]
            ]
            .agg(["mean", "std"])
            .iterrows()
        },
        "selection": {
            "rule": "보상별 seed 평균 Validation Sharpe 최대",
            "validation_mean": validation.round(4).to_dict(),
            "selected_reward": selected,
        },
        "test1_reward": {
            "samples": json.loads(samples1.to_json(orient="records")),
            "effects": effects(test1),
            "diagnostics": json.loads(test1.diagnostics.to_json(orient="records")),
            "tukey_rows": len(test1.tukey),
            "power": power(test1, len(samples1)),
        },
        "test2_strategy": {
            "blocks": int(blocks.block_id.nunique()),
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
        "selected_vs_baselines": {
            "ppo_seed_mean_sharpe": float(table[table.reward.eq(selected)].test_sharpe.mean()),
            "ppo_seed_mean_cumulative_return": float(
                table[table.reward.eq(selected)].test_cumulative_return.mean()
            ),
            "runs_above_equal_weight_sharpe": int(
                (table.test_sharpe > first_metrics.loc["equal_weight", "sharpe"]).sum()
            ),
            "runs_above_equal_weight_cumulative": int(
                (
                    table.test_cumulative_return
                    > first_metrics.loc["equal_weight", "cumulative_return"]
                ).sum()
            ),
            "equal_weight": first_metrics.loc["equal_weight", ["sharpe", "cumulative_return"]]
            .astype(float)
            .to_dict(),
            "mvo": first_metrics.loc["mvo", ["sharpe", "cumulative_return"]]
            .astype(float)
            .to_dict(),
        },
        "test3_strategy_regime": {
            "feasible": False,
            "reason": (
                "국면은 벤치마크 60거래일 복리수익률로 정한다(8절). "
                "대응 벤치마크가 없어(benchmark.status=not_evaluated) 수행하지 않았다."
            ),
        },
    }
    path = args.output / "w2-sweep-summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
