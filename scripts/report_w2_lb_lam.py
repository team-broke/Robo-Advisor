"""관측 기간(N)과 MDD 페널티 λ 실험(#182)의 보고서용 그림과 요약 수치.

입력은 학습 PC에서 가져온 실행별 집계 지표(``docs/report/lb-lam/results.json``)뿐이다.

    PYTHONPATH=. python scripts/report_w2_lb_lam.py --results docs/report/lb-lam/results.json \\
        --output docs/report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.report_w2 import INK, INK_2, SERIES, savefig, style  # noqa: E402

LOOKBACKS = ("lb20", "lb40", "lb60")
LAMBDAS = ("lam05", "lam10", "lam20", "lam50")


def table(results):
    rows = []
    for run_id, item in results.items():
        rows.append(
            {
                "run_id": run_id,
                "group": item["group"],
                "seed": item["seed"],
                "lookback": item["lookback"],
                "lambda": item["lambda"],
                "val_sharpe": item["validation"]["sharpe"],
                "val_cum": item["validation"]["cumulative_return"],
                "val_mdd": item["validation"]["mdd"],
                "test_sharpe": item["test"]["sharpe"],
                "test_cum": item["test"]["cumulative_return"],
                "test_mdd": item["test"]["mdd"],
                "ew_sharpe": item["test_equal_weight"]["sharpe"],
                "ew_cum": item["test_equal_weight"]["cumulative_return"],
                "ew_mdd": item["test_equal_weight"]["mdd"],
            }
        )
    return pd.DataFrame(rows)


def lookback_figure(frame, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, column, title in (
        (axes[0], "val_sharpe", "Validation 2024 (선택 기준) · y축 확대"),
        (axes[1], "test_sharpe", "Test 2025 · y축 확대"),
    ):
        for i, (group, color) in enumerate(zip(LOOKBACKS, SERIES)):
            values = frame[frame.group.eq(group)][column]
            ax.scatter([i] * len(values), values, color=color, s=46, zorder=3)
            ax.hlines(values.mean(), i - 0.25, i + 0.25, color=INK, linewidth=2)
            ax.annotate(f"{values.mean():.3f}", (i + 0.28, values.mean()), va="center", color=INK)
        ax.set_xticks(range(len(LOOKBACKS)), ["N = 20일 ★", "N = 40일", "N = 60일"])
        ax.set_title(title, fontsize=11)
        ax.set_xlim(-0.5, len(LOOKBACKS) - 0.2)
    axes[0].set_ylabel("PPO Sharpe (return 보상)")
    fig.suptitle(
        "그림 10. 관측 기간 N별 PPO Sharpe · 점 = seed(42·123·2024), 선 = 평균, ★ = 선택",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    savefig(fig, path)


def lambda_figure(frame, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    labels = {"lam05": "0.5", "lam10": "1.0", "lam20": "2.0", "lam50": "5.0"}
    for ax, prefix, title in (
        (axes[0], "val", "Validation 2024"),
        (axes[1], "test", "Test 2025"),
    ):
        means = frame.groupby("group")[[f"{prefix}_mdd", f"{prefix}_cum"]].mean().loc[list(LAMBDAS)]
        ax.plot(
            means[f"{prefix}_mdd"] * 100,
            means[f"{prefix}_cum"] * 100,
            color=INK_2,
            linewidth=1,
            zorder=1,
        )
        for (group, row), color in zip(means.iterrows(), SERIES):
            ax.scatter(
                row[f"{prefix}_mdd"] * 100, row[f"{prefix}_cum"] * 100, color=color, s=60, zorder=3
            )
            # 0.5는 다른 점들과 겹치지 않게 왼쪽 아래에 둔다.
            dx, dy, ha = (-8, -12, "right") if group == "lam05" else (6, 4, "left")
            ax.annotate(
                f"λ={labels[group]}",
                (row[f"{prefix}_mdd"] * 100, row[f"{prefix}_cum"] * 100),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                color=INK,
                fontsize=9,
            )
        if prefix == "test":
            ew = frame.iloc[0]
            ax.scatter(ew.ew_mdd * 100, ew.ew_cum * 100, marker="s", color=INK_2, s=50, zorder=3)
            ax.annotate(
                "동일가중",
                (ew.ew_mdd * 100, ew.ew_cum * 100),
                xytext=(6, -10),
                textcoords="offset points",
                color=INK_2,
                fontsize=9,
            )
        ax.set_title(f"{title} · seed 평균", fontsize=11)
        ax.set_xlabel("MDD(%)")
        ax.margins(x=0.25, y=0.15)
    axes[0].set_ylabel("누적 수익률(%)")
    fig.suptitle(
        "그림 11. MDD 페널티 λ에 따른 수익률-MDD (mdd_penalty 보상, 축 확대)",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    savefig(fig, path)


def summary(frame):
    columns = ["val_sharpe", "val_cum", "val_mdd", "test_sharpe", "test_cum", "test_mdd"]
    means = frame.groupby("group")[columns].mean()
    stds = frame.groupby("group")[["val_sharpe", "test_sharpe"]].std()
    return {
        group: {
            **{f"{k}_mean": round(float(means.at[group, k]), 4) for k in columns},
            **{
                f"{k}_std": round(float(stds.at[group, k]), 4)
                for k in ("val_sharpe", "test_sharpe")
            },
        }
        for group in [*LOOKBACKS, *LAMBDAS]
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    style()
    frame = table(json.loads(args.results.read_text(encoding="utf-8")))
    figures = args.output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    lookback_figure(frame, figures / "fig10-lookback.png")
    lambda_figure(frame, figures / "fig11-lambda-tradeoff.png")
    path = args.output / "lb-lam" / "summary.json"
    path.write_text(
        json.dumps(summary(frame), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(path)


if __name__ == "__main__":
    main()
