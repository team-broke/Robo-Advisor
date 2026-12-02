"""학습 예산 시험(#169, 100만 스텝)의 학습 곡선과 Validation Sharpe를 한 그림으로 그린다.

입력은 학습 PC에서 가져온 학습 지표(``docs/report/w2-budget-trial.json``)뿐이다.

    PYTHONPATH=. python scripts/report_w2_budget.py --trial docs/report/w2-budget-trial.json \\
        --output docs/report/figures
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    trial = json.loads(args.trial.read_text(encoding="utf-8"))
    curve = pd.DataFrame(trial["training_curve"])
    validation = pd.DataFrame(trial["validation_history"])
    best = trial["validation_best"]
    style()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    top.plot(curve.timesteps / 1e3, curve.reward_smoothed, color=SERIES[0], linewidth=1.6)
    top.set_ylabel("학습 구간\n에피소드 보상")
    top.set_title(
        "그림 9. 학습 예산 시험(100만 스텝) · 학습 보상은 오르고 Validation Sharpe는 떨어진다"
    )
    bottom.plot(
        validation.timesteps / 1e3,
        validation.score,
        color=SERIES[1],
        linewidth=2,
        marker="o",
        markersize=3,
    )
    bottom.axhline(0, color=INK_2, linewidth=0.8)
    for ax in (top, bottom):
        ax.axvline(100, color=INK_2, linewidth=0.8, linestyle="--")
    bottom.annotate(
        "기존 예산(10만)",
        (100, validation.score.min()),
        xytext=(4, 0),
        textcoords="offset points",
        color=INK_2,
        fontsize=9,
    )
    bottom.annotate(
        f"선택 {best['timesteps'] // 1000}k · {best['score']:.2f}",
        (best["timesteps"] / 1e3, best["score"]),
        xytext=(6, 8),
        textcoords="offset points",
        color=INK,
        fontsize=9,
    )
    bottom.set_ylim(top=validation.score.max() + 0.2)
    last = validation.iloc[-1]
    bottom.annotate(
        f"{last.score:.2f}",
        (last.timesteps / 1e3, last.score),
        xytext=(-6, 10),
        textcoords="offset points",
        ha="right",
        color=INK,
        fontsize=9,
    )
    bottom.set_ylabel("Validation 2024\nSharpe")
    bottom.set_xlabel("학습 스텝(천)")
    path = args.output / "fig9-budget-trial.png"
    savefig(fig, path)
    print(path)


if __name__ == "__main__":
    main()
