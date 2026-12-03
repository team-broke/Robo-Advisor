"""서비스 모델(상대 추세 PPO, #223)의 지표·ANOVA·학습 곡선·SHAP 그림을 한 번에 만든다.

이전 12자산 PPO의 2018 확장 실험(``report_2018_anova.py``)과 같은 검정 설계를 새 모델에 적용한다.

- 12개 성과지표: 워크포워드 4개 창과 2026 보류 구간. PPO는 서비스 모델(창별 선택 seed)과 seed 평균
- 검정 1: 학습 일정 3종(256–1,024 / 1만 간격 격자 / 단일 10만) × seed 3개 × 창 4개 Test Sharpe
- 검정 2: PPO·MVO·동일가중 21거래일 블록 Sharpe(5개 창). PPO는 단일 10만 일정의 seed 평균
- 검정 3: 전략 × 국면(직전 60거래일 시장 복리수익률 ±5%)
- 학습 곡선: 1만 간격 격자 실행의 seed별 Validation 점수(창마다 직전 1년)
- SHAP: 서빙 묶음의 기여도로 특성 그룹 요약과 최근 결정 Force 그림

원천 가격·체결 테이프·일별 수익률은 출력하지 않고 집계 지표·블록 Sharpe·그림만 쓴다.

    python -m scripts.report_trend_metrics --regime ~/ra-regime-20261203 \\
        --benchmark ~/w2long-inputs/benchmark-returns.csv --bundle <서빙 묶음> \\
        --freeze <2026-freeze.json> --preflight ~/w2-mix-196/2025-replay/preflight.json \\
        --sources <2026-sources> --indexes ~/w2long-inputs/raw --output docs/report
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
from scripts.report_2018_anova import block_sensitivity  # noqa: E402
from scripts.report_w2 import INK, INK_2, SERIES, savefig, style  # noqa: E402
from scripts.report_w2_anova import effects, power  # noqa: E402

FOLDS = {
    "2018-2019": "2018–19",
    "2020-2021": "2020–21",
    "2022-2023": "2022–23",
    "2025-replay": "2025",
}
SCHEDULES = {
    "run-trend-01": "256–1,024",
    "run-trend-100k": "1만 격자",
    "run-trend-final100k": "단일 10만",
}
SERVICE_RUN = "run-trend-final100k"
SEEDS = (42, 123, 2024)
PROTOCOL_SEEDS = (42, 43, 44, 45, 46)
STRATEGIES = {"ppo": "PPO", "mvo": "MVO", "equal_weight": "동일가중"}


def finite(value):
    value = float(value)
    return None if not np.isfinite(value) else value


def twelve(returns, benchmark):
    return {
        key: finite(value)
        for key, value in calculate_metrics(returns, benchmark.reindex(returns.index)).items()
    }


def split_flat_blocks(frames, block_size=21):
    """수익률 변동이 0인 블록(예: Safe-Guard로 현금 보유)은 Sharpe가 정의되지 않는다.

    그 블록을 세 전략 모두에서 빼되 나머지 블록의 경계가 유지되도록 창을 나눈다.
    """
    out, dropped = {}, []
    for window, frame in frames.items():
        count = len(frame) // block_size
        flat = [
            b
            for b in range(count)
            if (frame.iloc[b * block_size : (b + 1) * block_size].std(ddof=0) == 0).any()
        ]
        if not flat:
            out[window] = frame
            continue
        dropped += [f"{window} 블록 {b}" for b in flat]
        start, part = 0, 1
        for b in flat + [count]:
            piece = frame.iloc[start * block_size : b * block_size]
            if len(piece) >= block_size:
                out[f"{window} ({part})"] = piece
                part += 1
            start = b + 1
    return out, dropped


def holdout_daily(args):
    """2026 보류 구간의 MVO·동일가중·시장 일별 수익률(평가와 같은 입력·체결 규칙)."""
    from robo_advisor.rl.market_execution_input import read_execution
    from robo_advisor.rl.training import TrainingDataset
    from scripts.evaluate_frozen_2026 import SEOUL, extend_tape, new_env
    from scripts.run_walk_forward_mix import _authorized, replay
    from scripts.run_walk_forward_recovery import recovery_signals

    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    start = pd.Timestamp(freeze["test_start_inclusive_seoul"], tz=SEOUL)
    end = pd.Timestamp(freeze["test_end_exclusive_seoul"], tz=SEOUL)
    cfg, _, _, _ = _authorized("2025-replay", args.preflight)
    pinned = args.preflight.parent / "native" / "market_execution.json"
    tape, market = extend_tape(pinned, args.sources, args.indexes, freeze, start.date(), end.date())
    execution = read_execution(tape, tuple(tape["asset_order"]))
    dataset = TrainingDataset(*execution.frames(), (), {}, execution)
    signals = recovery_signals(execution, trend_modes=True)
    out = {}
    for name in ("mvo", "equal"):
        env = new_env(dataset, cfg, (start, end), signals, safeguard=False)
        try:
            ledger, _, _ = replay(env, lambda _, name=name: name)
        finally:
            env.close()
        out[name] = ledger["return"]
    frame = pd.DataFrame(out)
    frame["market"] = market.reindex(frame.index)
    return frame, market


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("regime", "benchmark", "bundle", "freeze", "preflight", "sources", "indexes"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    regime_root = args.regime

    benchmark = pd.read_csv(args.benchmark, index_col=0, parse_dates=True)["return"]
    benchmark.index = pd.DatetimeIndex(benchmark.index).tz_convert("UTC")

    daily = {
        run: {fold: pd.read_parquet(regime_root / run / fold / "daily.parquet") for fold in FOLDS}
        for run in SCHEDULES
    }
    summaries = {
        fold: json.loads((regime_root / SERVICE_RUN / fold / "summary.json").read_text())
        for fold in FOLDS
    }

    # 2026: seed 42–46 보류 평가와 같은 기간의 비교 전략
    seed_dir = regime_root / "seed5"
    holdout_ppo = pd.DataFrame(
        {
            seed: pd.read_parquet(seed_dir / f"holdout-s{seed}" / "private-daily.parquet")["ppo"]
            for seed in PROTOCOL_SEEDS
        }
    )
    others, market_2026 = holdout_daily(args)
    if not others.index.equals(holdout_ppo.index):
        raise ValueError("2026 comparison dates differ from the PPO holdout")
    market_all = pd.concat([benchmark, market_2026]).sort_index()
    market_all = market_all[~market_all.index.duplicated(keep="first")]

    # 1) 12개 지표
    metrics = {}
    for fold, label in FOLDS.items():
        frame = daily[SERVICE_RUN][fold]
        selected = int(summaries[fold]["selected_seed"])
        seed_rows = [twelve(frame[f"ppo_{seed}"], market_all) for seed in SEEDS]
        metrics[label] = {
            "service_seed": selected,
            "ppo_service": twelve(frame["ppo"], market_all),
            "ppo_seed_mean": {
                key: finite(np.nanmean([row[key] for row in seed_rows if row[key] is not None]))
                for key in seed_rows[0]
            },
            "mvo": twelve(frame["mvo"], market_all),
            "equal_weight": twelve(frame["equal"], market_all),
            "market": twelve(frame["market"], market_all),
            "transitions": int(len(frame)),
        }
    seed_rows = [twelve(holdout_ppo[seed], market_all) for seed in PROTOCOL_SEEDS]
    metrics["2026 보류"] = {
        "service_seed": 42,
        "ppo_service": twelve(holdout_ppo[42], market_all),
        "ppo_seed_mean": {
            key: finite(np.nanmean([row[key] for row in seed_rows if row[key] is not None]))
            for key in seed_rows[0]
        },
        "mvo": twelve(others["mvo"], market_all),
        "equal_weight": twelve(others["equal"], market_all),
        "market": twelve(others["market"], market_all),
        "transitions": int(len(others)),
    }

    # 2) 검정 1: 학습 일정 × seed × 창
    samples1 = reward_samples(
        {
            (SCHEDULES[run], seed, FOLDS[fold]): daily[run][fold][f"ppo_{seed}"]
            for run in SCHEDULES
            for fold in FOLDS
            for seed in SEEDS
        }
    )
    test1 = reward_anova(samples1, "sharpe")

    # 3) 검정 2: 전략 블록 Sharpe (서비스 일정 seed 평균)
    frames = {}
    for fold, label in FOLDS.items():
        frame = daily[SERVICE_RUN][fold]
        frames[label] = pd.DataFrame(
            {
                "ppo": average_seed_returns(frame[[f"ppo_{s}" for s in SEEDS]]),
                "mvo": frame["mvo"],
                "equal_weight": frame["equal"],
            }
        )
    frames["2026 보류"] = pd.DataFrame(
        {
            "ppo": average_seed_returns(holdout_ppo),
            "mvo": others["mvo"],
            "equal_weight": others["equal"],
        }
    )
    frames, dropped_blocks = split_flat_blocks(frames)
    blocks = block_samples(frames, block_size=21)
    test2 = strategy_anova(blocks, "sharpe")
    sensitivity = block_sensitivity(blocks)

    # 4) 검정 3: 전략 × 국면
    regime = regime_block_samples(blocks, {label: market_all for label in frames})
    test3 = strategy_regime_anova(regime.samples, "sharpe") if regime.feasible else None

    out_dir = args.output / "anova-trend"
    for name, result in (
        ("test1-schedule", test1),
        ("test2-strategy", test2),
        ("test3-strategy-regime", test3),
    ):
        if result is None:
            continue
        target = out_dir / name
        if target.exists():
            shutil.rmtree(target)
        save_anova(result, target)

    dashboard_anova(out_dir, test3 is not None, regime)

    # 5) 학습 곡선(1만 간격 격자 실행의 Validation 점수)
    curves = {}
    for fold, label in FOLDS.items():
        summary = json.loads((regime_root / "run-trend-100k" / fold / "summary.json").read_text())
        curves[label] = {
            str(seed): [
                {"steps": int(item["steps"]), "score": finite(item["score"])}
                for item in fit["history"]
            ]
            for seed, fit in summary["selection_ppo"].items()
        }

    # 6) 그림
    figures(args.output / "figures", samples1, blocks, regime.samples, curves, args.bundle)

    labels = (
        regime.samples.drop_duplicates(["window", "block_id"])
        .groupby(["window", "regime"])
        .size()
        .unstack(fill_value=0)
    )
    result = {
        "design": {
            "model": "상대 추세 PPO(월간 6개 모드 선택), 서비스 모델은 단일 10만 스텝 seed 42",
            "windows": list(FOLDS.values()) + ["2026 보류"],
            "schedules": list(SCHEDULES.values()),
            "seeds_walk_forward": list(SEEDS),
            "seeds_2026": list(PROTOCOL_SEEDS),
            "market": "KOSPI·S&P 500(KRW) 50:50 가격지수, 거래비용 없음",
            "regime_rule": "블록 직전 60거래일 시장 복리수익률 ±5%",
        },
        "metrics_12": metrics,
        "test1_schedule": {
            "factor": "학습 일정",
            "samples": json.loads(samples1.to_json(orient="records")),
            "effects": effects(test1),
            "power": power(test1, len(samples1)),
        },
        "test2_strategy": {
            "blocks": int(blocks.drop_duplicates(["window", "block_id"]).shape[0]),
            "dropped_zero_variance_blocks": dropped_blocks,
            "block_means": blocks.groupby("strategy").sharpe.mean().round(4).to_dict(),
            "effects": effects(test2),
            "power": power(test2, len(blocks)),
            "sensitivity": sensitivity,
        },
        "test3_strategy_regime": {
            "feasible": bool(regime.feasible),
            "regime_blocks": json.loads(labels.to_json(orient="index")),
            "insufficient_cells": [list(cell) for cell in regime.insufficient_cells],
            "effects": effects(test3) if test3 is not None else None,
        },
        "learning_curves": curves,
    }
    target = args.output / "w2-relative-trend-metrics.json"
    target.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, default=finite) + "\n",
        encoding="utf-8",
    )
    print("TREND_METRICS_DONE", target)


def dashboard_anova(out_dir, with_test3, regime):
    """서빙 묶음의 ANOVA 섹션(anova.json + 그림). derived_serving._anova_section과 같은 형식이다."""
    target = out_dir / "dashboard"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    down = int((regime.samples.drop_duplicates(["window", "block_id"]).regime == "down").sum())
    data = {
        "results": [],
        "diagnostics": [],
        "tukey": [],
        "metric": "sharpe",
        "alpha": 0.05,
        "note": (
            "서비스 모델(상대 추세 PPO) 기준입니다. 검정 1은 학습 일정 3종 × seed 3개 × 창 4개, "
            "검정 2·3은 2018–19·2020–21·2022–23·2025·2026 보류 구간의 21거래일 블록이며 "
            f"검정 3의 하락 국면은 {down}블록입니다."
        ),
    }
    tests = [(1, "test1-schedule", "학습 일정별 Sharpe", "box_factor_0.png")]
    tests.append((2, "test2-strategy", "전략별 블록 Sharpe", "box_factor_0.png"))
    if with_test3:
        tests.append((3, "test3-strategy-regime", "전략 × 국면 블록 Sharpe", "box_interaction.png"))
    plots = {}
    for test, folder, title, plot in tests:
        source = out_dir / folder
        for key in ("results", "diagnostics", "tukey"):
            frame = pd.read_csv(source / f"{key}.csv")
            if key == "results":
                frame = frame.loc[frame["effect_id"] != "residual"]
                frame["effect"] = frame["effect"].replace({"reward": "schedule"})
            if key == "tukey" and "effect" in frame:
                frame["effect"] = frame["effect"].replace({"reward": "schedule"})
            frame.insert(0, "test_id", str(test))
            data[key].extend(frame.astype(object).where(frame.notna(), None).to_dict("records"))
        name = f"anova-test-{test}.png"
        shutil.copyfile(source / "plots" / plot, target / name)
        plots[f"anova-test-{test}"] = {"path": name, "title": title, "role": "summary"}
    (target / "anova.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (target / "plots.json").write_text(
        json.dumps(plots, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def figures(out, samples1, blocks, regimes, curves, bundle):
    style()
    out.mkdir(parents=True, exist_ok=True)
    schedules = list(SCHEDULES.values())
    windows = list(FOLDS.values())

    # 검정 1: 창·학습 일정별 seed Test Sharpe
    fig, axes = plt.subplots(1, len(windows), figsize=(4.2 * len(windows), 4.2), sharey=True)
    for ax, window in zip(axes, windows):
        for i, (schedule, color) in enumerate(zip(schedules, SERIES)):
            values = samples1[samples1.window.eq(window) & samples1.reward.eq(schedule)].sharpe
            ax.scatter([i] * len(values), values, color=color, s=46, zorder=3)
            ax.hlines(values.mean(), i - 0.25, i + 0.25, color=INK, linewidth=2)
            ax.annotate(f"{values.mean():.2f}", (i + 0.28, values.mean()), va="center", color=INK)
        ax.set_xticks(range(len(schedules)), schedules)
        ax.set_xlim(-0.5, len(schedules) - 0.2)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_title(window, fontsize=11)
    axes[0].set_ylabel("PPO Test Sharpe")
    fig.suptitle(
        "상대 추세 PPO의 학습 일정별 Test Sharpe · 점 = seed, 선 = 평균 (검정 1 표본)",
        x=0.02,
        ha="left",
        fontsize=12,
        fontweight="bold",
        color=INK,
    )
    savefig(fig, out / "trend-test1-schedule.png")

    # 검정 2: 전략별 블록 Sharpe
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (key, color) in enumerate(zip(STRATEGIES, SERIES)):
        values = blocks[blocks.strategy.eq(key)].sharpe
        jitter = np.linspace(-0.12, 0.12, len(values))
        ax.scatter(i + jitter, values, color=color, s=22, zorder=3, alpha=0.9)
        ax.hlines(values.mean(), i - 0.3, i + 0.3, color=INK, linewidth=2)
        ax.annotate(f"평균 {values.mean():.2f}", (i + 0.32, values.mean()), va="center", color=INK)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(range(len(STRATEGIES)), list(STRATEGIES.values()))
    ax.set_xlim(-0.5, len(STRATEGIES) - 0.1)
    ax.set_ylabel("블록 Sharpe(연환산)")
    ax.set_title("상대 추세 PPO · 5개 창 21거래일 블록 Sharpe (검정 2 표본)")
    savefig(fig, out / "trend-test2-block-sharpe.png")

    # 검정 3: 국면 × 전략 평균
    cells = regimes.groupby(["regime", "strategy"]).sharpe.agg(["mean", "count"])
    order = [r for r in ("up", "sideways", "down") if r in cells.index.get_level_values(0)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.26
    for j, (key, color) in enumerate(zip(STRATEGIES, SERIES)):
        means = [cells.loc[(r, key), "mean"] for r in order]
        xs = np.arange(len(order)) + (j - 1) * width
        ax.bar(xs, means, width - 0.02, color=color, label=STRATEGIES[key])
    names = {"up": "상승", "sideways": "횡보", "down": "하락"}
    counts = {r: int(cells.loc[(r, "ppo"), "count"]) for r in order}
    ax.set_xticks(range(len(order)), [f"{names[r]} (블록 {counts[r]})" for r in order])
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_ylabel("블록 Sharpe 평균")
    ax.legend(frameon=False, ncol=3)
    ax.set_title("상대 추세 PPO · 시장 국면별 전략 블록 Sharpe 평균 (검정 3 표본)")
    savefig(fig, out / "trend-test3-regime.png")

    # 학습 곡선
    fig, axes = plt.subplots(1, len(windows), figsize=(4.2 * len(windows), 3.8), sharey=True)
    for ax, window in zip(axes, windows):
        for (seed, points), color in zip(curves[window].items(), SERIES):
            ax.plot(
                [p["steps"] / 1000 for p in points],
                [p["score"] for p in points],
                marker="o",
                markersize=3,
                color=color,
                label=f"seed {seed}",
            )
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_title(window, fontsize=11)
        ax.set_xlabel("학습 스텝(천)")
    axes[0].set_ylabel("Validation 점수")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "상대 추세 PPO 학습 곡선 · 1만 스텝마다 창별 Validation 평가",
        x=0.02,
        ha="left",
        fontsize=12,
        fontweight="bold",
        color=INK,
    )
    savefig(fig, out / "trend-learning-curves.png")

    # SHAP: 특성 그룹 요약과 최근 결정 Force
    manifest = json.loads((bundle / "explanations" / "manifest.json").read_text())
    groups = pd.Series(manifest["feature_groups"], index=manifest["feature_names"])
    total = None
    for output in manifest["outputs"]:
        frame = pd.read_csv(bundle / "explanations" / f"contributions__{output}.csv")
        values = frame.drop(columns="timestamp").abs()
        total = values if total is None else total + values
    share = total.mean().groupby(groups).sum()
    share = (share / share.sum() * 100).sort_values()
    names = {
        "trend": "추세",
        "relative_trend": "상대추세",
        "risk": "위험(변동성·낙폭)",
        "state": "상태",
        "weights": "현재 비중",
        "fx": "환율",
    }
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh([names.get(k, k) for k in share.index], share.values, color=SERIES[0])
    for y, v in enumerate(share.values):
        ax.annotate(f"{v:.1f}%", (v + 0.5, y), va="center", color=INK)
    ax.set_xlabel("평균 |SHAP| 비중(%)")
    ax.set_title("서비스 모델 SHAP · 특성 그룹별 기여 (2026 결정 11개 × 출력 12개)")
    savefig(fig, out / "trend-shap-summary.png")

    shap = json.loads((bundle / "dashboard" / "shap.json").read_text())["data"]
    force = pd.Series({item["feature"]: item["contribution"] for item in shap["force"]})
    force = force.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [SERIES[0] if v >= 0 else SERIES[2] for v in force.values]
    ax.barh(force.index, force.values, color=colors)
    ax.axvline(0, color=INK_2, linewidth=0.8)
    ax.set_xlabel("목표 비중 기여")
    ax.set_title(
        f"서비스 모델 SHAP Force · {shap['output']} · 기준 {shap['base_value']:.3f} "
        f"→ 예측 {shap['prediction']:.3f}"
    )
    savefig(fig, out / "trend-shap-force.png")


if __name__ == "__main__":
    main()
