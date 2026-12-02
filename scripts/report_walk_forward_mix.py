"""Render a matched comparison and paired moving-block Sharpe uncertainty."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from robo_advisor.backtest.metrics import calculate_metrics
from scripts.prepare_walk_forward_mix import PROTOCOL, SEEDS, WINDOWS

BLOCKS = (21, 10, 42)
DRAWS = 10000
STRATEGIES = ("mvo", "fixed", "ppo")
LABELS = {"mvo": "MVO", "fixed": "고정 혼합", "ppo": "PPO 혼합"}


def _sharpe(values, axis):
    return np.sqrt(252) * values.mean(axis=axis) / values.std(axis=axis, ddof=1)


def paired_intervals(folds, block, *, draws=DRAWS, seed=196):
    """Resample dates jointly across strategies and keep blocks within each fold."""
    values = [fold[list(STRATEGIES)].to_numpy(dtype=float) for fold in folds]
    if not values or any(len(fold) < block or not np.isfinite(fold).all() for fold in values):
        raise ValueError("every paired fold must contain finite returns and at least one block")
    observed = _sharpe(np.concatenate(values), axis=0)
    rng = np.random.default_rng(seed)
    distribution = []
    for offset in range(0, draws, 250):
        batch = min(250, draws - offset)
        samples = []
        for fold in values:
            n = len(fold)
            starts = rng.integers(0, n - block + 1, size=(batch, (n + block - 1) // block))
            indices = (starts[:, :, None] + np.arange(block)).reshape(batch, -1)[:, :n]
            samples.append(fold[indices])
        sharpe = _sharpe(np.concatenate(samples, axis=1), axis=1)
        distribution.extend(sharpe[:, [2]] - sharpe[:, :2])
    if not np.isfinite(distribution).all():
        raise ValueError("bootstrap includes undefined Sharpe")
    low, high = np.quantile(distribution, (0.025, 0.975), axis=0)
    return [(observed[2] - observed[i], low[i], high[i]) for i in range(2)]


def _read(root, name):
    folder = root / name
    summary = json.loads((folder / "summary.json").read_bytes())
    daily = pd.read_parquet(folder / "daily.parquet").xs("return", axis=1, level=1)
    expected = [*STRATEGIES, *(f"ppo_seed{seed}" for seed in SEEDS)]
    if (
        summary["protocol"] != PROTOCOL
        or summary["fold"] != name
        or summary["role"] != ("replay" if name == "2025-replay" else "walk_forward")
        or len(daily) != summary["test_transitions"]
        or list(daily.columns) != expected
        or not daily.index.is_unique
        or not daily.index.is_monotonic_increasing
        or not np.isfinite(daily.to_numpy()).all()
    ):
        raise ValueError(f"{name} is not a complete matched comparison")
    return summary, daily


def _row(scope, strategy, data):
    return (
        f"| {scope} | {strategy} | {data['sharpe']:.3f} | "
        f"{data['cumulative_return']:.2%} | {data['mdd']:.2%} | {data['volatility']:.2%} |"
    )


def _metric_rows(scope, daily):
    return [
        _row(scope, LABELS[strategy], calculate_metrics(daily[strategy])) for strategy in STRATEGIES
    ]


def _interval_rows(scope, folds, block):
    rows = []
    for name, (point, low, high) in zip(("MVO", "고정 혼합"), paired_intervals(folds, block)):
        rows.append(f"| {scope} | {name} | {block} | {point:+.3f} | [{low:+.3f}, {high:+.3f}] |")
    return rows


def report(root):
    results = {name: _read(root, name) for name in WINDOWS}
    primary = [daily for summary, daily in results.values() if summary["role"] == "walk_forward"]
    combined = pd.concat(primary)
    if not combined.index.is_unique or not combined.index.is_monotonic_increasing:
        raise ValueError("primary test folds must be disjoint and chronological")
    primary_intervals = paired_intervals(primary, BLOCKS[0])
    passes = all(point > 0 and low > 0 for point, low, _ in primary_intervals)
    lines = [
        "# 11종 월간 MVO·고정 혼합·PPO 순차 비교",
        "",
        (
            "**판정** 21거래일 블록 기준으로 두 대조군 대비 PPO의 추가 효과를 확인했다."
            if passes
            else "**판정** 21거래일 블록 기준으로 두 대조군 대비 PPO의 추가 효과를 확인하지 못했다."
        ),
        "",
        "## 구간별 비용 차감 성과",
        "",
        "| 평가 구간 | 전략 | Sharpe | 누적수익률 | MDD | 변동성 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, (summary, daily) in results.items():
        scope = "2025 재평가" if summary["role"] == "replay" else name
        lines.extend(_metric_rows(scope, daily))
    lines.extend(_metric_rows("2018–2023 연결", combined))
    lines.extend(
        [
            "",
            "구간마다 초기 NAV를 1로 다시 시작했다. 연결 수익률은 이 독립 구간의 일별 성과를 연결한 "
            "설명 통계다. 전략마다 같은 평가 날짜와 양 시장 체결 규칙을 썼다.",
            "",
            "## 선택 규칙과 PPO 행동",
            "",
            "| 평가 구간 | 검증 Sharpe MVO 100% | MVO 90% | MVO 75% | 고정 선택 | "
            "PPO 선택 스텝 (42/123/2024) | PPO 평가 평균 MVO 비중 |",
            "|---|---:|---:|---:|---:|---|---:|",
        ]
    )
    for name, (summary, daily) in results.items():
        scores = " | ".join(f"{row['sharpe']:.3f}" for row in summary["fixed_validation"])
        steps = " / ".join(f"{row['best']['steps']:,}" for row in summary["ppo_validation"])
        lines.append(
            f"| {name} | {scores} | {summary['selected_fixed']['mvo_share']:.0%} | "
            f"{steps} | {summary['test']['ppo']['mean_mvo_share']:.1%} |"
        )
    lines.extend(
        [
            "",
            "| 평가 구간 | 수익 구간 | PPO seed 42 Sharpe | seed 123 | seed 2024 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, (summary, daily) in results.items():
        scores = " | ".join(f"{summary['test'][f'ppo_seed{s}']['sharpe']:.3f}" for s in SEEDS)
        lines.append(f"| {name} | {len(daily)} | {scores} |")
    lines.extend(
        [
            "",
            "## PPO Sharpe 차이의 95% 신뢰구간",
            "",
            "| 평가 구간 | 대조군 | 블록 거래일 | PPO − 대조군 | 95% 구간 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for block in BLOCKS:
        lines.extend(_interval_rows("2018–2023 연결", primary, block))
    for name, (summary, daily) in results.items():
        lines.extend(_interval_rows(name, [daily], BLOCKS[0]))
    lines.extend(
        [
            "",
            "같은 날짜의 전략 수익률을 함께 10,000번 재표집했다. 블록은 연속 거래일이며 구간 경계를 "
            "넘지 않는다. 기본은 21거래일이고 10·42거래일을 민감도 분석에 썼다. 검증에서 선택한 "
            "모델을 고정한 구간으로, 새로운 시장이나 모델 선택의 불확실성은 포함하지 않는다. "
            "2025년은 이미 결과를 본 기간이어서 주 판정에서 제외했다.",
            "",
            "## 연도별 성과",
            "",
            "| 연도 | 전략 | Sharpe | 누적수익률 | MDD | 변동성 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    local_year = combined.index.tz_convert("Asia/Seoul").year
    for year, daily in combined.groupby(local_year, sort=True):
        lines.extend(_metric_rows(year, daily))
    lines.extend(
        [
            "",
            "모든 구간은 이미 종료된 시장을 이용한 소급 평가다. 각 폴드의 정책·고정 비율 선택에는 "
            "그 폴드의 테스트 성과를 사용하지 않았다. 세 seed는 같은 시장 경로를 공유하며, "
            "주 비교는 실행 전에 세 정책의 월간 MVO 비율을 평균한 단일 포트폴리오로 했다.",
            "",
            "선택 스텝 0은 PPO를 갱신하기 전 초기 정책을 뜻한다. 0이 선택된 실행은 "
            "학습으로 추가된 효과를 직접 보여주지 않는다.",
            "",
            "2025년 비교에는 이번 실험의 주문일 정의를 썼다. 기존 W2 기준선은 다음 평가일이 속한 달의 "
            "첫 수익 구간에 맞춰 주문했고, 이번 실험은 해당 월의 첫 공동 결정일에 주문한다. "
            "두 규칙은 같은 2025년 평가 날짜에서 주문 타이밍이 다르다.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(report(args.root), end="")


if __name__ == "__main__":
    main()
