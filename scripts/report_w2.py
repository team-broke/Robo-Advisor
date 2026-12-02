"""W2 PPO 실험 결과를 보고서용 표·그림으로 정리한다(파생 결과만 사용).

입력은 공개 가능한 파생 산출물뿐이다.
- --served: ``derived_serving``이 만든 묶음(decisions·backtests·dashboard·explanations)
- --aggregates: 학습 PC에서 뽑은 집계값(회전율·비용·국면·학습 통계) JSON

    python scripts/report_w2.py --served artifacts/served \\
        --aggregates docs/report/w2-aggregates.json --output docs/report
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

# 검증된 기본 팔레트의 앞 세 칸(모든 쌍 CVD 통과)을 전략에, 앞 다섯 칸을 특성 그룹에 쓴다.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
STRATEGIES = {"ppo": "PPO", "mvo": "MVO", "equal_weight": "동일가중"}
GROUPS = {
    "returns": "과거 수익률",
    "weights": "현재 비중",
    "rsi": "RSI",
    "macd": "MACD",
    "risk": "리스크 점수",
}
CLASS_OF = {
    **dict.fromkeys(["SPY", "IWM", "EFA", "EEM", "KODEX_200TR"], "주식"),
    **dict.fromkeys(["IEF", "TIP", "LQD", "KTB10Y"], "채권"),
    **dict.fromkeys(["GLD", "DBC", "VNQ"], "대체"),
    "CASH": "현금",
}
NAMES = {
    "SPY": "미국 대형주",
    "IWM": "미국 소형주",
    "EFA": "선진국 주식",
    "EEM": "신흥국 주식",
    "IEF": "미국 중기 국채",
    "TIP": "미국 물가연동채",
    "LQD": "미국 회사채",
    "GLD": "금",
    "DBC": "원자재",
    "VNQ": "미국 리츠",
    "KODEX_200TR": "한국 대형주",
    "KTB10Y": "한국 10년 국채",
    "CASH": "현금",
}


def _register_user_fonts():
    """학습 PC(리눅스)처럼 사용자 폴더에만 있는 한글 글꼴도 matplotlib이 찾게 한다(#215)."""
    from pathlib import Path

    from matplotlib import font_manager

    for path in sorted((Path.home() / ".fonts").glob("*.tt[fc]")):
        font_manager.fontManager.addfont(str(path))


def style():
    _register_user_fonts()
    plt.rcParams.update(
        {
            # 맥은 Apple SD Gothic Neo, 학습 PC는 ~/.fonts의 Noto Sans KR(OFL)을 쓴다.
            "font.family": ["Apple SD Gothic Neo", "Noto Sans KR", "NanumGothic"],
            "axes.unicode_minus": False,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "font.size": 10,
        }
    )


def feature_label(name):
    kind, asset = name.split("__")
    if kind.startswith("simple_return_lag_"):
        lag = int(kind.rsplit("_", 1)[1])
        kind = "당일 수익률" if lag == 0 else f"{lag}일 전 수익률"
    else:
        kind = {
            "rsi_fraction": "RSI",
            "macd_price_normalized": "MACD",
            "weight": "현재 비중",
            "risk_score": "리스크 점수",
        }[kind]
    return f"{NAMES.get(asset, asset)} {kind}"


def load(served):
    def read(*parts):
        return json.loads(served.joinpath(*parts).read_text(encoding="utf-8"))

    records = read("backtests", "metrics.json")["records"]
    performance = read("dashboard", "rl_performance.json")["data"]
    decisions = pd.read_csv(served / "decisions" / "decisions.csv", parse_dates=["as_of"])
    manifest = read("explanations", "manifest.json")
    shap = {
        output: pd.read_csv(served / "explanations" / f"contributions__{output}.csv").set_index(
            "timestamp"
        )
        for output in manifest["outputs"]
    }
    return records, performance, decisions.set_index("as_of"), manifest, shap


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def figures(out, performance, decisions, manifest, shap):
    out.mkdir(parents=True, exist_ok=True)
    nav = pd.DataFrame(performance["comparison"])
    nav["timestamp"] = pd.to_datetime(nav.timestamp)

    # 1) 누적 수익률
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for color, (key, label) in zip(SERIES, STRATEGIES.items()):
        series = nav[nav.series.eq(key)]
        ax.plot(series.timestamp, series.value * 100, color=color, linewidth=2)
        ax.annotate(
            f"{label} {series.value.iloc[-1] * 100:+.1f}%",
            (series.timestamp.iloc[-1], series.value.iloc[-1] * 100),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK,
        )
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_title("그림 1. 2025년 Test 구간 누적 수익률")
    ax.set_ylabel("누적 수익률(%)")
    ax.margins(x=0.02)
    ax.set_xlim(right=nav.timestamp.max() + pd.Timedelta(days=55))
    savefig(fig, out / "fig1-cumulative-return.png")

    # 2) 낙폭(전략별 작은 그림)
    fig, axes = plt.subplots(3, 1, figsize=(8, 5.4), sharex=True, sharey=True)
    for ax, color, (key, label) in zip(axes, SERIES, STRATEGIES.items()):
        series = nav[nav.series.eq(key)].set_index("timestamp").value + 1
        drawdown = (series / series.cummax() - 1) * 100
        ax.fill_between(drawdown.index, drawdown, 0, color=color, alpha=0.25, linewidth=0)
        ax.plot(drawdown.index, drawdown, color=color, linewidth=1.5)
        ax.set_ylabel(label, rotation=0, ha="right", va="center", color=INK)
        ax.annotate(
            f"최대 {drawdown.min():.1f}%",
            (drawdown.idxmin(), drawdown.min()),
            xytext=(6, -2),
            textcoords="offset points",
            color=INK,
            fontsize=9,
        )
    axes[0].set_title("그림 2. 고점 대비 낙폭(%) · Test 2025")
    savefig(fig, out / "fig2-drawdown.png")

    # 3) 학습 곡선(두 지표는 축을 나눈다)
    curve = pd.DataFrame(performance["learning_curve"])
    reward = curve[curve.series.eq("episode_reward")]
    validation = curve[curve.series.eq("validation_sharpe")]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    top.plot(reward.step, reward.value, color=SERIES[0], linewidth=1.6)
    top.set_title("그림 3. 학습 곡선 · 에피소드 보상(이동평균)과 Validation Sharpe")
    top.set_ylabel("에피소드 보상")
    bottom.plot(validation.step, validation.value, color=SERIES[1], linewidth=2, marker="o")
    # 가까운 점끼리 라벨이 겹치지 않게 첫 점은 위, 이후는 왼쪽 위·오른쪽 아래로 번갈아 둔다.
    offsets = [(0, 8, "center"), (-8, 6, "right"), (8, -12, "left")]
    for i, (step, value) in enumerate(zip(validation.step, validation.value)):
        dx, dy, ha = offsets[min(i, len(offsets) - 1)]
        bottom.annotate(
            f"{value:.2f}", (step, value), xytext=(dx, dy), textcoords="offset points", ha=ha
        )
    best = validation.loc[validation.value.idxmax()]
    bottom.annotate(
        "선택된 체크포인트",
        (best.step, best.value),
        xytext=(0, -18),
        textcoords="offset points",
        ha="center",
        color=INK_2,
        fontsize=9,
    )
    bottom.set_ylabel("Validation Sharpe")
    bottom.set_xlabel("학습 스텝")
    bottom.set_ylim(validation.value.min() - 0.08, validation.value.max() + 0.08)
    savefig(fig, out / "fig3-learning-curve.png")

    # 4) PPO 목표 비중(자산군)
    classes = (
        decisions.T.groupby(lambda asset: CLASS_OF[asset]).sum().T[["주식", "채권", "대체", "현금"]]
    )
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.stackplot(
        classes.index,
        *(classes[c] * 100 for c in classes.columns),
        colors=SERIES[:4],
        labels=classes.columns,
        edgecolor=SURFACE,
        linewidth=0.6,
    )
    # 동일가중 전략은 위험자산 12개에 각 1/12, 현금 0이다.
    risky = [a for a in CLASS_OF if a != "CASH"]
    equal = {c: (sum(CLASS_OF[a] == c for a in risky) / len(risky)) * 100 for c in classes.columns}
    ax.set_title("그림 4. PPO 목표 비중(자산군) · Test 2025")
    ax.set_ylabel("비중(%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.text(
        1.01,
        0.05,
        "동일가중 전략(자산별 1/12)\n" + "\n".join(f"{c} {v:.0f}%" for c, v in equal.items()),
        transform=ax.transAxes,
        color=INK_2,
        fontsize=8.5,
        va="bottom",
    )
    savefig(fig, out / "fig4-ppo-weights.png")

    # 5) 특성 그룹별 |SHAP| 비중(출력별 100% 막대)
    groups = pd.Series(manifest["feature_groups"], index=manifest["feature_names"])
    share = pd.DataFrame(
        {
            output: frame.abs().mean().groupby(groups).sum()[list(GROUPS)]
            / frame.abs().mean().sum()
            for output, frame in shap.items()
        }
    ).T
    share = share.loc[sorted(share.index, key=lambda o: share.loc[o, "rsi"])]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    left = np.zeros(len(share))
    for color, (key, label) in zip(SERIES, GROUPS.items()):
        ax.barh(
            [NAMES[o] for o in share.index],
            share[key] * 100,
            left=left,
            color=color,
            label=label,
            edgecolor=SURFACE,
            linewidth=1,
        )
        left += share[key].to_numpy() * 100
    ax.set_xlim(0, 100)
    ax.set_xlabel("평균 |SHAP| 중 비율(%)")
    ax.set_title("그림 5. 출력(자산)별 특성 그룹 기여 비율 · Test 2025")
    ax.legend(ncols=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9)
    ax.grid(axis="y", visible=False)
    savefig(fig, out / "fig5-shap-groups.png")

    # 6) 전체 출력 평균 |SHAP| 상위 특성
    overall = pd.concat([frame.abs().mean() for frame in shap.values()], axis=1).mean(axis=1)
    top = overall.sort_values(ascending=False).head(12)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh([feature_label(f) for f in top.index], top.values, color=SERIES[0], height=0.6)
    for y, value in enumerate(top.values):
        ax.annotate(
            f"{value:.4f}", (value, y), xytext=(4, 0), textcoords="offset points", va="center"
        )
    ax.set_title("그림 6. 평균 |SHAP| 상위 12개 특성(13개 출력 평균)")
    ax.set_xlabel("평균 |SHAP| (정책 평균 logit 단위)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(right=top.max() * 1.18)
    savefig(fig, out / "fig6-shap-top-features.png")
    return share, overall


def summary(records, decisions, share, overall, manifest, shap):
    by = {(r["strategy"], r["window"]): r for r in records}
    keys = ["cumulative_return", "cagr", "volatility", "sharpe", "sortino", "mdd", "calmar"]
    keys += ["var_95", "cvar_95"]
    tables = {
        "test": {s: {k: by[(s, "test")]["metrics"].get(k) for k in keys} for s in STRATEGIES},
        "ppo_by_period": {
            w: {k: by[("ppo", w)]["metrics"].get(k) for k in keys}
            for w in ("train", "validation", "test")
        },
        "period": {
            w: [by[("ppo", w)]["start"], by[("ppo", w)]["end"]]
            for w in ("train", "validation", "test")
        },
    }
    weights = decisions
    uniform = 1 / weights.shape[1]  # PPO softmax의 중립점(13칸 균등)
    strategy = pd.Series(1 / (weights.shape[1] - 1), index=weights.columns)
    strategy["CASH"] = 0.0  # 동일가중 전략(위험자산 12개 각 1/12, 현금 0)
    tables["weights"] = {
        "mean": weights.mean().round(4).to_dict(),
        "min_asset_weight": float(weights.drop(columns="CASH").min().min()),
        "max_asset_weight": float(weights.drop(columns="CASH").max().max()),
        "mean_abs_gap_from_uniform_13": float((weights - uniform).abs().mean().mean()),
        "max_abs_gap_from_uniform_13": float((weights - uniform).abs().max().max()),
        "mean_abs_gap_from_equal_weight_strategy": float((weights - strategy).abs().mean().mean()),
        "classes_mean": weights.T.groupby(lambda a: CLASS_OF[a]).sum().T.mean().round(4).to_dict(),
    }
    tables["shap"] = {
        "group_share_mean": share.mean().round(4).to_dict(),
        "top_features": [
            {"feature": f, "label": feature_label(f), "mean_abs": round(float(v), 5)}
            for f, v in overall.sort_values(ascending=False).head(12).items()
        ],
        "top_feature_by_output": {
            o: feature_label(frame.abs().mean().idxmax()) for o, frame in shap.items()
        },
        "base_values": {k: round(v, 4) for k, v in manifest["base_values"].items()},
        "max_additivity_error": max(manifest["max_additivity_error"].values()),
        "method": manifest["method"],
        "rows": len(next(iter(shap.values()))),
    }
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--served", type=Path, required=True)
    parser.add_argument("--aggregates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    style()
    records, performance, decisions, manifest, shap = load(args.served)
    share, overall = figures(args.output / "figures", performance, decisions, manifest, shap)
    tables = summary(records, decisions, share, overall, manifest, shap)
    path = args.output / "w2-summary.json"
    path.write_text(json.dumps(tables, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
