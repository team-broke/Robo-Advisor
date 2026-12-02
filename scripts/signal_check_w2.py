"""W2 자산 간 신호 예측력 점검: PPO 관측과 후보 신호가 다음 달 동일가중 대비 초과수익을 맞히는가(학습 PC 전용).

매월 첫 결정일(서울 기준)에 자산 12개의 신호를 계산하고, 다음 21거래일 복리수익률에서 자산 평균(동일가중)을 뺀
초과수익과의 순위 상관(Spearman IC)을 본다. 월 단위로 겹치지 않는 표본이다.

- 신호는 결정일까지의 일별 수익률·RSI·MACD만 쓴다(그날 PPO가 보는 정보와 같은 시점).
- 방향(부호)은 Train에서 정하고 Validation에서 유지되는지 본다. Test 2025는 쓰지 않는다.
- 신호대로 동일가중에서 기울인 월간 포트폴리오(순위 z점수 × 최대 ±4%p, 비용 제외)의 초과수익도 계산한다.
- 미래 수익은 결정일 종가 이후 21거래일의 종가 기준 수익률이다(실제 체결은 다음 시가라 근사치다).

출력은 신호별 집계 지표 JSON뿐이고 원천 수익률은 쓰지 않는다.

    cd ~/ra-w2 && PYTHONPATH=$PWD/src:$PWD python scripts/signal_check_w2.py \\
        --output ~/ra-runs/signal-check.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from scripts.attribute_w2_gap import authorize, preflight_for

HORIZON = 21
MAX_TILT = 0.04


def features(returns, rsi, macd):
    """결정일 t의 신호(행 = 날짜, 열 = 자산). 모두 t까지의 정보만 쓴다."""
    log = np.log1p(returns)

    def momentum(days, skip=0):
        return log.rolling(days).sum().shift(skip) if skip else log.rolling(days).sum()

    return {
        # 현재 PPO 관측과 같은 정보
        "ret_1d": returns,
        "ret_5d": momentum(5),
        "ret_20d": momentum(20),
        "rsi14": rsi,
        "macd": macd,
        # 자산 배분에서 알려진 후보 신호
        "mom_60d": momentum(60),
        "mom_120d": momentum(120),
        "mom_250d": momentum(250),
        "mom_12_1": log.rolling(230).sum().shift(21),
        "vol_60d_low": -returns.rolling(60).std(),
        # 분산 효과 후보(#182): 다른 자산과 덜 함께 움직이는 자산
        "vol_20d_low": -returns.rolling(20).std(),
        "corr_60d_low": -_average_correlation(returns, 60),
        "beta_60d_low": -_beta_to_equal_weight(returns, 60),
    }


def _average_correlation(returns, days):
    """자산별로 직전 days일 동안 나머지 자산들과의 상관계수 평균."""
    rows = {}
    for end in range(days - 1, len(returns)):
        window = returns.iloc[end - days + 1 : end + 1]
        corr = window.corr().to_numpy()
        np.fill_diagonal(corr, np.nan)
        rows[returns.index[end]] = np.nanmean(corr, axis=1)
    return pd.DataFrame.from_dict(rows, orient="index", columns=returns.columns).reindex(
        returns.index
    )


def _beta_to_equal_weight(returns, days):
    """자산별로 직전 days일 동안 동일가중 포트폴리오 수익률에 대한 베타."""
    market = returns.mean(axis=1)
    covariance = returns.rolling(days).cov(market)
    return covariance.div(market.rolling(days).var(), axis=0)


def month_starts(index):
    local = index.tz_convert("Asia/Seoul")
    keys = pd.Series(list(zip(local.year, local.month)), index=index)
    return index[~keys.duplicated().to_numpy()]


def forward_excess(returns, at):
    position = returns.index.get_loc(at)
    window = returns.iloc[position + 1 : position + 1 + HORIZON]
    if len(window) < HORIZON:
        return None
    growth = (1 + window).prod() - 1
    return growth - growth.mean()


def evaluate(signal, returns, dates):
    ics, excess = [], []
    for at in dates:
        values = signal.loc[at]
        future = forward_excess(returns, at)
        if future is None or values.isna().any():
            continue
        ics.append(stats.spearmanr(values, future).statistic)
        z = values.rank()
        z = (z - z.mean()) / z.std(ddof=0)
        tilt = MAX_TILT * z / z.abs().max()
        excess.append(float((tilt * future).sum()))
    ics, excess = np.array(ics), np.array(excess)
    if len(ics) < 3:
        return None
    return {
        "months": int(len(ics)),
        "mean_ic": float(ics.mean()),
        "ic_t": float(ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics))),
        "hit_rate": float((ics > 0).mean()),
        "tilt_excess_annual": float(excess.mean() * 12),
        "tilt_excess_ir": float(excess.mean() / excess.std(ddof=1) * np.sqrt(12)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    checked = authorize(preflight_for("return", 42))
    dataset = checked.dataset
    returns, rsi, macd = dataset.returns, dataset.rsi, dataset.macd
    periods = {p.name: p for p in checked.periods}
    starts = month_starts(returns.index)

    def within(name):
        start, end = pd.Timestamp(periods[name].start), pd.Timestamp(periods[name].end)
        return starts[(starts >= start) & (starts < end)]

    result = {}
    for name, signal in features(returns, rsi, macd).items():
        train = evaluate(signal, returns, within("train"))
        validation = evaluate(signal, returns, within("validation"))
        sign = 1.0 if train and train["mean_ic"] >= 0 else -1.0
        # Train에서 정한 방향으로 Validation을 다시 본다(음의 IC면 신호를 뒤집는다).
        oriented = evaluate(sign * signal, returns, within("validation"))
        result[name] = {
            "train": train,
            "validation": validation,
            "train_sign": sign,
            "validation_with_train_sign": oriented,
        }
        line = (
            f"{name:12} train IC {train['mean_ic']:+.3f} "
            f"(t {train['ic_t']:+.2f}, n {train['months']}) | "
            f"val(부호 고정) IC {oriented['mean_ic']:+.3f} "
            f"(t {oriented['ic_t']:+.2f}, n {oriented['months']}) "
            f"기울기 초과 {oriented['tilt_excess_annual'] * 100:+.2f}%/년 "
            f"IR {oriented['tilt_excess_ir']:+.2f}"
        )
        print(line, flush=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output)


if __name__ == "__main__":
    main()
