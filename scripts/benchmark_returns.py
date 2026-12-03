"""KOSPI·S&P 500(원화) 50:50 시장 벤치마크의 결정 시점 간 수익률을 만든다(#171 방식, #187).

체결 테이프의 결정 시각·세션·H.10 환율과 Yahoo 지수(``^KS11``, ``^GSPC``)를 쓴다.

- 국내: 결정 시각까지 사용 가능한 가장 최근 값(같은 날 시가는 개장 +15분, 종가는 마감 +30분).
- 미국: 결정 시각까지 사용 가능한 직전 종가(마감 +120분)를 그때 사용 가능한 H.10 원/달러로 환산.
- 환율은 기준 시각 14일 이내여야 한다. 거래비용은 적용하지 않는다.
- 매 결정 구간 50%씩 단순수익률을 섞는다.

출력 CSV는 지수에서 계산한 일별 수익률이라 저장소 밖(권한 700 폴더)에만 두고 커밋하지 않는다.
보고서에는 집계 지표와 국면 라벨만 싣는다.

    python scripts/benchmark_returns.py --tape <execution-tape.json> \\
        --kospi ~/w2long-inputs/raw/KOSPI.csv --sp500 ~/w2long-inputs/raw/SP500.csv \\
        --output ~/w2long-inputs/benchmark-returns.csv
"""

from __future__ import annotations

import argparse
import bisect
import json
from datetime import timedelta
from pathlib import Path

import pandas as pd

FX_MAX_AGE = timedelta(days=14)


def _index(path):
    frame = pd.read_csv(path, index_col=0, parse_dates=True, float_precision="round_trip")
    frame.index = [stamp.date() for stamp in frame.index]
    return frame


def _events(sessions, frame, *, use_open, open_delay, close_delay, name, missing):
    events = []
    for session in sessions:
        opened = pd.Timestamp(session["open_at"])
        closed = pd.Timestamp(session["close_at"])
        day = closed.tz_convert("Asia/Seoul" if use_open else "America/New_York").date()
        if day not in frame.index:
            # 지수 원천에 없는 날은 직전 값을 그대로 쓰고 기록한다(검정 구간 밖인지 확인용).
            missing.append(f"{name} {day}")
            continue
        if use_open:
            events.append((opened + open_delay, float(frame.at[day, "Open"])))
        events.append((closed + close_delay, float(frame.at[day, "Close"])))
    events.sort()
    return [at for at, _ in events], [value for _, value in events]


def _latest(times, values, at, name):
    position = bisect.bisect_right(times, at) - 1
    if position < 0:
        raise ValueError(f"{name} has no usable value at {at}")
    return values[position]


def benchmark_returns(tape, kospi, sp500, missing):
    k_times, k_values = _events(
        tape["sessions"]["KRX"],
        kospi,
        use_open=True,
        open_delay=timedelta(minutes=15),
        close_delay=timedelta(minutes=30),
        name="KOSPI",
        missing=missing,
    )
    s_times, s_values = _events(
        tape["sessions"]["US"],
        sp500,
        use_open=False,
        open_delay=None,
        close_delay=timedelta(minutes=120),
        name="S&P 500",
        missing=missing,
    )
    fx_rows = sorted(
        (pd.Timestamp(r["assumed_usable_at"]), pd.Timestamp(r["reference_at"]), r["value"])
        for r in tape["fx"]["rows"]
    )
    fx_times = [row[0] for row in fx_rows]

    def fx(at):
        position = bisect.bisect_right(fx_times, at) - 1
        if position < 0 or at - fx_rows[position][1] > FX_MAX_AGE:
            raise ValueError(f"no H.10 rate within 14 days at {at}")
        return fx_rows[position][2]

    levels = []
    for decision in tape["decisions"]:
        at = pd.Timestamp(decision)
        levels.append(
            (
                at,
                _latest(k_times, k_values, at, "KOSPI"),
                _latest(s_times, s_values, at, "S&P 500") * fx(at),
            )
        )
    frame = pd.DataFrame(levels, columns=["return_end", "kospi", "sp500_krw"]).set_index(
        "return_end"
    )
    returns = frame.pct_change().iloc[1:]
    return 0.5 * returns["kospi"] + 0.5 * returns["sp500_krw"]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tape", type=Path, required=True)
    parser.add_argument("--kospi", type=Path, required=True)
    parser.add_argument("--sp500", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    missing = []
    series = benchmark_returns(
        json.loads(args.tape.read_bytes()), _index(args.kospi), _index(args.sp500), missing
    )
    series.rename("return").to_csv(args.output)
    print(args.output, len(series), "지수 원천 누락:", missing)


if __name__ == "__main__":
    main()
