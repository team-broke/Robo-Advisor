"""시장 벤치마크가 결정 시각에 사용 가능한 값만 쓰는지 고정한다(#187)."""

from datetime import date

import pandas as pd
import pytest

from scripts.benchmark_returns import benchmark_returns


def frame(rows):
    return pd.DataFrame(rows, columns=["day", "Open", "Close"]).set_index("day")


def tape(fx_reference="2024-01-01T17:00:00+00:00"):
    return {
        "decisions": ["2024-01-03T06:30:00+00:00", "2024-01-04T06:30:00+00:00"],
        "sessions": {
            # 서울 09:00 개장(UTC 00:00), 15:30 마감(UTC 06:30)
            "KRX": [
                {
                    "open_at": f"2024-01-0{d}T00:00:00+00:00",
                    "close_at": f"2024-01-0{d}T06:30:00+00:00",
                }
                for d in (3, 4)
            ],
            # 뉴욕 16:00 마감(UTC 21:00)
            "US": [
                {
                    "open_at": f"2024-01-0{d}T14:30:00+00:00",
                    "close_at": f"2024-01-0{d}T21:00:00+00:00",
                }
                for d in (2, 3)
            ],
        },
        "fx": {
            "rows": [
                {
                    "assumed_usable_at": "2024-01-02T21:15:00+00:00",
                    "reference_at": fx_reference,
                    "value": 1300.0,
                },
                {
                    "assumed_usable_at": "2024-01-03T21:15:00+00:00",
                    "reference_at": fx_reference,
                    "value": 1313.0,
                },
            ]
        },
    }


def test_uses_same_day_krx_open_and_previous_us_close_in_krw():
    kospi = frame([(date(2024, 1, 3), 100.0, 999.0), (date(2024, 1, 4), 110.0, 999.0)])
    sp500 = frame([(date(2024, 1, 2), 0.0, 50.0), (date(2024, 1, 3), 0.0, 50.0)])
    series = benchmark_returns(tape(), kospi, sp500, [])
    # 국내 +10%, 미국은 지수 그대로지만 원/달러 +1% → 0.5 × 10% + 0.5 × 1%
    assert series.iloc[0] == pytest.approx(0.055)


def test_rejects_stale_fx():
    kospi = frame([(date(2024, 1, 3), 100.0, 1.0), (date(2024, 1, 4), 110.0, 1.0)])
    sp500 = frame([(date(2024, 1, 2), 0.0, 50.0), (date(2024, 1, 3), 0.0, 50.0)])
    with pytest.raises(ValueError, match="14 days"):
        benchmark_returns(tape("2023-12-01T17:00:00+00:00"), kospi, sp500, [])
