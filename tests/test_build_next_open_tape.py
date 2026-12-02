"""2018년 테이프 빌더의 달력·결정·FX 발표·KTB10Y 복원 규칙을 고정한다(#187)."""

from datetime import date, time

import pandas as pd
import pytest

from scripts.build_next_open_tape import (
    SEOUL,
    decisions,
    fx_rows,
    krx_sessions,
    ktb10y_prices,
    us_sessions,
)


def test_krx_first_day_of_year_and_csat_shift_the_clock():
    days = [date(2023, 12, 28), date(2024, 1, 2), date(2024, 1, 3), date(2024, 11, 14)]
    clocks = [
        (o.astimezone(SEOUL).time(), c.astimezone(SEOUL).time()) for _, o, c in krx_sessions(days)
    ]
    assert clocks == [
        (time(9, 0), time(15, 30)),  # 연중에 시작한 테이프의 첫 세션
        (time(10, 0), time(15, 30)),  # 연초 첫 거래일
        (time(9, 0), time(15, 30)),
        (time(10, 0), time(16, 30)),  # 수능일
    ]


def test_us_early_closes():
    days = [date(2024, 7, 3), date(2024, 11, 29), date(2024, 12, 24), date(2024, 12, 26)]
    closes = [c.hour for _, _, c in us_sessions(days)]
    assert closes == [13, 13, 13, 16]


def test_decisions_skip_first_session_and_keep_csat_at_1530():
    krx = krx_sessions(
        [date(2024, 11, 12), date(2024, 11, 13), date(2024, 11, 14), date(2024, 11, 15)]
    )
    us = [date(2024, 11, 13), date(2024, 11, 14)]
    made = [d.astimezone(SEOUL) for d in decisions(krx, us)]
    assert [(d.date(), d.time()) for d in made] == [
        (date(2024, 11, 13), time(15, 30)),
        (date(2024, 11, 14), time(15, 30)),
    ]


def test_fx_release_is_next_monday_or_after_a_federal_holiday():
    series = pd.Series([1300.0, 1310.0], index=[date(2024, 1, 10), date(2024, 1, 12)])
    rows = fx_rows(series)
    # 2024-01-15는 마틴 루서 킹 데이라 화요일에 발표한다.
    assert [r["release_id"] for r in rows] == ["20240116", "20240116"]
    assert rows[0]["assumed_usable_at"] == "2024-01-16T21:15:00+00:00"
    assert rows[0]["reference_at"] == "2024-01-10T17:00:00+00:00"


def frame(rows):
    return pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close"]).set_index("Date")


def test_ktb10y_fills_missing_and_invalid_rows_from_naver_on_the_tick():
    days = [date(2024, 1, d) for d in (2, 3, 4, 5)]
    yahoo = frame(
        [
            (days[0], 110000.0, 110100.0, 109900.0, 110000.0),
            (days[1], 99000.0, 110100.0, 109900.0, 110050.0),  # 시가가 저가보다 낮다
            (days[3], 110100.0, 110200.0, 110000.0, 110150.0),
        ]
    )
    naver = frame(
        [(d, v, v, v, v) for d, v in zip(days, (100000.0, 100030.0, 100060.0, 100136.36))]
    )
    rows, rebuilt = ktb10y_prices(yahoo, naver, days)
    assert rebuilt == ["2024-01-03", "2024-01-04"]
    assert rows[days[0]] == (110000.0, 110000.0)
    assert rows[days[2]] == (110065.0, 110065.0)  # 100060 × 1.1 = 110066 → 5원 단위


def test_ktb10y_refuses_a_gap_across_a_distribution_date():
    days = [date(2024, 12, 26), date(2024, 12, 27), date(2024, 12, 30)]
    yahoo = frame([(days[0], 1.1e5, 1.1e5, 1.1e5, 1.1e5), (days[2], 1.1e5, 1.1e5, 1.1e5, 1.1e5)])
    naver = frame(
        [
            (days[0], 1e5, 1e5, 1e5, 1e5),
            (days[1], 1e5, 1e5, 1e5, 1e5),
            (days[2], 1.05e5, 1.05e5, 1.05e5, 1.05e5),
        ]
    )
    with pytest.raises(ValueError, match="ambiguous"):
        ktb10y_prices(yahoo, naver, days)


def test_w0_window_tests_2022_after_three_training_years():
    """하락장 Test 창(#215): 학습 2018-02–2020, Validation 2021, Test 2022."""
    from scripts.build_next_open_tape import WINDOWS

    assert WINDOWS["W0"] == ("2018-02-01", "2021-01-01", "2022-01-01", "2023-01-01")
    assert list(WINDOWS) == ["W0", "W1", "W2"]
