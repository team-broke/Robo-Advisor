import numpy as np
import pandas as pd
import pytest
from dataclasses import replace

from robo_advisor.rl.market_execution import (
    ENVIRONMENT_VERSION,
    AssetExecutionTape,
    MarketSessions,
    MarketTape,
    NextOpenPortfolioEnv,
    PointInTimeQuotes,
    PortfolioExecution,
)
from robo_advisor.schemas.risk import RiskTag


def local(days, zone, hours, minutes=0):
    return (days + pd.Timedelta(hours=hours, minutes=minutes)).tz_localize(zone).tz_convert("UTC")


def synthetic_tape(*, us_holidays=(), edits=None, extra_fx=(), korean_now=15):
    days = pd.bdate_range("2024-01-02", periods=62)
    seoul, ny = "Asia/Seoul", "America/New_York"
    market_days = days.insert(0, pd.Timestamp("2023-12-29"))
    us_days = market_days[~market_days.isin(pd.to_datetime(list(us_holidays)))]
    kr_closes = local(market_days, seoul, 15, 30)
    if korean_now != 15:
        kr_closes = kr_closes.where(market_days != days[40], local(market_days, seoul, 14, 45))
    schedules = {
        "KRX": MarketSessions(local(market_days, seoul, 9), kr_closes),
        "US": MarketSessions(local(us_days, ny, 9, 30), local(us_days, ny, 16)),
    }
    assets = {}
    for name, market, currency, price in (("KR", "KRX", "KRW", 100.0), ("USA", "US", "USD", 0.1)):
        sessions = schedules[market]
        opens = pd.Series(price, index=sessions.opens)
        closes = pd.Series(price, index=sessions.closes)
        release = sessions.closes + pd.Timedelta(hours=1)
        for side, asset, at, value in edits or ():
            if asset == name:
                if side == "open":
                    opens.loc[at] = value
                if side == "close":
                    closes.loc[at] = value
        assets[name] = AssetExecutionTape(
            market, currency, PointInTimeQuotes(closes, release, timing_status="synthetic"), opens
        )
    fx_times = pd.DatetimeIndex([pd.Timestamp("2023-12-28T00:00Z"), *[x[0] for x in extra_fx]])
    fx = PointInTimeQuotes(
        pd.Series([1000.0, *[x[2] for x in extra_fx]], index=fx_times),
        [fx_times[0], *[x[1] for x in extra_fx]],
        timing_status="synthetic",
    )
    return MarketTape(assets, schedules, fx=fx, fx_max_age="150d"), local(days, seoul, 15, 30)


def environment(tape, decisions, *, start=40, end=44, **kwargs):
    return NextOpenPortfolioEnv(
        tape,
        decisions,
        period_start=decisions[start],
        period_end=decisions[end],
        lookback=3,
        mdd_limit=0.99,
        **kwargs,
    )


@pytest.mark.leakage
def test_observation_uses_prior_closed_and_released_quotes():
    tape, decisions = synthetic_tape(korean_now=14)
    cutoff = decisions[40]
    _, rows = tape.closing_panel(decisions[40:41])
    by_asset = {row["asset"]: row for row in rows}
    kr, us = by_asset["KR"]["close"], by_asset["USA"]["close"]
    assert kr.market_timestamp == tape.sessions["KRX"].closes[40]
    assert us.market_timestamp == tape.sessions["US"].closes[40]
    assert kr.available_at <= cutoff and us.available_at <= cutoff
    assert tape.sessions["US"].closes[41] > cutoff


@pytest.mark.leakage
def test_future_fx_waits_for_release_in_observation_and_fill():
    tape, decisions = synthetic_tape()
    cutoff = decisions[40]
    opening = tape.sessions["US"].next_open(cutoff)
    new_fx = (cutoff - pd.Timedelta(minutes=5), opening + pd.Timedelta(minutes=1), 1600.0)
    delayed, _ = synthetic_tape(extra_fx=[new_fx])
    _, rows = delayed.closing_panel(decisions[40:41])
    assert rows[1]["fx"].value == 1000
    assert delayed.opening_quote("USA", opening)[0] == pytest.approx(100)
    _, rows = delayed.closing_panel(decisions[41:42])
    assert rows[1]["fx"].value == 1600


@pytest.mark.leakage
def test_future_open_and_close_do_not_change_decision_features_or_action():
    tape, decisions = synthetic_tape()
    opening = tape.sessions["US"].next_open(decisions[40])
    close = tape.sessions["US"].prior_close(decisions[41])
    revised, _ = synthetic_tape(edits=[("open", "USA", opening, 0.3), ("close", "USA", close, 0.4)])
    original = environment(tape, decisions)
    changed = environment(revised, decisions)
    obs, _ = original.reset()
    other_obs, _ = changed.reset()
    np.testing.assert_array_equal(obs, other_obs)
    action = np.array([0, np.sum(obs), 0], dtype=float)
    new_action = np.array([0, np.sum(other_obs), 0], dtype=float)
    x = original.step(action)[4]
    y = changed.step(new_action)[4]
    np.testing.assert_array_equal(x["target_weights"], y["target_weights"])
    assert x["nav"] != y["nav"]


def test_next_open_reward_preserves_old_position_and_does_not_revalue_to_pre_fill_close():
    tape, decisions = synthetic_tape()
    ny = tape.sessions["US"].next_open(decisions[40])
    kr = tape.sessions["KRX"].next_open(decisions[40])
    close = tape.sessions["US"].prior_close(decisions[41])
    tape, _ = synthetic_tape(
        edits=[("open", "USA", ny, 0.13), ("close", "USA", close, 0.14), ("open", "KR", kr, 140.0)]
    )
    env = environment(
        tape, decisions, initial_weights=[0, 1, 0], commission_rate=0.01, slippage_rate=0.0
    )
    _, reset = env.reset()
    _, reward, _, _, info = env.step(np.array([20, -20, -20], dtype=float))
    assert reset["environment_version"] == ENVIRONMENT_VERSION
    events = [event for event in info["execution_events"] if event["status"] == "filled"]
    assert [event["asset"] for event in events] == ["USA", "KR"]
    assert decisions[40] < ny < kr < info["valuation_at"]
    assert events[0]["filled_krw"] == pytest.approx(-1.30)
    assert events[1]["filled_krw"] == pytest.approx(1.00)
    assert info["cost"] == pytest.approx(0.023)
    # KR is marked to today's known opening 140, while its same-day close is still hidden.
    assert info["nav"] == pytest.approx(1.277)
    assert reward == pytest.approx(np.log(1.277))


def test_existing_holding_keeps_post_fill_move_and_cost_has_no_extra_nav_adjustment():
    tape, decisions = synthetic_tape()
    opening = tape.sessions["US"].next_open(decisions[40])
    close = tape.sessions["US"].prior_close(decisions[41])
    tape, _ = synthetic_tape(edits=[("open", "USA", opening, 0.12), ("close", "USA", close, 0.15)])
    env = environment(tape, decisions, commission_rate=0.01, slippage_rate=0)
    env.reset()
    info = env.step(np.array([-20, 20, -20], dtype=float))[4]
    assert info["nav"] == pytest.approx((1.0 / 1.01) * 1.25)
    assert info["cost"] == pytest.approx(0.01 / 1.01)


def test_session_opens_follow_us_dst_and_holidays():
    tape, _ = synthetic_tape(us_holidays=["2024-03-11"])
    us = tape.sessions["US"]
    assert us.next_open(pd.Timestamp("2024-03-08T06:30Z")) == pd.Timestamp("2024-03-08T14:30Z")
    assert us.next_open(pd.Timestamp("2024-03-11T06:30Z")) == pd.Timestamp("2024-03-12T13:30Z")
    assert tape.sessions["KRX"].next_open(pd.Timestamp("2024-03-11T06:30Z")) == pd.Timestamp(
        "2024-03-12T00:00Z"
    )


def test_pending_order_keeps_original_target_during_market_holiday():
    tape, decisions = synthetic_tape(us_holidays=["2024-03-11"])
    start = decisions.get_loc(pd.Timestamp("2024-03-11T06:30Z"))
    env = environment(tape, decisions, start=start, end=start + 4)
    env.reset()
    first = env.step(np.array([-20, 20, -20], dtype=float))[4]
    assert first["pending_markets"] == ["US"]
    next_info = env.step(np.array([-20, -20, 20], dtype=float))[4]
    assert any(
        event["status"] == "duplicate_while_pending" for event in next_info["execution_events"]
    )
    us = next(e for e in next_info["execution_events"] if e.get("asset") == "USA")
    assert us["order_at"] == decisions[start]
    assert us["filled_krw"] > 0.99


def test_cash_shortage_never_spends_proceeds_from_a_later_market():
    tape, decisions = synthetic_tape()
    book = PortfolioExecution(
        tape, [100, 100], 1.0, [1, 0, 0], commission_rate=0.01, slippage_rate=0.0
    )
    book.submit([0, 1, 0], decisions[40], 1.0)
    book.settle_due(decisions[41])
    purchase = next(event for event in book.events if event.get("asset") == "USA")
    assert purchase["status"] == "cash_limited" and purchase["filled_krw"] == 0
    assert book.cash == pytest.approx(0.99)
    assert book.mark([100, 100])[0] == pytest.approx(0.99)


def test_missing_open_remains_unfilled_without_last_price_fallback():
    tape, decisions = synthetic_tape()
    opening = tape.sessions["US"].next_open(decisions[40])
    tape, _ = synthetic_tape(edits=[("open", "USA", opening, np.nan)])
    env = environment(tape, decisions)
    env.reset()
    info = env.step(np.array([-20, 20, -20], dtype=float))[4]
    assert info["nav"] == pytest.approx(1)
    assert not info["execution_complete"]
    assert any(event["status"] == "unfilled_missing_input" for event in info["execution_events"])


@pytest.mark.leakage
def test_delayed_open_quote_cannot_mark_preexisting_holdings_at_decision():
    original, decisions = synthetic_tape()
    korea = original.assets["KR"]
    latest_open = original.sessions["KRX"].latest_open(decisions[40])
    opens = korea.opens.copy()
    opens.loc[latest_open] = 160.0
    clocks = pd.Series(opens.index, index=opens.index)
    clocks.loc[latest_open] = decisions[40] + pd.Timedelta(minutes=1)
    assets = {
        **original.assets,
        "KR": replace(korea, opens=opens, opening_mark_available_at=clocks),
    }
    tape = MarketTape(assets, original.sessions, fx=original.fx, fx_max_age="150d")
    _, evidence = tape.closing_panel(decisions[40:41])
    values, stale = tape.valuation_prices(evidence)
    assert values[0] == 100.0 and stale == ["KR"]


@pytest.mark.leakage
def test_future_risk_tag_and_split_context_respect_cutoff():
    tape, decisions = synthetic_tape()
    release = decisions[41].to_pydatetime()
    tag = RiskTag(
        asset="KR",
        event_type="earnings_shock",
        severity=0.8,
        confidence=0.5,
        published_at=decisions[40].to_pydatetime(),
        available_at=release,
        source_url="https://example.org/synthetic",
        trace_id="test-clock",
    )
    env = environment(tape, decisions, end=42, risk_tags=[tag])
    obs, info = env.reset()
    assert obs[-2] == 0 and info["timestamp"] == decisions[40]
    obs, _, _, truncated, info = env.step(np.zeros(3))
    assert truncated and obs[-2] == pytest.approx(0.4)
    assert info["valuation_at"] < decisions[42]
    assert all(row["evaluation_at"] < decisions[42] for row in env.observation_evidence)


def test_expected_calendar_prevents_unrecorded_gap():
    tape, decisions = synthetic_tape()
    with pytest.raises(ValueError, match="reference sessions"):
        NextOpenPortfolioEnv(
            tape,
            decisions.delete(41),
            period_start=decisions[40],
            period_end=decisions[44],
            lookback=3,
        )


def test_pending_order_cannot_fill_in_the_next_split():
    tape, decisions = synthetic_tape(us_holidays=["2024-03-11"])
    start = decisions.get_loc(pd.Timestamp("2024-03-11T06:30Z"))
    env = environment(tape, decisions, start=start, end=start + 2)
    env.reset()
    _, _, _, truncated, info = env.step(np.array([-20, 20, -20], dtype=float))
    assert truncated and not info["execution_complete"]
    assert info["pending_markets"] == ["US"]
    assert all(e.get("asset") != "USA" for e in info["execution_events"])


def test_simultaneous_sell_proceeds_and_proportional_buy_cash():
    tape, decisions = synthetic_tape()
    kr = tape.assets["KR"]
    together = MarketTape({"A": kr, "B": kr, "C": kr}, tape.sessions)
    book = PortfolioExecution(
        together, [100] * 3, 1.0, [1, 0, 0, 0], commission_rate=0.01, slippage_rate=0.0
    )
    book.submit([0, 0.25, 0.75, 0], decisions[40], 1.0)
    _, cost = book.settle_due(decisions[41])
    nav, weights = book.mark([100] * 3)
    assert nav == pytest.approx(1 - cost)
    assert weights == pytest.approx([0, 0.25, 0.75, 0])


@pytest.mark.leakage
def test_assumed_clock_is_not_reported_as_actual_availability():
    dates = pd.DatetimeIndex(["2024-01-02 06:30Z"])
    assumed = dates + pd.Timedelta(hours=1)
    quotes = PointInTimeQuotes(pd.Series([100.0], index=dates), assumed, timing_status="assumed")
    with pytest.raises(ValueError, match="no quote available"):
        quotes.latest(dates[0])
    evidence = quotes.latest(assumed[0]).evidence()
    assert evidence == {
        "reference_at": dates[0],
        "available_at": None,
        "assumed_usable_at": assumed[0],
    }
