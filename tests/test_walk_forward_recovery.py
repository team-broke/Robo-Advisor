"""Verify the regional experiment's drawdown exit and recovery rules."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts.run_walk_forward_recovery import COOLDOWN_DECISIONS, RecoveryRegime


def recovery_state():
    env = object.__new__(RecoveryRegime)
    env.safeguard = True
    env.peak = env.full_peak = 1.0
    env.nav = 0.84
    env.at = pd.Timestamp("2022-01-03", tz="UTC")
    env.decision_count = 0
    env.stopped_at = None
    env.guard_events = []
    env.daily = SimpleNamespace(book=SimpleNamespace(pending={}))
    env.cash_target = np.array([0.0, 1.0])
    env.current_weights = np.array([0.9, 0.1])
    env.short_trend = pd.Series(-0.01, index=[env.at])
    return env


def test_pending_execution_delays_but_does_not_cancel_cash_exit():
    env = recovery_state()
    env.daily.book.pending["US"] = object()

    assert env._order(None) is None
    assert env.guard_events == [("exit", env.at.isoformat())]
    assert not env.liquidation_submitted

    env.daily.book.pending.clear()
    np.testing.assert_array_equal(env._order(None), env.cash_target)
    assert env._order(None) is None


def test_reentry_requires_cooldown_cash_positive_trend_and_scheduled_order():
    env = recovery_state()
    target = np.array([1.0, 0.0])
    np.testing.assert_array_equal(env._order(target), env.cash_target)
    env.short_trend.loc[env.at] = 0.01
    env.current_weights = env.cash_target
    assert env._order(target) is None

    env.decision_count = COOLDOWN_DECISIONS + 1
    env.current_weights = np.array([0.2, 0.8])
    assert env._order(target) is None

    env.current_weights = env.cash_target
    env.short_trend.loc[env.at] = -0.01
    assert env._order(target) is None

    env.short_trend.loc[env.at] = 0.01
    assert env._order(None) is None
    np.testing.assert_array_equal(env._order(target), target)
    assert env.guard_events == [("exit", env.at.isoformat()), ("reentry", env.at.isoformat())]
    assert env.stopped_at is None
    assert env.peak == env.nav

    # The original high-water mark is retained for the reward, but a new safe-guard
    # episode starts from the reentry NAV and does not immediately stop again.
    assert env.full_peak == 1.0
    np.testing.assert_array_equal(env._order(target), target)


def test_relative_trend_targets_only_use_available_returns(monkeypatch):
    from scripts import run_walk_forward_recovery as runner

    dates = pd.bdate_range("2020-01-01", periods=140, tz="UTC")
    columns = ["SPY", "KODEX_200", "IEF", "TIP", "GLD"]
    source = pd.DataFrame(0.0, index=dates, columns=columns)
    source["SPY"] = 0.002
    first = dates.to_series().groupby(dates.strftime("%Y-%m")).head(1).index[1:]
    at = first[-2]
    proposals = {date: np.zeros((3, len(columns) + 1)) for date in first}
    mvo = {date: np.full(len(columns), 1 / len(columns)) for date in first}
    monkeypatch.setattr(
        runner, "build_signals", lambda _: (pd.DataFrame(index=dates), proposals, {}, mvo)
    )

    def compute(returns):
        execution = SimpleNamespace(frames=lambda: (returns,))
        return runner.recovery_signals(execution, trend_modes=True)[1]

    changed = source.copy()
    changed.loc[at:, "KODEX_200"] = 0.09
    before = compute(source)
    after = compute(changed)
    np.testing.assert_allclose(before[at], after[at])
    np.testing.assert_allclose(before[at].sum(axis=1), np.ones(len(runner.TREND_MODES)))
    fast = before[at][runner.TREND_MODES.index("fast_trend")]
    assert fast[0] > fast[1]
    assert np.all(before[at] >= 0)
