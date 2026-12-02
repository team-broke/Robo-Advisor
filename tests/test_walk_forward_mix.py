"""Regression tests for matched monthly decisions and paired uncertainty."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import run_walk_forward_mix
from scripts.report_walk_forward_mix import paired_intervals
from scripts.run_walk_forward_mix import MonthlyMix, replay


@pytest.fixture
def monthly_env(monkeypatch):
    dates = pd.to_datetime(["2022-01-28", "2022-01-31", "2022-02-03", "2022-02-04"], utc=True)

    class Daily:
        def reset(self, seed=None):
            self.cursor = 0
            self.targets = []
            return None, {"timestamp": dates[0], "nav": 1.0}

        def step_target(self, target):
            self.targets.append(target)
            self.cursor += 1
            done = self.cursor == len(dates) - 1
            return (
                None,
                0,
                False,
                done,
                {
                    "timestamp": dates[self.cursor],
                    "nav": 1 + self.cursor / 100,
                    "execution_complete": True,
                    "reason": "data_exhausted" if done else None,
                    "turnover": 0.0,
                    "cost": 0.0,
                },
            )

    data = SimpleNamespace(
        execution=SimpleNamespace(environment=lambda *_: Daily()),
        returns=pd.DataFrame(index=dates),
        risk_tags=(),
    )
    monkeypatch.setattr(run_walk_forward_mix, "execution_period", lambda *_: data)
    signals = (
        pd.DataFrame(np.zeros((4, 4)), index=dates),
        {dates[0]: np.array([1.0, 0.0]), dates[2]: np.array([0.0, 1.0])},
        [],
    )
    return MonthlyMix(data, SimpleNamespace(lookback=1), dates[0], dates[-1], signals)


def test_shared_accounting_orders_once_per_month(monthly_env):
    daily, monthly, shares = replay(monthly_env, lambda _: 0.75)
    targets = monthly_env.daily.targets
    np.testing.assert_allclose(targets[0], [0.875, 0.125, 0.0])
    assert targets[1] is None
    np.testing.assert_allclose(targets[2], [0.125, 0.875, 0.0])
    assert len(daily) == 3
    assert shares == [0.75, 0.75]
    assert np.prod(1 + daily["return"]) == pytest.approx(1.03)
    assert sum(monthly.values()) == pytest.approx(np.log(1.03))


def test_monthly_reward_is_cost_adjusted_log_difference(monthly_env):
    _, monthly, _ = replay(monthly_env, lambda _: 1.0)
    monthly_env.baseline = monthly
    monthly_env.reset()
    _, reward, _, _, _ = monthly_env.step(0)
    assert reward == pytest.approx(0)


def test_paired_bootstrap_preserves_equal_paths_and_score_difference():
    rng = np.random.default_rng(10)
    folds = []
    for _ in range(2):
        base = rng.normal(0.001, 0.01, 100)
        folds.append(pd.DataFrame({"mvo": base, "fixed": base - 0.001, "ppo": base}))
    equal, better = paired_intervals(folds, 21, draws=500)
    assert equal == (0.0, 0.0, 0.0)
    assert 0 < better[1] < better[0] < better[2]


@pytest.mark.leakage
def test_monthly_signals_and_mvo_cannot_see_future_returns():
    rng = np.random.default_rng(196)
    idx = pd.bdate_range("2007-01-02", periods=410, tz="UTC")
    returns = pd.DataFrame(rng.normal(0.0005, 0.01, (len(idx), 4)), index=idx)
    cutoff = idx[320]
    revised = returns.copy()
    revised.loc[cutoff:] *= -4
    past_context, past_weights, _ = run_walk_forward_mix._signals(
        SimpleNamespace(frames=lambda: (returns,))
    )
    revised_context, revised_weights, _ = run_walk_forward_mix._signals(
        SimpleNamespace(frames=lambda: (revised,))
    )
    pd.testing.assert_frame_equal(past_context.loc[:cutoff], revised_context.loc[:cutoff])
    times = [at for at in past_weights if idx[252] <= at <= cutoff]
    assert times
    for at in times:
        np.testing.assert_array_equal(past_weights[at], revised_weights[at])
