import numpy as np
import pandas as pd
import pytest

from robo_advisor.rl.environment import PortfolioEnv
from robo_advisor.rl.factor_beta import FACTOR_REWARD_WEIGHT, factor_beta_panel


def _returns():
    rng = np.random.default_rng(196)
    return pd.DataFrame(
        rng.normal(0.0005, 0.015, (210, 3)),
        index=pd.bdate_range("2007-01-01", periods=210, tz="UTC"),
        columns=["A", "B", "C"],
    )


@pytest.mark.leakage
def test_beta_uses_only_pairs_ending_before_decision():
    returns = _returns()
    cutoff = 145
    betas, scores = factor_beta_panel(returns)
    changed = returns.copy()
    changed.iloc[cutoff:] *= -2
    other_betas, other_scores = factor_beta_panel(changed)
    np.testing.assert_array_equal(betas[: cutoff + 1], other_betas[: cutoff + 1])
    np.testing.assert_array_equal(scores[:cutoff], other_scores[:cutoff])
    np.testing.assert_allclose(scores.sum(axis=1), 0, atol=1e-12)
    assert np.count_nonzero(betas[cutoff]) > 0


def test_factor_modes_preserve_accounting_and_isolate_reward():
    returns = _returns()
    panel = factor_beta_panel(returns)
    envs = [
        PortfolioEnv(
            returns,
            returns * 0 + 50,
            returns * 0,
            n_assets=3,
            lookback=100,
            factor_beta_mode=mode,
            factor_panel=None if mode == "off" else panel,
        )
        for mode in ("off", "observe", "reward")
    ]
    observations = [env.reset()[0] for env in envs]
    np.testing.assert_array_equal(observations[0], observations[1][:-9])
    np.testing.assert_array_equal(observations[1], observations[2])
    action = np.array([0.3, 1.0, 0.0, -1.0])
    base, observe, shaped = [env.step(action) for env in envs]
    assert all(
        env.observation_space.contains(row[0]) for env, row in zip(envs, (base, observe, shaped))
    )
    assert base[1] == observe[1]
    assert base[4]["nav"] == observe[4]["nav"] == shaped[4]["nav"]
    assert shaped[1] == pytest.approx(
        base[1] + FACTOR_REWARD_WEIGHT * (shaped[4]["weights"][:-1] @ panel[1][99])
    )
