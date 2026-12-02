import numpy as np

from scripts.report_w2_market_exposure import DEFENSIVE, EQUITY
from scripts.run_w2_core_tilt import (
    CORE_SHARES,
    NEUTRAL,
    TIMESTEPS,
    TRADE_BAND,
    core_targets,
    promotion_gate,
    requested_target,
)


def test_core_targets_keep_full_long_only_allocation():
    assets = EQUITY + DEFENSIVE
    targets = core_targets(assets)
    assert targets.shape == (3, 12)
    np.testing.assert_allclose(targets.sum(axis=1), 1)
    assert (targets[:, :-1] > 0).all()
    assert (targets[:, -1] == 0).all()
    spy = assets.index("SPY")
    np.testing.assert_allclose(
        targets[:, spy], np.array(CORE_SHARES) / 2 + (1 - np.array(CORE_SHARES)) / len(assets)
    )


def test_same_trade_band_applies_to_neutral_and_ppo_targets():
    targets = core_targets(EQUITY + DEFENSIVE)
    held = targets[NEUTRAL]
    assert requested_target(held, held, 0.0) is held
    assert requested_target(held, held, TRADE_BAND) is None
    np.testing.assert_array_equal(requested_target(targets[0], held, TRADE_BAND), targets[0])


def test_gate_requires_both_completed_seeds_and_no_return_loss():
    fixed = {"complete": True, "sharpe": 1.0, "cumulative_return": 0.12}
    passes = {**fixed, "sharpe": 1.03, "trained_steps": TIMESTEPS}
    assert promotion_gate(fixed, [passes, passes])
    assert not promotion_gate(fixed, [passes, {**passes, "cumulative_return": 0.119}])
    assert not promotion_gate(fixed, [passes, {**passes, "trained_steps": TIMESTEPS - 1}])
    assert not promotion_gate(fixed, [passes, {**passes, "complete": False}])
