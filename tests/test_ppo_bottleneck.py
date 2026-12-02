import numpy as np
import pandas as pd
import pytest

from robo_advisor.experiments.ppo_bottleneck import (
    RewardMoments,
    action_attribution,
    lagged_factor_score,
    monthly_ics,
    reward_trace,
)
from robo_advisor.experiments.ppo_bottleneck_control import KnownSignal, _score


def test_tilt_scaling_and_inclusive_trade_band():
    logits = [[1, -1, 17], [0, 0, 0]]
    holds = [[0.5, 0.5, 0], [0.5, 0.5, 0]]
    report = action_attribution(logits, holds, bands=(0.0, 0.01))
    normal = report["tilt_div20"]
    large = report["tilt_div1_clipped"]
    assert large["l1_from_equal_risky"]["mean"] == pytest.approx(
        20 * normal["l1_from_equal_risky"]["mean"]
    )
    assert normal["band_suppression_rate"] == {"0.0": 0.0, "0.01": 1.0}
    assert large["band_suppression_rate"]["0.01"] == 0.5


def test_reward_floor_and_candidate_warmup():
    trace = reward_trace([0, 0, 0.001])
    assert trace["sharpe_denominator_floor_hits"] == 1
    assert trace["rewards"]["sharpe"]["max_abs"] == pytest.approx(100_000)
    assert trace["rewards"]["differential_sharpe"]["max_abs"] == 0
    moments = RewardMoments()
    for ret in [0.01, -0.01] * 10:
        moments.update(ret)
    assert moments.reward(0.02, "differential_sharpe") == pytest.approx(2)
    assert moments.reward(0.02, "mean_variance") == pytest.approx(0.01)
    assert moments.count == 20


@pytest.mark.leakage
def test_monthly_forward_label_does_not_cross_boundary():
    index = pd.date_range("2023-12-01", periods=120, freq="D", tz="UTC")
    returns = pd.DataFrame([[0.001, 0.003, -0.001]] * len(index), index=index)
    signals = returns.copy()
    start, end = index[0], pd.Timestamp("2024-02-04", tz="UTC")
    expected = monthly_ics(signals, returns, start, end)
    assert expected.tolist() == [1.0, 1.0]
    changed = returns.copy()
    changed.loc[end:] = -changed.loc[end:]
    np.testing.assert_equal(expected, monthly_ics(signals, changed, start, end))


@pytest.mark.leakage
def test_factor_score_fits_using_only_returns_known_before_decision():
    rng = np.random.default_rng(47)
    returns = pd.DataFrame(rng.normal(0, 0.01, (120, 3)))
    original = lagged_factor_score(returns)
    revised = returns.copy()
    revised.iloc[91:] = revised.iloc[91:] * -6
    pd.testing.assert_frame_equal(original.iloc[:91], lagged_factor_score(revised).iloc[:91])
    assert original.iloc[90].notna().all()


@pytest.mark.leakage
def test_known_signal_winner_is_from_current_observation_and_all_labels_are_future():
    with KnownSignal(9002, "return") as env:
        obs, _ = env.reset()
        np.testing.assert_equal(obs[5:7], [int(env.signal[0] > 0), int(env.signal[0] < 0)])
        oracle = _score(env, lambda _, state: np.array([4 * state, -4 * state, -4]))
        equal = _score(env, lambda *_: np.zeros(3))
    assert oracle["complete"] and equal["complete"]
    assert oracle["winner_mean_target_weight"] > 0.99
    assert oracle["sharpe"] > equal["sharpe"]
