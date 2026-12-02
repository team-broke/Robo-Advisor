import numpy as np
import pandas as pd
import pytest

from robo_advisor.experiments.ppo_bottleneck import RewardMoments
from scripts.run_reward_state_ablation import (
    ARMS,
    _evaluate,
    make_env,
    paired_sharpe,
    synthetic_tapes,
)


@pytest.fixture(scope="module")
def tape():
    return synthetic_tapes(108, "2002-01-02", 80)


@pytest.mark.leakage
def test_history_is_realized_through_last_step_and_resets(tape):
    market, _, dates = tape
    with make_env(market, dates, ARMS["C"]) as env:
        x, _ = env.reset()
        np.testing.assert_array_equal(x[-22:], np.zeros(22))
        observed = []
        for count in range(1, 24):
            x, _, terminated, _, info = env.step(np.zeros(3))
            assert not terminated
            observed.append(info["portfolio_log_return"] * 100)
            np.testing.assert_allclose(x[-2 - min(count, 20) : -2], observed[-20:])
            assert x[-2] == min(count, 20)
            assert x[-1] == info["safeguard"]["drawdown"]
            assert env.observation_space.contains(x)
        x, _ = env.reset()
        np.testing.assert_array_equal(x[-22:], np.zeros(22))


def test_arms_keep_base_sharpe_accounting_and_safeguard(tape):
    market, _, dates = tape
    action = np.array([2.0, 1.0, -2.0])
    with (
        make_env(market, dates, ARMS["A"]) as a,
        make_env(market, dates, ARMS["B"]) as b,
        make_env(market, dates, ARMS["C"]) as c,
        make_env(market, dates, ARMS["D"]) as d,
    ):
        base_obs, _ = a.env.reset()
        obs, _ = a.reset()
        np.testing.assert_array_equal(obs, base_obs)
        for env in (b, c, d):
            env.reset()
        moments = RewardMoments()
        for _ in range(30):
            baseline = a.step(action)
            for env in (b, c, d):
                step = env.step(action)
                width = len(baseline[0])
                np.testing.assert_array_equal(step[0][:width], baseline[0])
                assert step[2:4] == baseline[2:4]
                assert step[4]["safeguard"] == baseline[4]["safeguard"]
                for field in ("nav", "cost", "portfolio_log_return"):
                    assert step[4][field] == baseline[4][field]
                if env is not d:
                    assert step[1] == baseline[1]
                else:
                    value = step[4]["portfolio_log_return"]
                    assert step[1] == moments.reward(value, "differential_sharpe")
                    moments.update(value)
                    np.testing.assert_allclose(
                        step[0][-3:],
                        [100 * moments.mean, 10_000 * moments.second, min(moments.count, 20)],
                    )


def test_dsr_honors_minimum_variance_and_clip():
    flat = RewardMoments()
    for _ in range(25):
        flat.update(0.002)
    assert flat.reward(0.03, "differential_sharpe") == 0
    variable = RewardMoments()
    for sign in (-1, 1) * 10:
        variable.update(sign * 0.001)
    assert variable.reward(0.2, "differential_sharpe") == 10
    assert variable.reward(-0.2, "differential_sharpe") == -10


@pytest.mark.leakage
def test_market_proxy_requires_the_exact_validation_schedule(tape):
    market, _, dates = tape
    with make_env(market, dates, ARMS["A"]) as env:
        _, info = env.reset()
        decisions = dates[dates >= info["timestamp"]]
        wrong_index = pd.Series(0.0, index=decisions[:-1])
        with pytest.raises(ValueError, match="fixed schedule"):
            _evaluate(env, decisions, wrong_index)


def test_incomplete_seeds_are_visible_and_never_averaged():
    stats = {"A": [{"seed": 42, "trained": {"sharpe": 1.0}}], "B": [{"seed": 42, "trained": {}}]}
    stats["C"] = stats["D"] = stats["B"]
    assert paired_sharpe(stats)["B_minus_A"] == {
        "by_seed": {42: None},
        "mean": None,
        "sample_std": None,
    }
