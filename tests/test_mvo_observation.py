"""MVO 추천 비중 관측 옵션(#194): 기본 관측은 그대로이고, 켜면 결정 시점 비중이 끝에 붙는다."""

import numpy as np
import pandas as pd
import pytest

from robo_advisor.baselines.mvo import markowitz_panel, rolling_markowitz
from tests.test_environment import frames, make_env
from tests.test_next_open_input import recipe  # noqa: F401


def returns_history(rows=40, assets=3, seed=0):
    index = pd.date_range("2024-01-01", periods=rows, tz="UTC")
    values = np.random.default_rng(seed).normal(0.001, 0.01, (rows, assets))
    return pd.DataFrame(values, index=index, columns=[f"A{i}" for i in range(assets)])


def test_panel_matches_rolling_markowitz_and_uses_equal_weight_before_history():
    returns = returns_history()
    rows = returns.index[[5, 25, 39]]
    panel = markowitz_panel(returns, rows, lookback=20)
    assert np.allclose(panel[0], 1 / 3)  # 이전 관측 5개 < 20
    for i in (1, 2):
        expected = rolling_markowitz(returns, as_of=rows[i], lookback=20).weights.to_numpy()
        assert np.allclose(panel[i], expected)


def test_panel_ignores_the_leading_missing_return_row():
    returns = returns_history()
    returns.iloc[0] = np.nan
    panel = markowitz_panel(returns, returns.index[[30]], lookback=20)
    assert np.isclose(panel[0].sum(), 1) and np.isfinite(panel).all()


def test_default_observation_is_unchanged():
    env = make_env()
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape == (2 * (2 + 4) + 1,)


def test_mvo_observation_appends_weights_per_step():
    index = frames()[0].index
    weights = np.tile([[0.25, 0.75]], (len(index), 1))
    weights[2] = [0.6, 0.4]
    env = make_env(mvo_observation=True, mvo_weights=weights)
    obs, _ = env.reset(seed=0)  # 첫 결정은 lookback - 1 = 1번째 행
    assert obs.shape == env.observation_space.shape == (2 * (2 + 4) + 1 + 2,)
    assert np.allclose(obs[-2:], [0.25, 0.75])
    obs, *_ = env.step(np.zeros(3))
    assert np.allclose(obs[-2:], [0.6, 0.4])
    assert env.observation_space.contains(obs)


def test_mvo_weights_are_validated():
    index = frames()[0].index
    with pytest.raises(ValueError, match="requires mvo_observation"):
        make_env(mvo_weights=np.full((len(index), 2), 0.5))
    with pytest.raises(ValueError, match="finite weights"):
        make_env(mvo_observation=True, mvo_weights=np.full((len(index), 3), 0.5))


def test_next_open_environment_appends_mvo_weights(tmp_path, recipe):  # noqa: F811
    from robo_advisor.ops.ppo_preflight import check_inputs
    from robo_advisor.rl.training import _make_env, load_training_dataset
    from tests.test_next_open_input import convert

    root, spec = convert(tmp_path, recipe)
    checked = check_inputs(spec, root)
    config = checked.config.model_copy(
        update={"data": checked.config.data.model_copy(update={"dataset_dir": root / "native"})}
    )
    dataset = load_training_dataset(config.data)
    plain = _make_env(dataset, config.env, 0)
    with_mvo = _make_env(dataset, config.env.model_copy(update={"mvo_observation": True}), 0)
    try:
        assets = len(dataset.returns.columns)
        assert with_mvo.observation_space.shape[0] == plain.observation_space.shape[0] + assets
        obs, _ = with_mvo.reset(seed=0)
        assert np.isclose(obs[-assets:].sum(), 1) and (obs[-assets:] >= 0).all()
    finally:
        plain.close()
        with_mvo.close()


def test_experiment_preflights_accept_the_mvo_switch():
    from scripts.make_experiment_preflights import OVERRIDABLE, _value

    assert "env.mvo_observation" in OVERRIDABLE
    assert _value("true") is True and _value("false") is False and _value("2") == 2
