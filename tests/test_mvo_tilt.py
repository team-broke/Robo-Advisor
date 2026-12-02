"""MVO 출발점 기울기 행동(#199): 행동 0이면 그달 MVO 비중이고, 기울기는 음수 없이 합 1을 지킨다."""

import numpy as np
import pandas as pd
import pytest

from robo_advisor.baselines.mvo import markowitz_panel, monthly_markowitz_panel
from robo_advisor.rl.environment import target_weights_from_logits
from tests.test_environment import frames, make_env
from tests.test_mvo_observation import returns_history
from tests.test_next_open_input import recipe  # noqa: F401


def test_zero_action_keeps_the_base_and_tilts_stay_feasible():
    base = np.array([0.4, 0.4, 0.2, 0.0])
    assert np.allclose(
        target_weights_from_logits(np.zeros(5), 4, "mvo_tilt", 0.05, base), [*base, 0]
    )
    target = target_weights_from_logits(np.array([-20, 20, 0, -20, 0.0]), 4, "mvo_tilt", 0.1, base)
    assert target[-1] == 0 and np.isclose(target.sum(), 1) and (target >= 0).all()
    assert target[1] > base[1] and target[3] == 0
    with pytest.raises(ValueError, match="requires base"):
        target_weights_from_logits(np.zeros(5), 4, "mvo_tilt", 0.05)


def test_monthly_panel_holds_the_month_start_weights():
    returns = returns_history(rows=70)
    returns.index = pd.date_range("2024-01-10", periods=70, freq="D", tz="UTC")
    rows = returns.index[40:]
    panel = monthly_markowitz_panel(returns, rows, lookback=20)
    month = returns.index.tz_convert("Asia/Seoul").to_period("M")
    row_month = rows.tz_convert("Asia/Seoul").to_period("M")
    for period in row_month.unique():
        first = returns.index[month == period][0]
        expected = markowitz_panel(returns, pd.DatetimeIndex([first]), lookback=20)[0]
        assert np.allclose(panel[row_month == period], expected)


def test_environment_targets_the_base_for_a_zero_action():
    index = frames()[0].index
    base = np.tile([[0.7, 0.3]], (len(index), 1))
    env = make_env(action_mode="mvo_tilt", max_tilt=0.1, mvo_base=base)
    env.reset(seed=0)
    assert np.allclose(env.target_weights(np.zeros(3)), [0.7, 0.3, 0.0])
    with pytest.raises(ValueError, match="requires action_mode"):
        make_env(mvo_base=base)


def test_next_open_environment_builds_the_monthly_base(tmp_path, recipe):  # noqa: F811
    from robo_advisor.ops.ppo_preflight import check_inputs
    from robo_advisor.rl.training import _make_env, load_training_dataset
    from tests.test_next_open_input import convert

    root, spec = convert(tmp_path, recipe)
    checked = check_inputs(spec, root)
    config = checked.config.model_copy(
        update={"data": checked.config.data.model_copy(update={"dataset_dir": root / "native"})}
    )
    dataset = load_training_dataset(config.data)
    env_config = config.env.model_copy(update={"action_mode": "mvo_tilt", "max_tilt": 0.05})
    env = _make_env(dataset, env_config, 0)
    try:
        env.reset(seed=0)
        target = env.unwrapped.target_weights(np.zeros(len(dataset.returns.columns) + 1))
        assert np.isclose(target.sum(), 1) and target[-1] == 0
    finally:
        env.close()
