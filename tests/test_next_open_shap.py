"""next-open 체크포인트 SHAP: 재생 관측이 비교 백테스트의 결정 시각과 같은지 확인한다."""

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from robo_advisor.backtest.next_open_comparison import compare_next_open
from robo_advisor.experiments import next_open_shap
from robo_advisor.experiments.next_open_shap import explain_checkpoint
from robo_advisor.ops.ppo_preflight import check_inputs
from robo_advisor.rl.training import _make_env, load_training_dataset
from tests.test_next_open_input import convert, recipe  # noqa: F401


def test_shap_explains_the_observations_behind_test_decisions(tmp_path, recipe):  # noqa: F811
    root, spec = convert(tmp_path, recipe)
    checked = check_inputs(spec, root)
    config = checked.config.model_copy(
        update={"data": checked.config.data.model_copy(update={"dataset_dir": root / "native"})}
    )
    env = _make_env(load_training_dataset(config.data), config.env, 0)
    try:
        model = PPO("MlpPolicy", env, n_steps=8, batch_size=8, seed=0, device="cpu")
    finally:
        env.close()

    result = explain_checkpoint(
        checked, model, model_id="m" * 64, background_rows=4, nsamples=200, max_rows=3
    )
    outputs = (*checked.dataset.returns.columns, "CASH")
    assert result.outputs == outputs
    assert len(result.observations) == 3 and result.metadata["explained_period"] == "test"

    comparison = compare_next_open(checked, model).tables["allocation_history"]
    ppo = comparison[comparison.strategy.eq("ppo")]
    expected = pd.DatetimeIndex([*ppo.return_start, ppo.return_end.iloc[-1]]).tz_convert("UTC")
    assert result.observations.index.equals(expected[-3:])
    for output in outputs:
        total = result.values[output].sum(axis=1) + result.base_values[output]
        assert np.allclose(total, result.predictions[output], atol=1e-4)


def test_background_replay_ignores_the_safeguard_but_test_keeps_it(
    tmp_path, recipe, monkeypatch  # noqa: F811
):
    root, spec = convert(tmp_path, recipe)
    checked = check_inputs(spec, root)
    limits = {}
    original = next_open_shap.replay_observations

    def spy(checked_, model_, environment, period, layout):
        limits[period.name] = environment.mdd_limit
        return original(checked_, model_, environment, period, layout)

    monkeypatch.setattr(next_open_shap, "replay_observations", spy)
    config = checked.config.model_copy(
        update={"data": checked.config.data.model_copy(update={"dataset_dir": root / "native"})}
    )
    env = _make_env(load_training_dataset(config.data), config.env, 0)
    try:
        model = PPO("MlpPolicy", env, n_steps=8, batch_size=8, seed=0, device="cpu")
    finally:
        env.close()
    explain_checkpoint(
        checked, model, model_id="m" * 64, background_rows=4, nsamples=200, max_rows=1
    )
    assert limits["train"] == 1.0
    assert limits["test"] == next_open_shap.evaluation_environment(checked)[0].mdd_limit < 1.0
