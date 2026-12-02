"""학습 중 Safe-Guard 관찰 모드(#205): 학습 환경만 종료하지 않고 평가는 기존 한도를 쓴다."""

from robo_advisor.rl.evaluation import evaluation_env_config
from robo_advisor.rl.training import EnvironmentConfig, _make_env, training_env_config
from tests.test_next_open_input import recipe  # noqa: F401


def test_default_training_keeps_the_safeguard():
    config = EnvironmentConfig(mdd_limit=0.15)
    assert config.training_safeguard == "terminate"
    assert training_env_config(config) is config


def test_observe_only_relaxes_training_episodes():
    config = EnvironmentConfig(mdd_limit=0.15, training_safeguard="observe")
    assert training_env_config(config).mdd_limit == 1.0
    assert evaluation_env_config(config).mdd_limit == 0.15


def test_next_open_training_and_evaluation_limits(tmp_path, recipe):  # noqa: F811
    from robo_advisor.ops.ppo_preflight import check_inputs
    from robo_advisor.rl.training import load_training_dataset
    from tests.test_next_open_input import convert

    root, spec = convert(tmp_path, recipe)
    checked = check_inputs(spec, root)
    config = checked.config.model_copy(
        update={"data": checked.config.data.model_copy(update={"dataset_dir": root / "native"})}
    )
    dataset = load_training_dataset(config.data)
    env_config = config.env.model_copy(update={"training_safeguard": "observe"})
    train = _make_env(dataset, training_env_config(env_config), 0)
    evaluate = _make_env(dataset, evaluation_env_config(env_config), 0)
    try:
        assert train.unwrapped._limit == 1.0
        assert evaluate.unwrapped._limit == config.env.mdd_limit < 1.0
    finally:
        train.close()
        evaluate.close()


def test_experiment_preflights_accept_the_switch():
    from scripts.make_experiment_preflights import OVERRIDABLE

    assert "env.training_safeguard" in OVERRIDABLE
