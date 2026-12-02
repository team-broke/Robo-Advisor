"""보상·seed만 바꾼 실험 preflight가 기술 검사를 통과하고 다른 설정은 기준과 같은지 확인한다."""

import json

import pytest

from robo_advisor.ops.ppo_preflight import check_inputs, sha256
from scripts.make_experiment_preflights import main, make_variants, variant_config
from tests.test_next_open_input import convert, recipe  # noqa: F401


def test_variants_change_only_reward_and_seed(tmp_path, recipe):  # noqa: F811
    root, spec = convert(tmp_path, recipe)
    base = root / "preflight.json"
    base_seed = check_inputs(spec, root).config.seed
    seeds = [base_seed, base_seed + 1]
    rows = make_variants(base, ["return", "sharpe"], seeds)

    assert len(rows) == 4 and len({row["sha256"] for row in rows}) == 4
    assert all(row["technical_status"] == "passed" for row in rows)
    # 기준 조합은 새 파일 없이 기준 preflight를 그대로 쓴다.
    reused = [row for row in rows if row["preflight"] == "preflight.json"]
    assert len(reused) == 1 and reused[0]["sha256"] == sha256(base.read_bytes())

    for row in rows:
        variant = json.loads((root / row["preflight"]).read_text())
        assert {k: v for k, v in variant.items() if k != "training_config"} == {
            k: v for k, v in spec.items() if k != "training_config"
        }
        effective = check_inputs(variant, root).config
        assert effective.env.reward_variant.value == row["reward"]
        assert effective.seed == row["seed"]


def test_unknown_reward_is_rejected(tmp_path, recipe):  # noqa: F811
    root, _ = convert(tmp_path, recipe)
    with pytest.raises(ValueError):
        make_variants(root / "preflight.json", ["unknown"], [1])


def test_variant_config_refuses_other_changes():
    base = {"seed": 1, "env": {"reward_variant": "return", "lookback": 20}}
    assert variant_config(base, "sharpe", 2)["env"]["lookback"] == 20
    assert base["env"]["reward_variant"] == "return"


def test_budget_overrides_change_only_listed_keys(tmp_path, recipe):  # noqa: F811
    root, spec = convert(tmp_path, recipe)
    base = check_inputs(spec, root).config
    overrides = {
        "total_timesteps": 1_000_000,
        "validation.eval_freq": 25_000,
        "checkpoint.save_freq": 250_000,
    }
    (row,) = make_variants(root / "preflight.json", ["return"], [base.seed], overrides, "1m")
    # 기준 조합이어도 예산을 바꾸면 새 파일을 만든다.
    assert row["preflight"] == f"preflight-return-s{base.seed}-1m.json"
    assert row["technical_status"] == "passed"
    effective = check_inputs(json.loads((root / row["preflight"]).read_text()), root).config
    assert effective.total_timesteps == 1_000_000
    assert effective.validation.eval_freq == 25_000
    assert effective.checkpoint.save_freq == 250_000
    assert effective.env == base.env and effective.ppo == base.ppo and effective.seed == base.seed


def test_only_budget_keys_can_be_overridden():
    base = {"seed": 1, "env": {"reward_variant": "return", "lookback": 20}}
    with pytest.raises(ValueError, match="may be overridden"):
        variant_config(base, "return", 1, {"ppo.learning_rate": 1e-4})


def test_short_architecture_preserves_other_parameters(tmp_path, recipe):  # noqa: F811
    root, spec = convert(tmp_path, recipe)
    base = check_inputs(spec, root).config
    (row,) = make_variants(
        root / "preflight.json",
        ["return"],
        [base.seed],
        {"total_timesteps": 25_000, "validation.eval_freq": 2_500},
        "arch32-25k",
        short_arch_width=32,
    )
    assert row["technical_status"] == "passed"
    variant = json.loads((root / row["preflight"]).read_bytes())
    assert {key: value for key, value in variant.items() if key != "training_config"} == {
        key: value for key, value in spec.items() if key != "training_config"
    }
    cfg = check_inputs(variant, root).config
    assert cfg.ppo.net_arch.pi == cfg.ppo.net_arch.vf == [32, 32]
    assert cfg.ppo.model_dump(exclude={"net_arch"}) == base.ppo.model_dump(exclude={"net_arch"})
    assert cfg.validation.evaluate_initial and cfg.validation.eval_freq == 2_500
    assert cfg.total_timesteps == 25_000
    assert cfg.env == base.env and cfg.checkpoint == base.checkpoint


def test_env_options_can_be_overridden(tmp_path, recipe):  # noqa: F811
    root, spec = convert(tmp_path, recipe)
    base = check_inputs(spec, root).config
    overrides = {"env.action_mode": "tilt", "env.max_tilt": 0.02, "env.trade_band": 0.02}
    (row,) = make_variants(
        root / "preflight.json", ["excess_return"], [base.seed], overrides, "tilt"
    )
    assert row["technical_status"] == "passed"
    effective = check_inputs(json.loads((root / row["preflight"]).read_text()), root).config
    assert effective.env.action_mode == "tilt"
    assert effective.env.max_tilt == 0.02 and effective.env.trade_band == 0.02
    assert effective.env.reward_variant.value == "excess_return"
    assert effective.ppo == base.ppo and effective.total_timesteps == base.total_timesteps


def test_cli_combines_short_architecture_and_environment_options(tmp_path, recipe):  # noqa: F811
    root, spec = convert(tmp_path, recipe)
    base = check_inputs(spec, root).config
    main(
        [
            str(root / "preflight.json"),
            "--rewards",
            "excess_return",
            "--seeds",
            str(base.seed),
            "--tag",
            "arch32-tilt",
            "--short-arch-width",
            "32",
            "--set",
            "total_timesteps=25000",
            "--set",
            "validation.eval_freq=2500",
            "--set",
            "env.action_mode=tilt",
            "--set",
            "env.max_tilt=0.02",
            "--set",
            "env.trade_band=0.02",
        ]
    )
    path = root / f"preflight-excess_return-s{base.seed}-arch32-tilt.json"
    variant = json.loads(path.read_bytes())
    assert {key: value for key, value in variant.items() if key != "training_config"} == {
        key: value for key, value in spec.items() if key != "training_config"
    }
    checked = check_inputs(variant, root)
    assert checked.result["technical_status"] == "passed"
    cfg = checked.config
    assert cfg.ppo.net_arch.pi == cfg.ppo.net_arch.vf == [32, 32]
    assert cfg.total_timesteps == 25_000
    assert cfg.validation.evaluate_initial and cfg.validation.eval_freq == 2_500
    assert cfg.env.action_mode == "tilt"
    assert cfg.env.max_tilt == 0.02 and cfg.env.trade_band == 0.02
    assert cfg.env.reward_variant.value == "excess_return"


def test_lookback_and_lambda_can_be_overridden(tmp_path, recipe):  # noqa: F811
    root, spec = convert(tmp_path, recipe)
    base = check_inputs(spec, root).config
    overrides = {"env.penalty_lambda": 2.0}
    (row,) = make_variants(root / "preflight.json", ["mdd_penalty"], [base.seed], overrides, "l2")
    assert row["technical_status"] == "passed"
    effective = check_inputs(json.loads((root / row["preflight"]).read_text()), root).config
    assert (
        effective.env.penalty_lambda == 2.0 and effective.env.reward_variant.value == "mdd_penalty"
    )
    assert effective.env.lookback == base.env.lookback and effective.ppo == base.ppo
