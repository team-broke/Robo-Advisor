"""보상·seed만 바꾼 실험 preflight가 기술 검사를 통과하고 다른 설정은 기준과 같은지 확인한다."""

import json

import pytest

from robo_advisor.ops.ppo_preflight import check_inputs, sha256
from scripts.make_experiment_preflights import make_variants, variant_config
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
        variant_config(base, "return", 1, {"env.lookback": 30})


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
