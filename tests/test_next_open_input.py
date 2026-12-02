"""Contract regression fixtures only. No training, external sources or market estimates."""

import json

import numpy as np
import pandas as pd
import pytest

from robo_advisor.backtest.comparison import save_comparison
from robo_advisor.backtest.next_open_comparison import compare_next_open
from robo_advisor.data.research_source_use import (
    DERIVED_OUTPUTS_ONLY,
    DERIVED_SERVING_POLICY,
    LOCAL_ACADEMIC_POLICY,
    POLICY_SCOPES,
)
from robo_advisor.features.dataset import TEAM12_ASSETS
from robo_advisor.features.next_open_input import convert_next_open
from robo_advisor.ops.ppo_preflight import check_inputs, execution_period, json_bytes, sha256
from robo_advisor.ops.ppo_reproducibility import pack_run
from robo_advisor.rl.market_execution import ENVIRONMENT_VERSION
from robo_advisor.rl.training import _make_env, load_training_dataset
from robo_advisor.rl import training_gate
from robo_advisor.rl.training_gate import authorize_research
from robo_advisor.rl.validation import split_validation
from tests.test_market_execution import local


def write(root, path, data):
    content = json_bytes(data)
    (root / path).write_bytes(content)
    return {"path": path, "sha256": sha256(content)}


@pytest.fixture
def recipe(tmp_path):
    def quotes(index, values, field, lag=0):
        return [
            {
                "reference_at": at.isoformat(),
                field: (at + pd.Timedelta(minutes=lag)).isoformat(),
                "value": float(value),
            }
            for at, value in zip(index, values)
        ]

    days = pd.bdate_range("2022-01-03", periods=352)
    dates = local(days, "Asia/Seoul", 15, 30)
    tape = {
        "version": ENVIRONMENT_VERSION,
        "asset_order": list(TEAM12_ASSETS),
        "decisions": [at.isoformat() for at in dates[1:]],
        "assets": {},
        "sessions": {},
        "fx_direction": "KRW_per_USD",
        "fx_max_age_days": 7,
    }
    for market, zone, start, close in (
        ("KRX", "Asia/Seoul", (9, 0), (15, 30)),
        ("US", "America/New_York", (9, 30), (16, 0)),
    ):
        tape["sessions"][market] = [
            {"open_at": at.isoformat(), "close_at": end.isoformat()}
            for at, end in zip(local(days, zone, *start), local(days, zone, *close))
        ]
    for i, asset in enumerate(TEAM12_ASSETS):
        domestic = i >= 10
        market = "KRX" if domestic else "US"
        clock = tape["sessions"][market]
        opening, closing = (
            pd.DatetimeIndex([pd.Timestamp(row[field]) for row in clock])
            for field in ("open_at", "close_at")
        )
        prices = (
            100 + i + np.arange(len(closing)) * 0.01 + np.sin(np.arange(len(closing)) / (i + 2))
        )
        tape["assets"][asset] = {
            "market": market,
            "currency": "KRW" if domestic else "USD",
            "closes": {
                "timing_status": "verified",
                "price_basis": "split_adjusted_price_only",
                "rows": quotes(closing, prices, "available_at", 5),
            },
            "opens": {
                "timing_status": "verified",
                "price_basis": "split_adjusted_price_only",
                "rows": quotes(opening, prices, "available_at"),
            },
        }
    tape["fx"] = {
        "timing_status": "assumed",
        "rows": quotes(
            dates - pd.Timedelta(hours=2), np.full(len(days), 1200), "assumed_usable_at", 30
        ),
    }
    bounds = (dates[34], dates[275], dates[315], dates[-1] + pd.Timedelta(days=1))
    bounds = [at.isoformat() for at in bounds]
    lineage = write(
        tmp_path,
        "lineage.json",
        {
            "dataset_kind": "experimental_real",
            "asset_order": list(TEAM12_ASSETS),
            "training_approved": False,
        },
    )
    audit = {
        "status": "unverified",
        "training_approved": False,
        "source_lineage_sha256": lineage["sha256"],
        "source_use": {"status": "confirmed", "review_ref": "test fixture only"},
    }
    calendar = write(
        tmp_path,
        "calendar.json",
        {
            "schema_version": 1,
            "source": "test fixture",
            "status": "unverified",
            "start": bounds[0],
            "end": bounds[-1],
            "evaluation_at": [at.isoformat() for at in dates[34:]],
        },
    )
    return {
        "window_id": "W2",
        "dataset_id": "unregistered-fixture",
        "lineage": lineage,
        "calendar": calendar,
        "source_audit": write(tmp_path, "audit.json", audit),
        "evaluation_policy": write(
            tmp_path,
            "policy.json",
            {
                "schema_version": 1,
                "version": "test-policy",
                "status": "approved",
                "approval_ref": "test fixture only",
                "calendar_sha256": calendar["sha256"],
                "execution_model": ENVIRONMENT_VERSION,
                "assumed_sources": ["FX"],
            },
        ),
        "training_config": write(
            tmp_path,
            "config.json",
            {
                "device": "cpu",
                "total_timesteps": 100000,
                "env": {"lookback": 4, "min_episode_steps": 10},
                "data": {
                    "dataset_dir": "native",
                    "train_start": bounds[0],
                    "train_end": dates[314].isoformat(),
                },
                "validation": {"start": bounds[1]},
            },
        ),
        "periods": [
            dict(name=name, start=start, end=end)
            for name, start, end in zip(("train", "validation", "test"), bounds, bounds[1:])
        ],
        "execution_tape": write(tmp_path, "tape.json", tape),
    }


def convert(tmp_path, recipe):
    write(tmp_path, "recipe.json", recipe)
    output = tmp_path / "derived"
    convert_next_open(tmp_path / "recipe.json", output)
    return output, json.loads((output / "preflight.json").read_bytes())


@pytest.mark.leakage
def test_conversion_pins_tape_and_uses_first_in_partition_decision(tmp_path, recipe):
    root, spec = convert(tmp_path, recipe)
    checked = check_inputs(spec, root)
    assert checked.result["technical_status"] == "passed", checked.result
    assert checked.result["source_status"] == "unverified"
    assert checked.result["training_approved"] is False
    config = checked.config.model_copy(
        update={
            "data": checked.config.data.model_copy(update={"dataset_dir": root / "native"}),
        }
    )
    limited = load_training_dataset(config.data)
    assert limited.file_sha256 == checked.dataset.file_sha256
    train, validation = split_validation(limited, config.validation.start, config.env.lookback)
    for dataset in (train, validation):
        env = _make_env(dataset, config.env.model_copy(update={"random_start": False}), 0)
        try:
            obs, info = env.reset(seed=0)
            assert info["environment_version"] == ENVIRONMENT_VERSION
            assert obs.shape == (97,)
            if dataset is validation:
                assert info["timestamp"] == pd.Timestamp(config.validation.start)
        finally:
            env.close()
    with pytest.raises(ValueError, match="absent from the reviewed research registry"):
        authorize_research(config, root / "preflight.json")
    test = checked.periods[-1]
    subset = execution_period(checked.dataset, pd.Timestamp(test.start), pd.Timestamp(test.end), 4)
    assert subset.returns.index[3] == pd.Timestamp(test.start)
    # Train 진단처럼 시작은 인덱스(UTC)에서, 끝은 서울 시각 문자열에서 와도 같은 구간이어야 한다.
    index = checked.dataset.returns.index
    seoul_end = pd.Timestamp(test.end).tz_convert("Asia/Seoul")
    mixed = execution_period(
        checked.dataset, index[index >= pd.Timestamp(test.start)][0], seoul_end, 4
    )
    assert mixed.returns.index.equals(subset.returns.index)


@pytest.mark.leakage
def test_comparison_uses_identical_test_transitions_without_training(tmp_path, recipe):
    root, spec = convert(tmp_path, recipe)
    checked = check_inputs(spec, root)

    class FixedPolicy:
        def predict(self, observation, deterministic=True):
            return np.zeros(13), None

    result = compare_next_open(
        checked, FixedPolicy(), validation_history=[{"timesteps": 500, "score": 0.3}]
    )
    assert result.manifest["strategy_dates_match"]
    assert not result.manifest["comparable"]
    paths = result.tables["daily_returns"]
    assert list(paths.groupby("strategy").size()) == [36, 36, 36]
    assert paths.groupby("strategy").return_start.first().nunique() == 1
    fills = result.tables["rebalance_history"].dropna(subset=["execution_at"])
    assert (fills.execution_at > fills.order_at).all()
    generalization = result.tables["generalization_metrics"].set_index("period")
    assert generalization.scope.to_dict() == {
        "train": "in_sample",
        "validation": "model_selection",
        "test": "held_out",
    }
    assert generalization.rows.to_dict() == {"train": 237, "validation": 39, "test": 36}
    assert result.tables["train_test_gap"].iloc[0].sharpe == pytest.approx(
        generalization.at["test", "sharpe"] - generalization.at["train", "sharpe"]
    )
    assert result.tables["test_regime_metrics"].observed_transitions.sum() == 36
    assert result.tables["validation_history"].score.tolist() == [0.3]
    saved = save_comparison(result, tmp_path / "saved")
    assert json.loads((saved / "manifest.json").read_text())["kind"] == "checkpoint_inference"
    stamped = pd.read_csv(saved / "strategy_metrics.csv")
    assert set(stamped.policy_version) == {result.manifest["policy_version"]}
    paths = result.tables["generalization_nav"]
    for period in checked.periods:
        transitions = paths[paths.period.eq(period.name)]
        assert transitions.return_start.min() >= pd.Timestamp(period.start)
        assert transitions.return_end.max() < pd.Timestamp(period.end)


def test_unconfirmed_rights_leave_no_conversion_output(tmp_path, recipe):
    audit = json.loads((tmp_path / "audit.json").read_bytes())
    audit["source_use"] = {"status": "unverified"}
    recipe["source_audit"] = write(tmp_path, "audit.json", audit)
    with pytest.raises(ValueError, match="rights have not been confirmed"):
        convert(tmp_path, recipe)
    assert not (tmp_path / "derived").exists()


def academic_audit(tmp_path, policy=LOCAL_ACADEMIC_POLICY):
    audit = json.loads((tmp_path / "audit.json").read_bytes())
    audit["source_use"] = {
        "status": "unverified",
        "policy": policy,
        **POLICY_SCOPES[policy],
        "sources": {
            source: {
                "source_ref": f"fixture/{source}",
                "acquisition_sha256": sha256(source.encode()),
                "status": "confirmed" if source == "FX" else "unverified",
            }
            for source in (*TEAM12_ASSETS, "FX")
        },
    }
    return audit


@pytest.mark.leakage
@pytest.mark.parametrize("use_policy", [LOCAL_ACADEMIC_POLICY, DERIVED_SERVING_POLICY])
def test_academic_source_evidence_passes_technical_checks_but_requires_review(
    tmp_path, recipe, monkeypatch, use_policy
):
    policy = json.loads((tmp_path / "policy.json").read_bytes())
    policy["fx_max_age_days"] = 14
    tape = json.loads((tmp_path / "tape.json").read_bytes())
    tape["fx_max_age_days"] = 14
    recipe["execution_tape"] = write(tmp_path, "tape.json", tape)
    recipe["evaluation_policy"] = write(tmp_path, "policy.json", dict(policy, status="draft"))
    recipe["source_audit"] = write(tmp_path, "audit.json", academic_audit(tmp_path, use_policy))
    root, spec = convert(tmp_path, recipe)
    checked = check_inputs(spec, root)
    assert checked.result["technical_status"] == "passed", checked.result
    assert checked.result["source_status"] == "unverified"
    assert checked.result["status"] == "blocked"
    assert checked.result["source_use_policy"] == use_policy
    assert checked.result["training_approved"] is False

    config = checked.config.model_copy(
        update={"data": checked.config.data.model_copy(update={"dataset_dir": root / "native"})}
    )
    registry = tmp_path / "registry.json"
    monkeypatch.setattr(training_gate, "RESEARCH_REGISTRY", registry)
    pin = root / "preflight.json"
    write(tmp_path, registry.name, {"schema_version": 1, "research_datasets": []})
    with pytest.raises(ValueError, match="absent from the reviewed research registry"):
        authorize_research(config, pin)
    entry = {
        "dataset_id": spec["dataset_id"],
        "file_sha256": checked.dataset.file_sha256,
        "allowed_train_start": config.data.train_start.isoformat(),
        "allowed_train_end": config.data.train_end.isoformat(),
        "review_ref": "https://github.com/team-broke/Robo-Advisor/pull/153",
        "limitations": ["isolated test fixture registry"],
        "preflight_spec_sha256": sha256(pin.read_bytes()),
    }
    registry_data = {"schema_version": 1, "research_datasets": [entry]}
    write(tmp_path, registry.name, registry_data)
    with pytest.raises(ValueError, match="does not authorize this source-use policy"):
        authorize_research(config, pin)
    # 다른 연구 정책으로 등록된 항목은 이 입력을 허용하지 않는다.
    other = DERIVED_SERVING_POLICY if use_policy == LOCAL_ACADEMIC_POLICY else LOCAL_ACADEMIC_POLICY
    entry["source_use_policy"] = other
    write(tmp_path, registry.name, registry_data)
    with pytest.raises(ValueError, match="does not authorize this source-use policy"):
        authorize_research(config, pin)
    entry["source_use_policy"] = use_policy
    write(tmp_path, registry.name, registry_data)
    with pytest.raises(ValueError, match="requires an approved evaluation policy"):
        authorize_research(config, pin)

    policy_path = spec["evaluation_policy"]["path"]
    spec["evaluation_policy"] = write(root, policy_path, policy)
    entry["preflight_spec_sha256"] = write(root, pin.name, spec)["sha256"]
    write(tmp_path, registry.name, registry_data)
    auth, _ = authorize_research(config, pin)
    assert auth["training_approved"] is False
    assert auth["source_use_policy"] == use_policy
    assert auth["redistribution_allowed"] is False
    expected_serving = False if use_policy == LOCAL_ACADEMIC_POLICY else DERIVED_OUTPUTS_ONLY
    assert auth["public_serving_allowed"] == expected_serving
    with pytest.raises(ValueError, match="bars handoff bundles"):
        pack_run(spec, root, tmp_path / "handoff")
    assert not (tmp_path / "handoff").exists()


@pytest.mark.parametrize("age_days", [None, 14, 15])
def test_local_academic_fx_age_limit_requires_matching_policy(tmp_path, recipe, age_days):
    recipe["source_audit"] = write(tmp_path, "audit.json", academic_audit(tmp_path))
    policy = json.loads((tmp_path / "policy.json").read_bytes())
    policy["fx_max_age_days"] = age_days
    recipe["evaluation_policy"] = write(tmp_path, "policy.json", policy)
    with pytest.raises(ValueError, match="FX age limit must match the tape"):
        convert(tmp_path, recipe)
    assert not (tmp_path / "derived").exists()


def test_academic_run_cannot_be_repackaged_with_confirmed_source_evidence(tmp_path, recipe):
    root, spec = convert(tmp_path, recipe)
    spec["training_manifest"] = write(
        root,
        "run.json",
        {
            "input_gate": {
                "source_use_policy": LOCAL_ACADEMIC_POLICY,
                "redistribution_allowed": False,
            }
        },
    )
    with pytest.raises(ValueError, match="training authorization bars handoff bundles"):
        pack_run(spec, root, tmp_path / "handoff")
    assert not (tmp_path / "handoff").exists()


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("prohibited", "explicitly prohibits"),
        ("confirmed_with_prohibition", "explicitly prohibits"),
        ("failed", "unresolved failures"),
        ("public_serving", "match the noncommercial research policy scope"),
        ("missing_fx", "every asset and FX"),
        ("unbound_lineage", "must be bound to the source lineage"),
    ],
)
def test_local_academic_conversion_rejects_ineligible_sources(tmp_path, recipe, defect, message):
    audit = academic_audit(tmp_path)
    rights = audit["source_use"]
    if defect in {"prohibited", "confirmed_with_prohibition"}:
        rights["sources"][TEAM12_ASSETS[0]]["status"] = "prohibited"
        if defect == "confirmed_with_prohibition":
            rights.update(status="confirmed", review_ref="fixture only")
    elif defect == "failed":
        audit["status"] = "failed"
    elif defect == "public_serving":
        rights["public_serving_allowed"] = True
    elif defect == "missing_fx":
        del rights["sources"]["FX"]
    else:
        audit["source_lineage_sha256"] = "0" * 64
    recipe["source_audit"] = write(tmp_path, "audit.json", audit)
    with pytest.raises(ValueError, match=message):
        convert(tmp_path, recipe)
    assert not (tmp_path / "derived").exists()


@pytest.mark.leakage
def test_assumed_clock_cannot_be_relabelled_verified(tmp_path, recipe):
    tape = json.loads((tmp_path / "tape.json").read_bytes())
    tape["fx"]["timing_status"] = "verified"
    recipe["execution_tape"] = write(tmp_path, "tape.json", tape)
    with pytest.raises(ValueError, match="actual and assumed"):
        convert(tmp_path, recipe)


def test_recovered_closes_cannot_be_mixed_with_incompatible_opens(tmp_path, recipe):
    tape = json.loads((tmp_path / "tape.json").read_bytes())
    tape["assets"]["KTB10Y"]["opens"]["price_basis"] = "total_return_adjusted"
    recipe["execution_tape"] = write(tmp_path, "tape.json", tape)
    with pytest.raises(ValueError, match="execution open and close price bases differ"):
        convert(tmp_path, recipe)


@pytest.mark.parametrize("short", [False, True])
def test_registry_binds_the_entire_next_open_preflight(tmp_path, recipe, monkeypatch, short):
    if short:
        config_path = recipe["training_config"]["path"]
        raw = json.loads((tmp_path / config_path).read_bytes())
        raw["total_timesteps"] = 25_000
        raw["validation"].update(eval_freq=2500, evaluate_initial=True)
        recipe["training_config"] = write(tmp_path, config_path, raw)
    root, spec = convert(tmp_path, recipe)
    checked = check_inputs(spec, root)
    assert checked.result["technical_status"] == "passed"
    config = checked.config.model_copy(
        update={
            "data": checked.config.data.model_copy(update={"dataset_dir": root / "native"}),
        }
    )
    pin = root / "preflight.json"
    entry = {
        "dataset_id": spec["dataset_id"],
        "file_sha256": checked.dataset.file_sha256,
        "allowed_train_start": config.data.train_start.isoformat(),
        "allowed_train_end": config.data.train_end.isoformat(),
        "review_ref": "https://github.com/team-broke/Robo-Advisor/pull/153",
        "limitations": ["isolated test fixture registry"],
    }
    registry = tmp_path / "registry.json"
    monkeypatch.setattr(training_gate, "RESEARCH_REGISTRY", registry)
    write(tmp_path, registry.name, {"schema_version": 1, "research_datasets": [entry]})
    with pytest.raises(ValueError, match="require a preflight SHA-256"):
        authorize_research(config, pin)
    if short:
        entry["preflight_spec_sha256"] = "0" * 64
        write(tmp_path, registry.name, {"schema_version": 1, "research_datasets": [entry]})
        with pytest.raises(ValueError, match="preflight SHA-256 differs"):
            authorize_research(config, pin)
    entry["preflight_spec_sha256"] = sha256(pin.read_bytes())
    write(tmp_path, registry.name, {"schema_version": 1, "research_datasets": [entry]})
    result, _ = authorize_research(config, pin)
    assert result["training_approved"] is False
    pin.write_bytes(pin.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="preflight SHA-256 differs"):
        authorize_research(config, pin)


def test_registry_accepts_only_listed_experiment_preflights(tmp_path, recipe, monkeypatch):
    """보상·seed만 다른 실험 preflight 여러 개를 같은 데이터셋 항목에 목록으로 등록한다."""
    root, spec = convert(tmp_path, recipe)
    checked = check_inputs(spec, root)
    config = checked.config.model_copy(
        update={
            "data": checked.config.data.model_copy(update={"dataset_dir": root / "native"}),
        }
    )
    pin = root / "preflight.json"
    entry = {
        "dataset_id": spec["dataset_id"],
        "file_sha256": checked.dataset.file_sha256,
        "allowed_train_start": config.data.train_start.isoformat(),
        "allowed_train_end": config.data.train_end.isoformat(),
        "review_ref": "https://github.com/team-broke/Robo-Advisor/pull/153",
        "limitations": ["isolated test fixture registry"],
    }
    registry = tmp_path / "registry.json"
    monkeypatch.setattr(training_gate, "RESEARCH_REGISTRY", registry)
    other = "0" * 64

    def register(pins):
        write(
            tmp_path,
            registry.name,
            {"schema_version": 1, "research_datasets": [{**entry, "preflight_spec_sha256": pins}]},
        )

    register([other, sha256(pin.read_bytes())])
    result, _ = authorize_research(config, pin)
    assert result["training_approved"] is False
    register([other])
    with pytest.raises(ValueError, match="preflight SHA-256 differs"):
        authorize_research(config, pin)
    for invalid in ([], [other, other], [other, "not-a-digest"], {"a": other}):
        register(invalid)
        with pytest.raises(ValueError, match="require a preflight SHA-256"):
            authorize_research(config, pin)


@pytest.mark.parametrize(
    ("policy", "field", "value"),
    [
        # 파생 서빙 정책도 원천 재배포·전체 공개는 허용하지 않는다.
        (DERIVED_SERVING_POLICY, "public_serving_allowed", True),
        (DERIVED_SERVING_POLICY, "public_serving_allowed", False),
        (DERIVED_SERVING_POLICY, "redistribution_allowed", True),
        (DERIVED_SERVING_POLICY, "scope", "local_noncommercial_academic"),
        # 로컬 정책에 파생 서빙 범위를 섞어 기록할 수 없다.
        (LOCAL_ACADEMIC_POLICY, "public_serving_allowed", DERIVED_OUTPUTS_ONLY),
        (LOCAL_ACADEMIC_POLICY, "scope", "noncommercial_academic_service"),
        # 값만 같은 다른 타입(0 == False)은 받지 않는다.
        (LOCAL_ACADEMIC_POLICY, "redistribution_allowed", 0),
    ],
)
def test_academic_policies_require_their_exact_scope(tmp_path, recipe, policy, field, value):
    audit = academic_audit(tmp_path, policy)
    audit["source_use"][field] = value
    recipe["source_audit"] = write(tmp_path, "audit.json", audit)
    with pytest.raises(ValueError, match="match the noncommercial research policy scope"):
        convert(tmp_path, recipe)
    assert not (tmp_path / "derived").exists()


def test_unknown_academic_policy_is_not_confirmed(tmp_path, recipe):
    audit = academic_audit(tmp_path)
    audit["source_use"]["policy"] = "public_unverified_v1"
    recipe["source_audit"] = write(tmp_path, "audit.json", audit)
    with pytest.raises(ValueError, match="rights have not been confirmed"):
        convert(tmp_path, recipe)


def test_derived_serving_run_still_cannot_be_repackaged_with_source_data(tmp_path, recipe):
    root, spec = convert(tmp_path, recipe)
    spec["training_manifest"] = write(
        root,
        "run.json",
        {
            "input_gate": {
                "source_use_policy": DERIVED_SERVING_POLICY,
                "redistribution_allowed": False,
                "public_serving_allowed": DERIVED_OUTPUTS_ONLY,
            }
        },
    )
    with pytest.raises(ValueError, match="training authorization bars handoff bundles"):
        pack_run(spec, root, tmp_path / "handoff")
    assert not (tmp_path / "handoff").exists()


def test_comparison_reads_short_research_configs_like_training(tmp_path, recipe):
    """#180: 비교 경로도 학습과 같은 연구 문맥으로 짧은 예산 설정을 읽는다."""
    from robo_advisor.backtest.next_open_comparison import research_training_config
    from robo_advisor.rl.training import TrainingConfig

    raw = json.loads((tmp_path / recipe["training_config"]["path"]).read_bytes())
    raw["total_timesteps"] = 25_000
    raw["validation"].update(eval_freq=2500, evaluate_initial=True)
    with pytest.raises(ValueError, match="total_timesteps must be >= 100000"):
        TrainingConfig.model_validate(raw)
    assert research_training_config(raw).total_timesteps == 25_000
    # 학습 전 검증이 없으면 연구 문맥이어도 짧은 예산은 여전히 거부한다.
    raw["validation"]["evaluate_initial"] = False
    with pytest.raises(ValueError, match="total_timesteps must be >= 100000"):
        research_training_config(raw)


@pytest.mark.leakage
def test_historical_w2_borrows_context_without_advancing_training_start(tmp_path, recipe):
    from robo_advisor.data.next_open_assets import W2_HISTORICAL_ASSETS, W2_HISTORICAL_DATASETS
    from robo_advisor.rl.training import load_training_dataset

    def read(key):
        return json.loads((tmp_path / recipe[key]["path"]).read_bytes())

    def update(key, value):
        recipe[key] = write(tmp_path, recipe[key]["path"], value)

    tape, calendar, config, policy, audit, lineage = map(
        read,
        (
            "execution_tape",
            "calendar",
            "training_config",
            "evaluation_policy",
            "source_audit",
            "lineage",
        ),
    )
    recipe["dataset_id"] = W2_HISTORICAL_DATASETS["2008"]
    tape["asset_order"] = lineage["asset_order"] = list(W2_HISTORICAL_ASSETS)
    tape["assets"]["KODEX_200"] = tape["assets"].pop("KODEX_200TR")
    del tape["assets"]["KTB10Y"]
    calendar["evaluation_at"] = calendar["evaluation_at"][3:]
    calendar["start"] = config["data"]["train_start"] = recipe["periods"][0]["start"] = calendar[
        "evaluation_at"
    ][0]
    update("execution_tape", tape)
    update("calendar", calendar)
    update("training_config", config)
    update("lineage", lineage)
    policy["calendar_sha256"] = recipe["calendar"]["sha256"]
    audit["source_lineage_sha256"] = recipe["lineage"]["sha256"]
    update("evaluation_policy", policy)
    update("source_audit", audit)

    output, spec = convert(tmp_path, recipe)
    checked = check_inputs(spec, output)
    assert checked.result["technical_status"] == "passed"
    assert checked.result["assets"] == list(W2_HISTORICAL_ASSETS)

    data = checked.config.data.model_copy(update={"dataset_dir": output / "native"})
    loaded = load_training_dataset(data, lookback=checked.config.env.lookback)
    assert loaded.returns.index[3] == pd.Timestamp(calendar["start"])
    assert loaded.returns.index[-1] == pd.Timestamp(config["data"]["train_end"])

    spec["dataset_id"] = "unregistered-fixture"
    rejected = check_inputs(spec, output).result
    assert rejected["technical_status"] == "failed"
    assert "registered asset order" in rejected["reasons"][0]["detail"]
