"""scripts/rebind_derived_serving.py: 기존 명세는 그대로 두고 파생 서빙 정책으로 재변환·재등록안을 만든다."""

import json

import pytest
import yaml

from robo_advisor.data.research_source_use import DERIVED_SERVING_POLICY, POLICY_SCOPES
from robo_advisor.ops.ppo_preflight import sha256
from scripts.rebind_derived_serving import rebind
from tests.test_next_open_input import academic_audit, convert, recipe, write  # noqa: F401

APPROVAL = "https://github.com/team-broke/Robo-Advisor/pull/157"


def local_academic_baseline(tmp_path, recipe):  # noqa: F811
    policy = json.loads((tmp_path / "policy.json").read_bytes())
    tape = json.loads((tmp_path / "tape.json").read_bytes())
    policy["fx_max_age_days"] = tape["fx_max_age_days"] = 14
    recipe["execution_tape"] = write(tmp_path, "tape.json", tape)
    recipe["evaluation_policy"] = write(tmp_path, "policy.json", dict(policy, status="draft"))
    recipe["source_audit"] = write(tmp_path, "audit.json", academic_audit(tmp_path))
    _, spec = convert(tmp_path, recipe)
    registry = tmp_path / "registry.yaml"
    entry = {
        "dataset_id": spec["dataset_id"],
        "source_use_policy": "local_academic_unverified_v1",
        "review_ref": "https://github.com/team-broke/Robo-Advisor/pull/155",
        "allowed_train_start": "2022-01-01T00:00:00+09:00",
        "allowed_train_end": "2023-01-01T00:00:00+09:00",
        "file_sha256": {name: d["sha256"] for name, d in spec["dataset"].items()},
        "preflight_spec_sha256": "0" * 64,
        "limitations": ["fixture"],
    }
    registry.write_text(yaml.safe_dump({"schema_version": 1, "research_datasets": [entry]}))
    return registry


@pytest.mark.leakage
def test_rebind_keeps_original_inputs_and_proposes_derived_registry(tmp_path, recipe):  # noqa: F811
    registry = local_academic_baseline(tmp_path, recipe)
    originals = {
        name: sha256((tmp_path / name).read_bytes())
        for name in ("audit.json", "policy.json", "recipe.json")
    }

    report = rebind(
        tmp_path / "recipe.json",
        tmp_path / "rebound",
        approval_ref=APPROVAL,
        evaluation_policy=tmp_path / "policy.json",
        registry=registry,
    )

    assert report["technical_status"] == "passed"
    assert report["source_use_policy"] == DERIVED_SERVING_POLICY
    # 가격·일정이 같으므로 PPO 입력 파일 해시는 등록값과 같아야 한다.
    assert report["input_hashes_match_registry"] is True and report["mismatched_files"] == []
    proposal = report["registry_proposal"]
    assert proposal["source_use_policy"] == DERIVED_SERVING_POLICY
    assert proposal["review_ref"] == APPROVAL
    assert proposal["preflight_spec_sha256"] == sha256(
        (tmp_path / "rebound/preflight.json").read_bytes()
    )

    rights = json.loads((tmp_path / "rebound/source_audit.json").read_bytes())["source_use"]
    for key, value in POLICY_SCOPES[DERIVED_SERVING_POLICY].items():
        assert rights[key] == value
    policy = json.loads((tmp_path / "rebound/evaluation_policy.json").read_bytes())
    assert policy["status"] == "approved" and policy["approval_ref"] == APPROVAL
    # 기존 명세 묶음은 바뀌지 않는다.
    assert {name: sha256((tmp_path / name).read_bytes()) for name in originals} == originals

    with pytest.raises(FileExistsError):
        rebind(
            tmp_path / "recipe.json",
            tmp_path / "again",
            approval_ref=APPROVAL,
            evaluation_policy=tmp_path / "policy.json",
            registry=registry,
        )


def test_rebind_rejects_untrusted_approval_reference(tmp_path, recipe):  # noqa: F811
    registry = local_academic_baseline(tmp_path, recipe)
    with pytest.raises(ValueError, match="approval_ref"):
        rebind(
            tmp_path / "recipe.json",
            tmp_path / "rebound",
            approval_ref="https://example.com/ok",
            evaluation_policy=tmp_path / "policy.json",
            registry=registry,
        )
    assert not (tmp_path / "rebound").exists()
