"""W2(또는 다른 next-open 연구 입력)를 파생 결과 서빙 정책으로 다시 변환하고 재등록안을 만든다 (#156).

기존 변환 명세 묶음(recipe.json + lineage·source_audit·calendar·evaluation_policy·training_config·
execution_tape)은 바꾸지 않는다. 새 원천 감사·승인 평가 정책·명세를 옆에 따로 쓰고, 새 출력 폴더로
변환한 뒤 다음을 확인한다.

1. 원천 감사의 ``source_use``를 ``academic_derived_serving_unverified_v1`` 범위로 바꾼다(원천별 기록 유지).
2. 평가 정책을 ``status=approved``와 ``approval_ref``로 승인한 사본을 만든다.
3. ``convert_next_open``으로 변환하고 preflight 기술 검사를 다시 실행한다.
4. 변환된 PPO 입력 파일 해시가 허용 목록에 이미 등록된 해시와 같은지 대조한다(가격·일정은 그대로여야 한다).
5. 허용 목록 갱신안(YAML 조각)을 출력한다. **허용 목록 파일은 수정하지 않는다.** 등록은 리뷰 PR로 한다.

    python scripts/rebind_derived_serving.py SRC/recipe.json approved-W2-derived \\
        --approval-ref https://github.com/team-broke/Robo-Advisor/pull/157

원천 가격·테이프를 담은 출력 폴더는 저장소 밖 로컬에만 두고 재배포하지 않는다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import re
import sys

import yaml

from robo_advisor.data.research_source_use import DERIVED_SERVING_POLICY, POLICY_SCOPES
from robo_advisor.features.next_open_input import convert_next_open
from robo_advisor.ops.ppo_preflight import check_inputs, json_bytes, object_json, pinned, sha256

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = ROOT / "config/research_policies/w2-h10-next-open-price-only-v2.json"
DEFAULT_REGISTRY = ROOT / "config/research_datasets.yaml"
REVIEW = re.compile(r"https://github\.com/team-broke/Robo-Advisor/(?:issues|pull)/[1-9][0-9]*\Z")
SUFFIX = "derived-serving"


def _write(directory: Path, name: str, content: bytes) -> dict:
    path = directory / name
    if path.exists():
        raise FileExistsError(path)
    path.write_bytes(content)
    return {"path": name, "sha256": sha256(content)}


def derived_audit(audit: dict) -> dict:
    """원천별 기록은 그대로 두고 이용 범위만 파생 서빙 정책으로 바꾼다."""
    rights = dict(audit.get("source_use") or {})
    if rights.get("status") != "unverified":
        raise ValueError("only unverified-source research inputs need the derived-serving policy")
    rights.update(policy=DERIVED_SERVING_POLICY, **POLICY_SCOPES[DERIVED_SERVING_POLICY])
    return {**audit, "source_use": rights}


def approved_policy(policy: dict, approval_ref: str) -> dict:
    if not REVIEW.fullmatch(approval_ref):
        raise ValueError("approval_ref must be this repository's PR or issue URL")
    return {**policy, "status": "approved", "approval_ref": approval_ref}


def registry_entry(registry: Path, dataset_id: str) -> dict:
    document = yaml.safe_load(registry.read_text(encoding="utf-8")) or {}
    for entry in document.get("research_datasets") or []:
        if entry.get("dataset_id") == dataset_id:
            return entry
    raise LookupError(f"{dataset_id} is not in {registry}")


def rebind(
    recipe_path: Path,
    output: Path,
    *,
    approval_ref: str,
    evaluation_policy: Path = DEFAULT_POLICY,
    registry: Path = DEFAULT_REGISTRY,
) -> dict:
    recipe_path = recipe_path.resolve(strict=True)
    source = recipe_path.parent
    recipe = object_json(recipe_path.read_bytes())

    audit = object_json(pinned(source, recipe["source_audit"]))
    policy = object_json(evaluation_policy.read_bytes())
    new = dict(recipe)
    new["source_audit"] = _write(
        source, f"source_audit.{SUFFIX}.json", json_bytes(derived_audit(audit))
    )
    new["evaluation_policy"] = _write(
        source,
        f"evaluation-policy.{SUFFIX}.approved.json",
        json_bytes(approved_policy(policy, approval_ref)),
    )
    new_recipe = source / f"recipe.{SUFFIX}.json"
    _write(source, new_recipe.name, json_bytes(new))

    output = convert_next_open(new_recipe, output)
    spec_bytes = (output / "preflight.json").read_bytes()
    checked = check_inputs(object_json(spec_bytes), output).result
    entry = registry_entry(registry, recipe["dataset_id"])
    actual = {
        name: descriptor["sha256"]
        for name, descriptor in object_json(spec_bytes)["dataset"].items()
    }
    expected = entry["file_sha256"]
    mismatched = sorted(
        name for name in set(actual) | set(expected) if actual.get(name) != expected.get(name)
    )

    proposal = {
        **entry,
        "source_use_policy": checked.get("source_use_policy"),
        "review_ref": approval_ref,
        "preflight_spec_sha256": sha256(spec_bytes),
    }
    return {
        "output": str(output),
        "technical_status": checked["technical_status"],
        "source_status": checked["source_status"],
        "source_use_policy": checked.get("source_use_policy"),
        "input_hashes_match_registry": not mismatched,
        "mismatched_files": mismatched,
        "preflight_spec_sha256": proposal["preflight_spec_sha256"],
        "registry_proposal": proposal,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("recipe", type=Path, help="기존 변환 명세(recipe.json)")
    parser.add_argument("output", type=Path, help="새로 만들 변환 출력 폴더(없어야 함)")
    parser.add_argument("--approval-ref", required=True, help="평가 정책 승인 PR/Issue URL")
    parser.add_argument("--evaluation-policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    args = parser.parse_args(argv)
    report = rebind(
        args.recipe,
        args.output,
        approval_ref=args.approval_ref,
        evaluation_policy=args.evaluation_policy,
        registry=args.registry,
    )
    proposal = report.pop("registry_proposal")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\n# config/research_datasets.yaml 갱신안 (리뷰 PR로 반영)")
    print(yaml.safe_dump([proposal], allow_unicode=True, sort_keys=False))
    stale = [line for line in proposal.get("limitations", []) if "public serving" in line.lower()]
    if stale:
        print(
            "한계(limitations)에 기존 정책의 공개 서빙 금지 문구가 남아 있습니다. "
            "PR에서 파생 결과 서빙 범위에 맞게 고쳐 주세요: " + " / ".join(stale),
            file=sys.stderr,
        )
    if platform.machine().lower() in {"arm64", "aarch64"}:
        print(
            "ARM(예: Apple Silicon)에서는 RSI·MACD 부동소수점 결과가 달라 입력 해시가 등록값과 다를 수 있습니다. "
            "재변환은 학습 PC(x86_64)에서 하세요.",
            file=sys.stderr,
        )
    if not report["input_hashes_match_registry"]:
        print(
            "입력 해시가 등록값과 다릅니다. 가격·일정이 바뀌었는지 확인하고 재등록 범위를 팀과 다시 검토하세요.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
