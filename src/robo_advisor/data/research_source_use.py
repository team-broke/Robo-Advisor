"""Source-use evidence for local academic PPO research."""

import re

LOCAL_ACADEMIC_POLICY = "local_academic_unverified_v1"
# 원천은 재배포하지 않고, 모델이 계산한 파생 결과(비중·집계 지표·곡선·SHAP·태그 요약)만
# 비상업 대학 연구 서비스에서 공개할 수 있다(#156). 원천 이용 근거는 여전히 미확인이다.
DERIVED_SERVING_POLICY = "academic_derived_serving_unverified_v1"
DERIVED_OUTPUTS_ONLY = "derived_outputs_only"
# 정책별로 원천 감사가 정확히 기록해야 하는 허용 범위. 변환기·preflight·학습 게이트가 함께 쓴다.
POLICY_SCOPES = {
    LOCAL_ACADEMIC_POLICY: {
        "scope": "local_noncommercial_academic",
        "redistribution_allowed": False,
        "public_serving_allowed": False,
    },
    DERIVED_SERVING_POLICY: {
        "scope": "noncommercial_academic_service",
        "redistribution_allowed": False,
        "public_serving_allowed": DERIVED_OUTPUTS_ONLY,
    },
}
ACADEMIC_POLICIES = frozenset(POLICY_SCOPES)
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_STATUSES = {"confirmed", "unverified", "prohibited"}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def source_use_evidence(audit):
    rights = audit.get("source_use", {})
    if not isinstance(rights, dict):
        raise ValueError("invalid source-use evidence")
    status = rights.get("status")
    sources = rights.get("sources", {})
    if not isinstance(sources, dict) or any(not isinstance(row, dict) for row in sources.values()):
        raise ValueError("invalid per-source use evidence")
    if status == "prohibited" or any(row.get("status") == "prohibited" for row in sources.values()):
        raise ValueError("a source explicitly prohibits this use")
    return rights, status, sources


def source_use_policy(audit, assets, lineage_sha256):
    """Return the required registry policy without conferring any provider rights."""
    rights, status, sources = source_use_evidence(audit)
    if audit.get("status") == "failed":
        raise ValueError("The source audit has unresolved failures")
    if audit.get("source_lineage_sha256") != lineage_sha256:
        raise ValueError("source-use evidence must be bound to the source lineage SHA-256")
    if status == "confirmed" and _text(rights.get("review_ref")):
        if any(row.get("status") != "confirmed" for row in sources.values()):
            raise ValueError("confirmed source-use claims conflict with per-source evidence")
        if "policy" in rights:
            raise ValueError("confirmed source use does not require an unverified-source policy")
        return None
    policy = rights.get("policy")
    if status != "unverified" or policy not in POLICY_SCOPES:
        raise ValueError("Research PPO source-use rights have not been confirmed")
    expected = POLICY_SCOPES[policy]
    # True·1처럼 값만 같은 다른 타입을 막기 위해 타입까지 같아야 한다.
    if audit.get("status") != "unverified" or any(
        type(rights.get(key)) is not type(value) or rights.get(key) != value
        for key, value in expected.items()
    ):
        raise ValueError("unverified sources must match the noncommercial research policy scope")
    if (
        set(sources) != set(assets) | {"FX"}
        or not any(row.get("status") == "unverified" for row in sources.values())
        or any(
            row.get("status") not in _STATUSES
            or not _text(row.get("source_ref"))
            or not isinstance(row.get("acquisition_sha256"), str)
            or not _DIGEST.fullmatch(row["acquisition_sha256"])
            for row in sources.values()
        )
    ):
        raise ValueError(
            "every asset and FX require source-use status, provenance and acquisition SHA-256"
        )
    return policy
