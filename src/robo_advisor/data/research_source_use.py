"""Source-use evidence for local academic PPO research."""

import re

LOCAL_ACADEMIC_POLICY = "local_academic_unverified_v1"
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
    if status != "unverified" or rights.get("policy") != LOCAL_ACADEMIC_POLICY:
        raise ValueError("Research PPO source-use rights have not been confirmed")
    if audit.get("status") != "unverified" or (
        rights.get("scope") != "local_noncommercial_academic"
        or rights.get("redistribution_allowed") is not False
        or rights.get("public_serving_allowed") is not False
    ):
        raise ValueError("unverified sources must be restricted to local noncommercial research")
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
    return LOCAL_ACADEMIC_POLICY
