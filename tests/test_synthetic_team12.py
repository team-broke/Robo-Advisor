"""Synthetic profile post-processing and market fixture contracts."""

import numpy as np
import pytest

from robo_advisor.experiments.synthetic_allocation import LIMITS, PROFILES, RISKY, personalize
from robo_advisor.experiments.synthetic_team12 import ASSETS, REGIMES, market_fixture
from robo_advisor.explain.policy import ObservationLayout


def test_profiles_keep_sum_and_bound_risky_exposure():
    raw = np.r_[np.full(12, 0.08), 0.04]
    risks = []
    for profile in PROFILES:
        adjusted, reasons = personalize(raw, profile)
        limit, floor = LIMITS[profile]
        assert np.isclose(adjusted.sum(), 1)
        assert (adjusted >= 0).all()
        assert adjusted[-1] >= floor
        assert adjusted[RISKY].sum() <= limit + 1e-12
        risks.append(adjusted[RISKY].sum())
    assert risks == sorted(risks) and len(set(risks)) >= 4
    assert raw[-1] == 0.04
    assert personalize(raw, PROFILES[0])[0][-1] > personalize(raw, PROFILES[-1])[0][-1]


@pytest.mark.parametrize("weight", [-0.1, np.nan, np.inf])
def test_profiles_reject_invalid_weights(weight):
    raw = np.ones(13) / 13
    raw[0] = weight
    with pytest.raises(ValueError, match="long-only"):
        personalize(raw, PROFILES[0])


@pytest.mark.leakage
def test_market_fixture_has_frozen_splits_and_no_labels_in_model_frames():
    frames, features, regimes, bounds = market_fixture()
    dates = features.index
    assert features.shape == (1800, 72)
    assert tuple(frames["returns"].columns) == ASSETS
    assert len(ObservationLayout(ASSETS, 20).feature_names) == 289
    for left, right in zip(bounds, bounds[1:]):
        assert set(regimes.loc[(dates >= left) & (dates < right)]) == set(REGIMES)
    for frame in frames.values():
        assert frame.index.equals(dates)
        assert np.isfinite(frame.to_numpy()).all()
    for asset in ASSETS:
        np.testing.assert_allclose(
            np.log1p(frames["returns"][asset]), features[asset + "__log_return"]
        )
    assert market_fixture()[1].equals(features)


def test_demo_rejects_a_repinned_financial_manifest_before_loading(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from robo_advisor.experiments.synthetic_team12_delivery import local_api, write_json
    from robo_advisor.ops.ppo_preflight import sha256

    (tmp_path / "api").mkdir()
    (tmp_path / "manifests").mkdir()
    policy = tmp_path / "manifests" / "policy-manifest.json"
    write_json(policy, {"kind": "research", "training_approved": False, "assets": list(ASSETS)})
    write_json(
        tmp_path / "api" / "service.json",
        {
            "kind": "synthetic",
            "training_approved": False,
            "model_id": "0" * 64,
            "policy_manifest_sha256": sha256(policy.read_bytes()),
        },
    )

    def forbidden_load(_):
        pytest.fail("The demo must reject research manifests before loading a checkpoint")

    monkeypatch.setattr(
        "robo_advisor.experiments.synthetic_team12_delivery._load_optimizer", forbidden_load
    )
    with TestClient(local_api(tmp_path)) as client:
        assert client.get("/health").json()["services"]["optimizer"] is False
        assert client.post("/optimize", json={"as_of": "2025-01-02T06:30:00Z"}).status_code == 503
