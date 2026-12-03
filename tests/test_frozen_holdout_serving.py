"""Serving contract for research-only, date-pinned weights and SHAP."""

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from robo_advisor.api.app import create_app
from robo_advisor.api.lifecycle import PreloadSettings
from scripts.export_frozen_holdout_serving import OUTPUT_FEATURES, explain_target, write_bundle


def test_shap_candidate_target_sums_and_matches_policy():
    background = np.zeros((3, 27))
    observation = np.zeros(27)
    observation[0] = 1.0
    candidates = np.array([[0.8, 0.2], [0.2, 0.8]])

    def choose(batch):
        return (batch[:, 0] > 0.5).astype(int)

    prediction, base, attribution = explain_target(choose, observation, background, candidates)
    np.testing.assert_allclose(prediction, candidates[1])
    np.testing.assert_allclose(base, candidates[0])
    np.testing.assert_allclose(attribution[0], candidates[1] - candidates[0])
    np.testing.assert_allclose(attribution[1:], 0, atol=1e-12)


def test_historical_artifacts_keep_target_explanation_and_guard_aligned(tmp_path):
    stamp = pd.date_range("2026-01-05", periods=3, tz="UTC")
    first = np.array([0.8, 0.2])
    cash = np.array([0.0, 1.0])
    zeros = np.zeros((len(OUTPUT_FEATURES), 2))
    guard = zeros.copy()
    guard[-1] = cash - first
    targets = {
        stamp[0]: (first, first, zeros),
        stamp[1]: (cash, first, guard),
        stamp[2]: (cash, first, guard),
    }
    daily = pd.DataFrame(
        {
            "ppo": [0.01, -0.02, 0.0],
            "equal_weight": [0.01, -0.03, 0.01],
            "mvo": [0.01, -0.02, 0.0],
            "market": [0.01, -0.02, 0.02],
        },
        index=stamp,
    )
    holdings = pd.Series(cash, index=["SPY", "CASH"])
    out = tmp_path / "bundle"
    write_bundle(
        out,
        "f" * 64,
        {},
        targets,
        daily,
        holdings,
        [("exit", stamp[1].isoformat())],
        [{"steps": 256, "score": 0.12}],
        anova_report=None,
        risk_tags=(),
    )
    raw = dict(line.split("=", 1) for line in (out / "serving.env").read_text().splitlines())
    env = {
        key.removeprefix("API_").lower(): out / value if not key.endswith("_SHA256") else value
        for key, value in raw.items()
    }
    with TestClient(
        create_app(preload_settings=PreloadSettings(**env, require_frozen_serving=True))
    ) as client:
        assert client.get("/ready").status_code == 200
        latest = client.post("/optimize", json={})
        assert latest.status_code == 200, latest.text
        assert latest.json()["decision_kind"] == "historical_research"
        assert latest.json()["weights"]["cash_weight"] == 1.0
        at = latest.json()["as_of"]
        explanation = client.post("/explain", json={"as_of": at, "asset": "CASH"})
        assert explanation.status_code == 200, explanation.text
        assert explanation.json()["unit"] == "target_weight"
        assert explanation.json()["base_value"] == 0.2
        assert explanation.json()["prediction"] == 1.0
        assert explanation.json()["group_contributions"]["safeguard_override"] == 0.8
        benchmark = client.get("/backtest", params={"strategy": "benchmark", "window": "test"})
        assert benchmark.status_code == 200, benchmark.text
        response = client.get("/dashboard/risk_monitor")
        assert response.status_code == 200, response.text
        assert response.json()["data"]["safeguard_events"][0]["trace_id"].startswith("holdout-exit")


def test_required_historical_services_fail_readiness_without_artifacts():
    with TestClient(
        create_app(preload_settings=PreloadSettings(require_frozen_serving=True))
    ) as client:
        assert client.get("/health").status_code == 200
        readiness = client.get("/ready")
        assert readiness.status_code == 503
        assert readiness.json()["reasons"] == ["frozen_bundle_unavailable"]
