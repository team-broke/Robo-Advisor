"""학습 결과를 파생 결과만으로 내보내고 API가 체크포인트 없이 그대로 서빙하는지 확인한다."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from robo_advisor.api.app import create_app
from robo_advisor.api.lifecycle import PreloadSettings
from robo_advisor.experiments.derived_serving import attach_anova, export_derived

ASSETS = ["SPY", "IEF", "GLD"]
CHECKPOINT = "a" * 64
_STAMP = {"result_kind": "checkpoint_inference", "policy_version": "v1", "status": "unverified"}


def _csv(path, frame):
    frame.assign(**_STAMP, training_approved=False).to_csv(path, index=False)


def _metric_row(**extra):
    return {"cumulative_return": 0.1, "sharpe": 1.2, "mdd": 0.05, "var_95": 0.01, "cvar_95": 0.02,
            "alpha": np.nan, **extra}  # fmt: skip


@pytest.fixture
def run(tmp_path):
    comparison, training = tmp_path / "comparison", tmp_path / "training"
    comparison.mkdir()
    training.mkdir()
    ends = pd.date_range("2025-01-03 06:30", periods=4, freq="D", tz="UTC")
    starts = ends - pd.Timedelta(days=1)
    rows, nav = [], []
    for strategy in ("ppo", "mvo", "equal_weight"):
        weights = np.array([[0.5, 0.3, 0.1, 0.1]] * 4)
        weights[-1] = [0.2, 0.2, 0.2, 0.4]
        values = 1 + np.cumsum([0.01, -0.02, 0.01, 0.005])
        frame = pd.DataFrame(weights, columns=[*ASSETS, "CASH"])
        rows.append(
            frame.assign(return_start=starts, return_end=ends, nav=values, strategy=strategy,
                         turnover=0.1, cost=0.0, **{"return": 0.01})  # fmt: skip
        )
        nav.append(
            pd.DataFrame({"evaluation_at": [starts[0], *ends], "nav": [1.0, *values]}).assign(
                strategy=strategy
            )
        )
    _csv(comparison / "allocation_history.csv", pd.concat(rows))
    _csv(comparison / "nav_history.csv", pd.concat(nav))
    _csv(
        comparison / "strategy_metrics.csv",
        pd.DataFrame(
            [_metric_row(strategy=name, complete=True, reason="data_exhausted")
             for name in ("ppo", "mvo", "equal_weight")]  # fmt: skip
        ),
    )
    _csv(
        comparison / "generalization_metrics.csv",
        pd.DataFrame(
            [_metric_row(period=p, scope="s", complete=True, rows=3) for p in ("train", "test")]
        ),
    )
    _csv(
        comparison / "generalization_nav.csv",
        pd.DataFrame(
            {"period": "train", "return_start": starts - pd.Timedelta(days=30),
             "return_end": ends - pd.Timedelta(days=30), "nav": 1.0}  # fmt: skip
        ),
    )
    # 공개하면 안 되는 체결 가격 표. 내보내기는 이 파일을 읽지 않아야 한다.
    _csv(comparison / "rebalance_history.csv", pd.DataFrame({"price_krw": [123456.0]}))
    (comparison / "manifest.json").write_text(
        json.dumps({"kind": "checkpoint_inference", "status": "unverified",
                    "training_approved": False, "run_id": "run-1",
                    "checkpoint_sha256": CHECKPOINT})  # fmt: skip
    )
    gate = {
        "dataset_id": "w2",
        "source_use_policy": "academic_derived_serving_unverified_v1",
        "public_serving_allowed": "derived_outputs_only",
        "redistribution_allowed": False,
        "limitations": ["derived only"],
    }
    (training / "manifest.json").write_text(
        json.dumps({"run_id": "run-1", "input_gate": gate,
                    "checkpoint_sha256": {"best_model.zip": CHECKPOINT},
                    "validation": {"history": [{"timesteps": 100, "score": 0.4}]},
                    "config": {"env": {"mdd_limit": 0.15}}})  # fmt: skip
    )
    pd.DataFrame({"timesteps": [10, 10, 20], "reward_smoothed": [0.1, 0.2, 0.3]}).to_csv(
        training / "curves.csv", index=False
    )
    return comparison, training, tmp_path / "served"


def test_attach_published_anova_keeps_model_and_preserves_source_bundle(run):
    comparison, training, output = run
    training_manifest = training / "manifest.json"
    manifest = json.loads(training_manifest.read_bytes())
    manifest["input_gate"]["dataset_id"] = "team12-w2-2018-h10-next-open-price-only-v1"
    training_manifest.write_text(json.dumps(manifest))
    export_derived(comparison, training, output)
    report = Path(__file__).resolve().parents[1] / "docs" / "report"
    served = attach_anova(output, output.parent / "with-anova", report)
    pin = dict(
        line.split("=", 1)
        for line in (served / "serving.env").read_text().splitlines()
        if line.startswith("API_")
    )
    settings = PreloadSettings(
        dashboard_manifest=served / pin["API_DASHBOARD_MANIFEST"],
        dashboard_manifest_sha256=pin["API_DASHBOARD_MANIFEST_SHA256"],
        _env_file=None,
    )
    with TestClient(create_app(preload_settings=settings)) as client:
        response = client.get("/dashboard/anova")
        assert response.status_code == 200
        section = response.json()
        assert section["model_id"] == CHECKPOINT
        assert [row["test_id"] for row in section["data"]["results"]] == ["1", "2"]
        assert section["data"]["results"][0]["p"] == pytest.approx(0.9089236065608344)
        assert "하락 국면이 1블록" in section["data"]["note"]
        assert client.get("/dashboard/anova/plots/anova-test-1").status_code == 200
    assert not (output / "dashboard" / "anova.json").exists()


def _settings(output):
    env = dict(
        line.split("=", 1)
        for line in (output / "serving.env").read_text().splitlines()
        if line and not line.startswith("#")
    )
    for key in ("API_POLICY_DECISIONS", "API_BACKTEST_DIR", "API_DASHBOARD_MANIFEST"):
        env[key] = str(output / env[key])
    return PreloadSettings(
        _env_file=None, **{key.removeprefix("API_").lower(): value for key, value in env.items()}
    )


def test_exported_bundle_serves_every_derived_endpoint_without_checkpoint(run):
    output = export_derived(*run)
    published = b"".join(path.read_bytes() for path in output.rglob("*") if path.is_file())
    assert b"price_krw" not in published and b"123456" not in published

    app = create_app(preload_settings=_settings(output))
    with TestClient(app) as client:
        health = client.get("/health").json()["services"]
        assert health["optimizer"] and health["backtests"] and health["dashboard"]

        latest = client.post("/optimize", json={}).json()
        assert latest["model_id"] == CHECKPOINT
        assert latest["as_of"].startswith("2025-01-06")
        assert latest["weights"]["cash_weight"] == pytest.approx(0.4)
        earlier = client.post("/optimize", json={"as_of": "2025-01-04T06:30:00Z"}).json()
        assert earlier["weights"]["cash_weight"] == pytest.approx(0.1)
        missing = client.post("/optimize", json={"as_of": "2025-01-04T07:00:00Z"})
        assert missing.status_code == 404

        test = client.get("/backtest", params={"strategy": "mvo", "window": "test"}).json()
        assert test["metrics"]["sharpe"] == pytest.approx(1.2)
        assert test["metrics"]["alpha"] is None
        train = client.get("/backtest", params={"strategy": "ppo", "window": "train"})
        assert train.status_code == 200

        performance = client.get("/dashboard/rl_performance").json()["data"]
        assert {m["strategy"] for m in performance["metrics"]} == {"ppo", "mvo", "equal_weight"}
        assert [p["step"] for p in performance["learning_curve"]] == [10, 20, 100]
        risk = client.get("/dashboard/risk_monitor").json()["data"]
        assert min(p["value"] for p in risk["drawdown"]) < 0
        assert risk["mdd_limit"] == pytest.approx(0.15)


def test_export_refuses_inputs_not_registered_for_derived_serving(run):
    comparison, training, output = run
    manifest = json.loads((training / "manifest.json").read_text())
    manifest["input_gate"]["public_serving_allowed"] = False
    (training / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="derived-output serving"):
        export_derived(comparison, training, output)
    assert not output.exists()


def test_export_refuses_comparison_from_another_checkpoint(run):
    comparison, training, output = run
    manifest = json.loads((comparison / "manifest.json").read_text())
    manifest["checkpoint_sha256"] = "b" * 64
    (comparison / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="selected checkpoint"):
        export_derived(comparison, training, output)


def test_decision_table_and_checkpoint_cannot_both_configure_the_optimizer(run, tmp_path):
    output = export_derived(*run)
    settings = _settings(output).model_copy(update={"checkpoint_path": tmp_path / "x.zip"})
    app = create_app(preload_settings=settings)
    with TestClient(app) as client:
        assert client.post("/optimize", json={}).status_code == 503


def _shap_result(tmp_path):
    from robo_advisor.explain.policy import ObservationLayout
    from robo_advisor.explain.shap_values import ShapResult, save_shap_result

    layout = ObservationLayout(ASSETS, 1)
    index = pd.date_range("2025-01-02 06:30", periods=5, freq="D", tz="UTC")
    rng = np.random.default_rng(0)
    outputs = layout.output_names
    values = {
        name: pd.DataFrame(
            rng.normal(size=(5, len(layout.feature_names))), index, layout.feature_names
        )
        for name in outputs
    }
    base = {name: 0.1 * i for i, name in enumerate(outputs)}
    predictions = pd.DataFrame({name: values[name].sum(axis=1) + base[name] for name in outputs})
    # 관측은 공개하면 안 되는 학습 입력이다. 표식 값으로 새어 나가는지 확인한다.
    observations = pd.DataFrame(987.654321, index, layout.feature_names)
    metadata = {
        "schema_version": 1,
        "model_id": CHECKPOINT,
        "assets": ASSETS,
        "lookback": 1,
        "outputs": list(outputs),
        "explained_period": "test",
        "method": "KernelSHAP",
    }
    result = ShapResult(values, base, predictions, observations, layout.feature_groups, metadata)
    return save_shap_result(result, tmp_path / "shap"), predictions


def test_shap_bundle_serves_attributions_and_targets_without_observations(run, tmp_path):
    shap_dir, predictions = _shap_result(tmp_path)
    output = export_derived(*run, shap_dir)
    published = b"".join(path.read_bytes() for path in output.rglob("*") if path.is_file())
    assert b"987.654321" not in published

    last = predictions.iloc[-1]
    expected = np.exp(last - last.max()) / np.exp(last - last.max()).sum()
    settings = _settings(output).model_copy(
        update={"shap_derived": output / "explanations" / "manifest.json"}
    )
    with TestClient(create_app(preload_settings=settings)) as client:
        assert client.get("/health").json()["services"]["explainer"]
        latest = client.post("/optimize", json={}).json()
        assert latest["as_of"] == "2025-01-06T06:30:00Z"
        assert latest["weights"]["cash_weight"] == pytest.approx(expected["CASH"])

        explained = client.post(
            "/explain", json={"asset": "GLD", "as_of": latest["as_of"], "top_k": 3}
        ).json()
        assert len(explained["contributions"]) == 3
        assert all(item["value"] is None for item in explained["contributions"])
        assert set(explained["group_contributions"]) == {
            "returns",
            "weights",
            "rsi",
            "macd",
            "risk",
        }
        missing = client.post("/explain", json={"asset": "GLD", "as_of": "2025-01-06T07:00:00Z"})
        assert missing.status_code == 404

        shap = client.get("/dashboard/shap").json()
        assert shap["data"]["output"] == expected.drop("CASH").idxmax()
        assert shap["as_of"].startswith("2025-01-06")


def test_shap_from_another_checkpoint_is_refused(run, tmp_path):
    shap_dir, _ = _shap_result(tmp_path)
    manifest = json.loads((shap_dir / "manifest.json").read_text())
    manifest["model_id"] = "c" * 64
    (shap_dir / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="another checkpoint"):
        export_derived(*run, shap_dir)
    assert not run[2].exists()
