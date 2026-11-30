import hashlib
import json
from copy import deepcopy
from math import prod, sqrt
from statistics import mean, stdev

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from robo_advisor.api.app import create_app
from robo_advisor.api.dashboard_artifacts import DashboardArtifacts
from robo_advisor.api.lifecycle import DirectoryBacktestLoader
from robo_advisor.api.services import NotFoundError, Services
from robo_advisor.backtest.comparison import ComparisonPolicy, compare_baselines, save_comparison
from robo_advisor.backtest.comparison import main as compare_cli
from robo_advisor.backtest.reporting import SEEDS, aggregate_results, save_report
from robo_advisor.backtest.reporting import main as report_cli


def _pin(path, root):
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


@pytest.fixture
def evidence():
    dates = pd.to_datetime(
        [
            "2024-12-19",
            "2024-12-20",
            "2024-12-23",
            "2024-12-24",
            "2024-12-26",
            "2024-12-27",
            "2024-12-30",
            "2025-01-02",
            "2025-01-03",
            "2025-01-06",
        ],
        utc=True,
    ) + pd.Timedelta(hours=6.5)
    returns = pd.DataFrame(
        np.random.default_rng(7).normal(0.002, 0.006, (len(dates), 3)),
        index=dates,
        columns=["A", "B", "C"],
    )
    policy = ComparisonPolicy(
        "test-policy", "include_first_session", "observe_only", "PR", "alfred", mvo_lookback=3
    )
    audit = {
        "status": "unverified",
        "metrics": {
            "fx": {"source": "alfred"},
            "sources": {name: {"return_type": "PR"} for name in ("KOSPI", "SP500")},
            "rows": [
                {
                    "evaluation_at": d.isoformat(),
                    "session_date": str(d.date()),
                    "return_start_date": str(dates[i - 1].date()) if i else None,
                    "kospi_simple_return": 0.01 * (-1) ** i if i else None,
                    "sp500_krw_simple_return": 0.006 * (-1) ** i if i else None,
                }
                for i, d in enumerate(dates)
            ],
        },
    }
    bounds = {
        "W1": (dates[4], pd.Timestamp("2024-12-31T15:00Z")),
        "W2": (pd.Timestamp("2024-12-31T15:00Z"), dates[-1] + pd.Timedelta(days=1)),
    }
    baseline = {
        window: compare_baselines(
            returns=returns,
            schedule=dates,
            benchmark_audit=audit,
            policy=policy,
            history_start=dates[0],
            test_start=start,
            test_end=end,
            commission_rate=0.00015,
            slippage_rate=0.0005,
            kind="synthetic",
        )
        for window, (start, end) in bounds.items()
    }
    runs = {}
    for i, seed in enumerate(SEEDS, 1):
        for window, source in baseline.items():
            result = deepcopy(source)
            daily = result.tables["daily_returns"]
            ppo = daily.query("strategy == 'equal_weight'").assign(strategy="ppo").copy()
            ppo["return"] = [0.02 * i, -0.012 * i, 0.028]
            result.tables["daily_returns"] = pd.concat([daily, ppo], ignore_index=True)
            result.manifest["ppo"] = {
                "seed": seed,
                "environment": {"reward_variant": "return"},
                "dataset_file_sha256": {"returns.parquet": "fixture-return-pin"},
                "provenance": {"run_id": f"{window}-{seed}"},
            }
            runs[window, seed] = result
    return baseline, runs, dates, returns, policy


def test_standalone_cli_reads_pinned_returns_and_no_checkpoint(evidence, tmp_path):
    _, _, dates, returns, policy = evidence
    returns.to_parquet(tmp_path / "returns.parquet")
    pd.DataFrame({"evaluation_at": dates}).to_csv(tmp_path / "schedule.csv", index=False)
    spec = {
        "schedule": _pin(tmp_path / "schedule.csv", tmp_path),
        "policy": vars(policy),
        "baseline": {
            "returns": _pin(tmp_path / "returns.parquet", tmp_path),
            "history_start": dates[0].isoformat(),
            "test_start": dates[4].isoformat(),
            "test_end": dates[7].isoformat(),
            "commission_rate": 0.00015,
            "slippage_rate": 0.0005,
            "kind": "synthetic",
            "currency": "KRW",
            "return_type": "PR",
        },
    }
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    out = tmp_path / "baselines"
    compare_cli(["--spec", str(path), "--root", str(tmp_path), "--output", str(out)])
    daily = pd.read_csv(out / "daily_returns.csv")
    assert set(daily.strategy) == {"mvo", "equal_weight", "benchmark"}
    assert daily.query("strategy == 'benchmark'")["return"].isna().all()
    np.testing.assert_allclose(
        daily.query("strategy == 'equal_weight'").filter(regex="^actual__").sum(axis=1),
        1,
    )
    assert not daily.training_approved.any()


def test_geometric_windows_and_seed_metrics_are_aggregated_after_calculation(evidence):
    baseline, runs, *_ = evidence
    report = aggregate_results(baseline, runs, selected_reward="return")
    actual = report["metrics"].set_index(["window", "strategy"])
    assert actual.shape == (12, 12)
    per_seed = report["metrics_by_seed"].query("window == 'W1_W2'")
    assert list(per_seed.seed) == list(SEEDS)
    assert per_seed.cumulative_return.iloc[0] == pytest.approx(
        ((1 + 0.02) * (1 - 0.012) * (1 + 0.028)) ** 2 - 1
    )
    assert actual.loc[("W1_W2", "ppo"), "cumulative_return"] == pytest.approx(
        per_seed.cumulative_return.mean()
    )
    assert actual.loc[("W1_W2", "ppo"), "sharpe"] == pytest.approx(per_seed.sharpe.mean())
    checks = report["checks"]
    assert checks["status"] == "synthetic_calculation"
    for name, metric, comparator, threshold in (
        ("sharpe_vs_equal_weight", "sharpe", "equal_weight", 0.2),
        ("sharpe_vs_market", "sharpe", "benchmark", 0.2),
        ("cumulative_vs_market", "cumulative_return", "benchmark", 0.1),
    ):
        ref = actual.loc[("W1_W2", comparator), metric]
        delta = actual.loc[("W1_W2", "ppo"), metric] - ref
        assert checks["checks"][name]["difference"] == pytest.approx(delta)
        assert checks["checks"][name]["passed"] is bool(delta >= threshold)
        assert checks["checks"][name]["seeds_passed"] == int(
            (per_seed[metric] - ref >= threshold).sum()
        )
    assert report["official_performance_decision"] == "pending_protocol_and_evidence"

    paths = [[0.02 * i, -0.012 * i, 0.028] * 2 for i in range(1, 6)]

    def sharpe(values):
        return sqrt(252) * mean(values) / stdev(values)

    independent = [sharpe(values) for values in paths]
    assert per_seed.sharpe.to_numpy() == pytest.approx(independent)
    assert actual.loc[("W1_W2", "ppo"), "mdd"] == pytest.approx(
        mean(_independent_mdd(values) for values in paths)
    )
    assert actual.loc[("W1_W2", "ppo"), "sharpe"] != pytest.approx(
        sharpe([mean(i) for i in zip(*paths)])
    )


@pytest.mark.parametrize("defect", ["window_gap", "policy", "seed", "baseline_return"])
def test_invalid_comparisons_are_rejected(evidence, defect):
    baseline, runs, *_ = evidence
    if defect == "window_gap":
        for result in [baseline["W2"], *(runs["W2", seed] for seed in SEEDS)]:
            result.manifest["requested_test"]["start"] += pd.Timedelta(hours=1)
    elif defect == "policy":
        baseline["W2"].manifest["costs"]["commission_rate"] = 0.03
    elif defect == "seed":
        runs["W2", 46].manifest["ppo"]["seed"] = 45
    elif defect == "baseline_return":
        runs["W1", 42].tables["daily_returns"].loc[0, "return"] += 0.002
    with pytest.raises(ValueError):
        aggregate_results(baseline, runs, selected_reward="return")


def test_missing_seed_blocks_overall_ppo_but_preserves_baselines(evidence):
    baseline, runs, *_ = evidence
    del runs["W2", 46]
    result = aggregate_results(baseline, runs, selected_reward="return")
    assert result["missing_runs"] == [("W2", 46)]
    assert result["checks"]["status"] == "insufficient_ppo_evidence"
    assert set(result["metrics"].query("window == 'W1_W2'").strategy) == {
        "equal_weight",
        "mvo",
        "benchmark",
    }


def test_missing_market_path_keeps_ew_check_and_no_relative_metrics(evidence):
    baseline, runs, *_ = evidence
    for result in [baseline["W2"], *(runs["W2", seed] for seed in SEEDS)]:
        daily = result.tables["daily_returns"]
        daily.loc[daily.strategy.eq("benchmark"), "return"] = np.nan
        result.manifest["benchmark_calculation"] = "incomplete"
    report = aggregate_results(baseline, runs, selected_reward="return")
    assert report["checks"]["checks"]["sharpe_vs_equal_weight"]["seeds_evaluable"] == 5
    assert report["checks"]["checks"]["sharpe_vs_market"]["passed"] is None
    assert report["checks"]["team"]["both_pass"] is None
    assert report["metrics"].query("window == 'W1_W2'").information_ratio.isna().all()


def test_pinned_cli_report_and_api_preview_contract(evidence, tmp_path):
    baseline, runs, *_ = evidence
    spec = {"schema_version": 1, "selected_reward": "return", "baselines": {}, "runs": []}
    for window, result in baseline.items():
        path = save_comparison(result, tmp_path / f"baseline-{window}") / "manifest.json"
        spec["baselines"][window] = _pin(path, tmp_path)
    for (window, seed), result in runs.items():
        path = save_comparison(result, tmp_path / f"{window}-{seed}") / "manifest.json"
        spec["runs"].append({"window": window, "seed": seed, "manifest": _pin(path, tmp_path)})
    path = tmp_path / "report.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    out = tmp_path / "report"
    report_cli(
        ["--spec", str(path), "--root", str(tmp_path), "--output", str(out), "--api-preview"]
    )
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["kind"] == "synthetic" and manifest["training_approved"] is False
    assert manifest["official_performance_decision"] == "pending_protocol_and_evidence"
    assert {"drawdown.png", "cumulative_return.png", "allocation.png"} <= manifest[
        "output_sha256"
    ].keys()
    for name, sha in manifest["output_sha256"].items():
        assert _pin(out / name, out)["sha256"] == sha
    preview = out / "api_preview"
    loader = DirectoryBacktestLoader().load(
        preview, _pin(preview / "run_manifest.json", out)["sha256"]
    )
    result = loader.get("ppo", "synthetic_W1_W2")
    assert len(result["metrics"]) == 12
    with TestClient(create_app(Services(backtests=loader)), raise_server_exceptions=False) as api:
        response = api.get("/backtest?strategy=benchmark&window=synthetic_W1_W2")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["strategy"] == "benchmark"
    assert body["window"] == "synthetic_W1_W2"
    benchmark_metrics = body["metrics"]
    assert len(benchmark_metrics) == 12
    assert benchmark_metrics["cumulative_return"] == pytest.approx(
        loader.get("benchmark", "synthetic_W1_W2")["metrics"]["cumulative_return"]
    )
    for undefined in ("alpha", "beta", "information_ratio"):
        assert benchmark_metrics[undefined] is None
    with pytest.raises(NotFoundError):
        loader.get("ppo", "W1_W2")
    assert json.loads((preview / "run_manifest.json").read_text(encoding="utf-8"))["status"] == (
        "unverified"
    )
    dashboard_manifest = preview / "dashboard_manifest.json"
    dashboard = DashboardArtifacts.load(dashboard_manifest, _pin(dashboard_manifest, out)["sha256"])
    data = dashboard.get("rl_performance")["data"]
    assert len(data["metrics"]) == 4
    assert all(point["series"].startswith("[synthetic]") for point in data["comparison"])
    assert dashboard.get("risk_monitor")["data"]["drawdown"]
    spec["runs"].append(spec["runs"][0])
    path.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate window and seed"):
        report_cli(
            ["--spec", str(path), "--root", str(tmp_path), "--output", str(tmp_path / "duplicate")]
        )
    spec["runs"].pop()
    path.write_text(json.dumps(spec), encoding="utf-8")
    (tmp_path / "W1-42" / "daily_returns.csv").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        report_cli(
            ["--spec", str(path), "--root", str(tmp_path), "--output", str(tmp_path / "bad")]
        )


def test_two_windows_without_any_ppo_result(evidence):
    baselines, _, *_ = evidence
    result = aggregate_results(baselines, {})
    assert result["metrics"].shape == (9, 14)
    assert result["checks"] == {"status": "insufficient_ppo_evidence", "checks": {}}
    assert result["metrics_by_seed"].empty
    assert len(result["missing_runs"]) == 10


@pytest.mark.leakage
def test_baseline_does_not_consume_returns_after_test_end(evidence):
    baseline, _, dates, original, policy = evidence
    returns = original.copy()
    returns.loc[dates[7] :] = 999
    result = compare_baselines(
        returns=returns,
        schedule=dates,
        benchmark_audit=None,
        policy=policy,
        history_start=dates[0],
        test_start=dates[4],
        test_end=pd.Timestamp("2024-12-31T15:00Z"),
        commission_rate=0.00015,
        slippage_rate=0.0005,
        kind="synthetic",
    )
    strategy = "strategy == 'mvo' or strategy == 'equal_weight'"
    pd.testing.assert_frame_equal(
        baseline["W1"].tables["daily_returns"].query(strategy),
        result.tables["daily_returns"].query(strategy),
    )


def _independent_mdd(returns):
    navs = [1.0, *(prod(1 + value for value in returns[:n]) for n in range(1, len(returns) + 1))]
    return max(1 - current / max(navs[: n + 1]) for n, current in enumerate(navs))


def test_compounding_charges_each_windows_entry_once_and_keeps_benchmark_free(evidence):
    baselines, _, dates, assets, _ = evidence
    report = aggregate_results(baselines, {})
    fee = 0.00015 + 0.0005
    expected, benchmark = [], []
    for window, selection in (("W1", slice(4, 7)), ("W2", slice(7, 10))):
        path = assets.loc[dates[selection]]
        # A fresh all-cash window buys equal risky weights once. No month changes inside either.
        holdings = [(1 - fee) / len(path.columns)] * len(path.columns)
        nav = 1.0
        for values in path.to_numpy():
            holdings = [position * (1 + value) for position, value in zip(holdings, values)]
            next_nav = sum(holdings)
            expected.append(next_nav / nav - 1)
            nav = next_nav
        trades = baselines[window].tables["rebalance_history"]
        assert trades.query("strategy == 'equal_weight'").cost.tolist() == pytest.approx([fee])
        assert trades.query("strategy == 'mvo'").cost.tolist() == pytest.approx([fee])
        benchmark.extend(
            (0.01 * (-1) ** i + 0.006 * (-1) ** i) / 2
            for i in range(selection.start, selection.stop)
        )
    total = report["metrics"].query("window == 'W1_W2'").set_index("strategy")
    assert total.at["equal_weight", "cumulative_return"] == pytest.approx(
        prod(1 + value for value in expected) - 1
    )
    assert total.at["equal_weight", "sharpe"] == pytest.approx(
        sqrt(252) * mean(expected) / stdev(expected)
    )
    assert total.at["equal_weight", "mdd"] == pytest.approx(_independent_mdd(expected))
    assert total.at["benchmark", "cumulative_return"] == pytest.approx(
        prod(1 + value for value in benchmark) - 1
    )
    assert total.at["benchmark", "mdd"] == pytest.approx(_independent_mdd(benchmark))


def test_mvo_uses_default_252_previous_sessions_and_only_monthly_trades():
    times = pd.bdate_range("2023-01-02", "2024-03-05", tz="UTC") + pd.Timedelta(hours=6.5)
    returns = pd.DataFrame(
        np.random.default_rng(83).normal(0.0005, 0.006, (len(times), 4)),
        index=times,
        columns=list("ABCD"),
    )
    result = compare_baselines(
        returns=returns,
        schedule=times,
        benchmark_audit=None,
        policy=ComparisonPolicy("audit", "include_first_session", "observe_only", "PR", "alfred"),
        history_start=times[0],
        test_start=times[260],
        test_end=times[-1] + pd.Timedelta(days=1),
        commission_rate=0.00015,
        slippage_rate=0.0005,
        kind="synthetic",
    )
    rebalances = result.tables["rebalance_history"]
    expected = times[260:][~times[260:].month.duplicated()]
    mvo = rebalances.query("strategy == 'mvo'")
    assert mvo.return_end.tolist() == expected.tolist()
    assert mvo.observation_count.eq(252).all()
    assert rebalances.query("strategy == 'equal_weight'").return_end.tolist() == expected.tolist()


def test_noninteger_seed_slots_and_duplicate_runs_are_rejected(evidence):
    baselines, runs, *_ = evidence
    runs["W1", 42.0] = runs.pop(("W1", 42))
    with pytest.raises(ValueError, match="seeds 42"):
        aggregate_results(baselines, runs, selected_reward="return")
    runs["W1", 42] = runs.pop(("W1", 42.0))
    runs["W1", 43].manifest["ppo"]["provenance"] = runs["W1", 42].manifest["ppo"]["provenance"]
    with pytest.raises(ValueError, match="distinct runs"):
        aggregate_results(baselines, runs, selected_reward="return")


def test_incomplete_declared_run_does_not_enter_aggregates(evidence):
    baselines, runs, *_ = evidence
    runs["W2", 46].manifest["strategy_comparison_complete"] = False
    result = aggregate_results(baselines, runs, selected_reward="return")
    assert result["incomplete_runs"] == [("W2", 46)]
    assert result["checks"]["status"] == "insufficient_ppo_evidence"
    assert not result["metrics_by_seed"].query("window == 'W1_W2'").seed.eq(46).any()


def test_research_api_preview_keeps_candidate_status_and_requires_input_pins(evidence, tmp_path):
    baselines, *_ = evidence
    for baseline in baselines.values():
        baseline.manifest["kind"] = "research_baselines"
    with pytest.raises(ValueError, match="return SHA-256 pins"):
        aggregate_results(baselines, {})
    for baseline in baselines.values():
        baseline.manifest["asset_returns_sha256"] = "a" * 64
    report = aggregate_results(baselines, {})
    out = save_report(
        report, tmp_path / "research", source_spec_sha256="b" * 64, inputs={}, preview=True
    )
    root = out / "api_preview"
    dashboard_path = root / "dashboard_manifest.json"
    dashboard = DashboardArtifacts.load(dashboard_path, _pin(dashboard_path, out)["sha256"])
    assert all(
        name["strategy"].startswith("[research_candidate]")
        for name in dashboard.get("rl_performance")["data"]["metrics"]
    )
    backtest_path = root / "run_manifest.json"
    loader = DirectoryBacktestLoader().load(root, _pin(backtest_path, out)["sha256"])
    assert loader.get("mvo", "research_candidate_W1_W2")["window"].startswith("research_candidate")
    report["official_performance_decision"] = "passed"
    with pytest.raises(ValueError, match="cannot certify"):
        save_report(
            report, tmp_path / "approved", source_spec_sha256="b" * 64, inputs={}, preview=True
        )
    assert not (tmp_path / "approved").exists()


def test_benchmark_cannot_claim_market_metrics_when_source_failed(evidence):
    baselines, *_ = evidence
    baselines["W1"].manifest["benchmark_source_status"] = "failed"
    with pytest.raises(ValueError, match="benchmark path"):
        aggregate_results(baselines, {})


def test_research_ppo_requires_checkpoint_and_matching_native_inputs(evidence):
    baselines, runs, *_ = evidence
    for result in baselines.values():
        result.manifest.update(kind="research_baselines", asset_returns_sha256="a" * 64)
    result = runs["W1", 42]
    result.manifest["kind"] = "checkpoint_inference"
    ppo = result.manifest["ppo"]
    ppo["dataset_file_sha256"] = {
        "returns.parquet": "a" * 64,
        "rsi.parquet": "b" * 64,
        "macd.parquet": "c" * 64,
    }
    ppo["provenance"]["kind"] = "checkpoint_inference"
    with pytest.raises(ValueError, match="pinned inference"):
        aggregate_results(baselines, {("W1", 42): result}, selected_reward="return")
    ppo["provenance"].update(
        checkpoint={"sha256": "d" * 64}, training_manifest={"sha256": "e" * 64}
    )
    ppo["dataset_file_sha256"]["returns.parquet"] = "f" * 64
    with pytest.raises(ValueError, match="asset return sources differ"):
        aggregate_results(baselines, {("W1", 42): result}, selected_reward="return")
