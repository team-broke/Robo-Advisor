import pandas as pd
import pytest

from scripts.report_w2_relative_metrics import (
    STRATEGIES,
    aggregate,
    benchmark_for_test,
    run_returns,
    sha256,
)


@pytest.fixture
def inputs():
    decisions = pd.date_range("2025-01-02 06:30", periods=4, freq="B", tz="UTC")
    market = pd.DataFrame(
        {"return_start": decisions[:-1], "return_end": decisions[1:], "return": [0.01, -0.02, 0.03]}
    )
    records = pd.concat(
        [
            market.assign(strategy=strategy, **{"return": market["return"] * factor})
            for strategy, factor in zip(STRATEGIES, (2, 1, 0.5))
        ],
        ignore_index=True,
    )
    ledger = records.to_csv(index=False).encode()
    registry = {
        "file_sha256": {"market_execution.json": "a" * 64},
        "preflight_spec_sha256": ["b" * 64],
    }
    manifest = {
        "kind": "checkpoint_inference",
        "run_id": "test-run",
        "training_approved": False,
        "policy_status": "research",
        "environment_version": "market-next-open-v1",
        "strategy_dates_match": True,
        "data_file_sha256": registry["file_sha256"],
        "preflight_spec_sha256": "b" * 64,
        "training_manifest_sha256": "c" * 64,
        "checkpoint_sha256": "d" * 64,
        "output_sha256": {"daily_returns.csv": sha256(ledger)},
    }
    return decisions, market, records, ledger, registry, manifest


def test_relative_metrics_use_matched_dated_returns(inputs):
    decisions, market, _, ledger, registry, manifest = inputs
    benchmark = benchmark_for_test(market, decisions)
    run = run_returns(manifest, ledger, manifest["run_id"], registry, decisions)
    results = aggregate({42: run, 123: run}, benchmark)

    assert results["ppo_by_seed"][42]["beta"] == pytest.approx(2)
    assert results["ppo_mean"]["information_ratio"] == pytest.approx(results["mvo"]["sharpe"])
    assert results["ppo_mean"]["alpha"] == pytest.approx(0)
    assert results["equal_weight"]["beta"] == pytest.approx(0.5)


def test_rejects_unpinned_or_misaligned_returns(inputs):
    decisions, market, records, ledger, registry, manifest = inputs
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_returns(manifest, ledger + b"\n", "test-run", registry, decisions)

    records.loc[0, "return_start"] -= pd.Timedelta(days=1)
    amended = records.to_csv(index=False).encode()
    manifest["output_sha256"]["daily_returns.csv"] = sha256(amended)
    with pytest.raises(ValueError, match="starts or ends"):
        run_returns(manifest, amended, "test-run", registry, decisions)
    with pytest.raises(ValueError, match="benchmark ends"):
        benchmark_for_test(market.iloc[:-1], decisions)


def test_rejects_baselines_that_differ_by_seed(inputs):
    decisions, market, _, ledger, registry, manifest = inputs
    benchmark = benchmark_for_test(market, decisions)
    run = run_returns(manifest, ledger, "test-run", registry, decisions)
    changed = {**run, "mvo": run["mvo"] + 0.01}
    with pytest.raises(ValueError, match="deterministic ledger differs"):
        aggregate({42: run, 123: changed}, benchmark)
