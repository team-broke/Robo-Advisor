"""Validate the two submitted research aggregates against peer-reviewed evidence."""

import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from statistics import mean

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "report"
SEEDS = ("42", "123", "2024")
IDENTITY = {
    "W1": (
        "7435515a13d56c96a9d0ae7eec9d01c67d9e40e1c80867d7beff0d8b9cc98bc4",
        "2024-01-02T06:30:00+00:00",
        "2024-12-30T06:30:00+00:00",
        235,
    ),
    "W2": (
        "0d45d9364df59ffcbb14e2dc2f147d6106ac3bf6d3c3b49fa11ae08a95db8e37",
        "2025-01-02T06:30:00+00:00",
        "2025-12-30T06:30:00+00:00",
        232,
    ),
}
METRICS = {
    "cumulative_return",
    "cagr",
    "volatility",
    "var_95",
    "cvar_95",
    "mdd",
    "sharpe",
    "sortino",
    "calmar",
    "alpha",
    "beta",
    "information_ratio",
}
PUBLISHED_METRICS = ("cumulative_return", "volatility", "mdd", "sharpe")


def _received_text(window):
    return (REPORT / f"2018-{window.lower()}-aggregate.json").read_text(encoding="utf-8")


@pytest.fixture(scope="module", params=("W1", "W2"))
def evidence(request):
    window = request.param
    return window, json.loads(_received_text(window))


def test_received_aggregate_has_expected_identity(evidence):
    window, aggregate = evidence
    digest, first, last, transitions = IDENTITY[window]
    # read_text restores the received LF bytes in an autocrlf checkout.
    assert hashlib.sha256(_received_text(window).encode("utf-8")).hexdigest() == digest
    registry = yaml.safe_load(
        (ROOT / "config" / "research_datasets.yaml").read_text(encoding="utf-8")
    )
    dataset_id = f"team12-{window.lower()}-2018-h10-next-open-price-only-v1"
    assert aggregate["dataset_id"] == dataset_id
    assert dataset_id in {row["dataset_id"] for row in registry["research_datasets"]}
    assert (aggregate["test_first"], aggregate["test_last"], aggregate["transitions"]) == (
        first,
        last,
        transitions,
    )
    assert aggregate["reward"] == "sharpe"
    assert aggregate["training_approved"] is False
    assert set(aggregate["checkpoint_sha256_by_seed"]) == set(SEEDS)
    assert set(aggregate["ppo_by_seed"]) == set(SEEDS)


def test_reported_digests_are_distinct_checkpoints_and_one_benchmark():
    rows = [json.loads(_received_text(window)) for window in IDENTITY]
    checkpoint_hashes = [sha for row in rows for sha in row["checkpoint_sha256_by_seed"].values()]
    assert len(set(checkpoint_hashes)) == 6
    assert all(re.fullmatch(r"[0-9a-f]{64}", sha) for sha in checkpoint_hashes)
    benchmark_hashes = {row["benchmark_csv_sha256"] for row in rows}
    assert benchmark_hashes == {"c8f3ffc5c5c27083d5da58b2da59e9addf92a2c642f8d0d3ef663a59b461da33"}


def test_metrics_are_finite_and_seed_mean_matches(evidence):
    _, aggregate = evidence
    reference = aggregate["benchmark"]
    assert reference["information_ratio"] is None
    assert reference["alpha"] == 0
    assert reference["beta"] == 1

    for row in (*aggregate["ppo_by_seed"].values(), aggregate["mvo"], aggregate["equal_weight"]):
        assert row.keys() == METRICS
        assert all(type(value) in (int, float) and math.isfinite(value) for value in row.values())
        assert row["cagr"] == pytest.approx(
            (1 + row["cumulative_return"]) ** (252 / aggregate["transitions"]) - 1
        )
        assert row["calmar"] == pytest.approx(row["cagr"] / row["mdd"])
        assert row["cvar_95"] >= row["var_95"]
        annual_mean = row["sharpe"] * row["volatility"]
        reference_mean = reference["sharpe"] * reference["volatility"]
        tracking_error = math.sqrt(
            row["volatility"] ** 2 + (1 - 2 * row["beta"]) * reference["volatility"] ** 2
        )
        assert row["alpha"] == pytest.approx(annual_mean - row["beta"] * reference_mean)
        assert row["information_ratio"] == pytest.approx(
            (annual_mean - reference_mean) / tracking_error
        )
    assert reference.keys() == METRICS
    assert all(math.isfinite(reference[key]) for key in METRICS - {"information_ratio"})
    assert aggregate["ppo_mean"] == pytest.approx(
        {key: mean(aggregate["ppo_by_seed"][seed][key] for seed in SEEDS) for key in METRICS},
        rel=0,
        abs=1e-12,
    )


def test_all_overlapping_seed_and_strategy_metrics_match_191(evidence):
    window, aggregate = evidence
    published = json.loads((REPORT / "2018-sweep-summary.json").read_text(encoding="utf-8"))
    assert published["selection"]["selected_reward"] == aggregate["reward"]
    rows = [
        row
        for row in published["runs"]
        if row["window"] == window and row["reward"] == aggregate["reward"]
    ]
    assert sorted(str(row["seed"]) for row in rows) == sorted(SEEDS)
    for row in rows:
        seed = row["seed"]
        assert row["run_id"] == f"{window.lower()}-2018-sharpe-seed{seed}-v1"
        assert row["complete"] is True
        for metric in PUBLISHED_METRICS:
            assert aggregate["ppo_by_seed"][str(seed)][metric] == pytest.approx(
                row[f"test_{metric}"], rel=0, abs=5e-10
            )

    comparison = published["market_comparison"][window]
    assert comparison["transitions"] == aggregate["transitions"]
    assert datetime.fromisoformat(comparison["end"]) == datetime.fromisoformat(
        aggregate["test_last"]
    )
    assert datetime.fromisoformat(comparison["start"]) > datetime.fromisoformat(
        aggregate["test_first"]
    )
    for key, strategy in (
        ("ppo_mean", "ppo"),
        ("mvo", "mvo"),
        ("equal_weight", "equal_weight"),
        ("benchmark", "market_50_50"),
    ):
        for metric in PUBLISHED_METRICS:
            assert aggregate[key][metric] == pytest.approx(
                comparison["strategies"][strategy][metric], rel=0, abs=1e-12
            )
