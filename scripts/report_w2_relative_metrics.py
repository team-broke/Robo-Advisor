"""Report aggregate metrics from local, hash-pinned next-open comparison ledgers."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import pandas as pd
import yaml

from robo_advisor.backtest.metrics import calculate_metrics

SEEDS = (42, 123, 2024)
STRATEGIES = ("ppo", "mvo", "equal_weight")


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def timestamps(values):
    stamps = [pd.Timestamp(value) for value in values]
    if any(pd.isna(at) or at.tzinfo is None for at in stamps):
        raise ValueError("evaluation timestamps must include a time zone")
    return pd.DatetimeIndex(pd.to_datetime(stamps, utc=True))


def decision_index(tape, year):
    calendar = timestamps(tape["decisions"])
    if not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("reviewed decisions must be unique and increasing")
    local = calendar.tz_convert("Asia/Seoul")
    decisions = calendar[local.year == year]
    if len(decisions) < 3 or not ((local.hour == 15) & (local.minute == 30)).all():
        raise ValueError("reviewed calendar lacks the requested KST 15:30 evaluation grid")
    return decisions


def benchmark_for_test(frame, decisions):
    ends = timestamps(frame["return_end"])
    if not ends.is_unique or not ends.is_monotonic_increasing:
        raise ValueError("benchmark timestamps must be unique and increasing")
    selected = (ends > decisions[0]) & (ends <= decisions[-1])
    if not ends[selected].equals(decisions[1:]):
        raise ValueError("benchmark ends differ from the reviewed test grid")
    if "return_start" in frame and not timestamps(frame.loc[selected, "return_start"]).equals(
        decisions[:-1]
    ):
        raise ValueError("benchmark starts differ from the reviewed test grid")
    return pd.Series(frame.loc[selected, "return"].to_numpy(), index=decisions[1:])


def run_returns(manifest, ledger, run_id, registry_entry, decisions):
    pins = registry_entry["preflight_spec_sha256"]
    if isinstance(pins, str):
        pins = [pins]
    if (
        manifest.get("kind") != "checkpoint_inference"
        or manifest.get("run_id") != run_id
        or manifest.get("training_approved") is not False
        or manifest.get("policy_status") != "research"
        or manifest.get("environment_version") != "market-next-open-v1"
        or manifest.get("strategy_dates_match") is not True
        or manifest.get("data_file_sha256") != registry_entry["file_sha256"]
        or manifest.get("preflight_spec_sha256") not in pins
        or not all(
            isinstance(manifest.get(key), str)
            and len(manifest[key]) == 64
            and all(char in "0123456789abcdef" for char in manifest[key])
            for key in ("checkpoint_sha256", "training_manifest_sha256")
        )
    ):
        raise ValueError(f"{run_id}: comparison manifest does not match the reviewed run contract")
    if sha256(ledger) != manifest["output_sha256"].get("daily_returns.csv"):
        raise ValueError(f"{run_id}: daily_returns.csv SHA-256 mismatch")
    records = pd.read_csv(io.BytesIO(ledger), float_precision="round_trip")
    if set(records["strategy"]) != set(STRATEGIES):
        raise ValueError(f"{run_id}: strategy set differs from the comparison contract")
    result = {}
    for strategy in STRATEGIES:
        selected = records.loc[records["strategy"] == strategy]
        starts, ends = timestamps(selected["return_start"]), timestamps(selected["return_end"])
        if not starts.equals(decisions[:-1]) or not ends.equals(decisions[1:]):
            raise ValueError(
                f"{run_id}/{strategy}: return starts or ends differ from the test grid"
            )
        result[strategy] = pd.Series(selected["return"].to_numpy(), index=ends)
    return result


def aggregate(runs, benchmark):
    first = next(iter(runs.values()))
    for series in runs.values():
        for strategy in ("mvo", "equal_weight"):
            if not series[strategy].equals(first[strategy]):
                raise ValueError(f"{strategy}: deterministic ledger differs between seeds")
    seed_metrics = {seed: calculate_metrics(row["ppo"], benchmark) for seed, row in runs.items()}
    return {
        "ppo_by_seed": seed_metrics,
        "ppo_mean": {
            key: sum(row[key] for row in seed_metrics.values()) / len(seed_metrics)
            for key in next(iter(seed_metrics.values()))
        },
        "mvo": calculate_metrics(first["mvo"], benchmark),
        "equal_weight": calculate_metrics(first["equal_weight"], benchmark),
        "benchmark": calculate_metrics(benchmark, benchmark),
    }


def json_result(obj):
    if isinstance(obj, dict):
        return {key: json_result(value) for key, value in obj.items()}
    return None if isinstance(obj, float) and not math.isfinite(obj) else obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Parent of all comparison runs")
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument(
        "--tape", type=Path, required=True, help="Pinned native market_execution.json"
    )
    parser.add_argument("--window", choices=("W0", "W1", "W2"), required=True)
    parser.add_argument("--reward", choices=("return", "sharpe", "mdd_penalty"), default="sharpe")
    parser.add_argument("--legacy-w2", action="store_true", help="Select the original #168 W2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.legacy_w2 and args.window != "W2":
        parser.error("--legacy-w2 requires --window W2")
    prefix = "w2-derived" if args.legacy_w2 else f"{args.window.lower()}-2018"
    dataset_id = f"team12-{args.window.lower()}-"
    if not args.legacy_w2:
        dataset_id += "2018-"
    dataset_id += "h10-next-open-price-only-v1"
    registry_path = Path(__file__).resolve().parents[1] / "config/research_datasets.yaml"
    registry = yaml.safe_load(registry_path.read_bytes())
    entry = next(row for row in registry["research_datasets"] if row["dataset_id"] == dataset_id)
    tape = args.tape.read_bytes()
    if sha256(tape) != entry["file_sha256"]["market_execution.json"]:
        raise ValueError("execution tape differs from the registered native SHA-256")
    test_years = {"W0": 2022, "W1": 2024, "W2": 2025}  # W0: 하락장 Test 창(#215)
    decisions = decision_index(json.loads(tape), test_years[args.window])
    benchmark_bytes = args.benchmark.read_bytes()
    benchmark = benchmark_for_test(pd.read_csv(io.BytesIO(benchmark_bytes)), decisions)
    runs, checkpoints = {}, {}
    for seed in SEEDS:
        run_id = f"{prefix}-{args.reward}-seed{seed}-v1"
        folder = args.runs / run_id
        manifest = json.loads((folder / "manifest.json").read_bytes())
        runs[seed] = run_returns(
            manifest, (folder / "daily_returns.csv").read_bytes(), run_id, entry, decisions
        )
        checkpoints[seed] = manifest["checkpoint_sha256"]
    result = {
        "dataset_id": dataset_id,
        "training_approved": False,
        "test_first": decisions[0].isoformat(),
        "test_last": decisions[-1].isoformat(),
        "transitions": len(benchmark),
        "reward": args.reward,
        "checkpoint_sha256_by_seed": checkpoints,
        "benchmark_csv_sha256": sha256(benchmark_bytes),
        **aggregate(runs, benchmark),
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(json_result(result), stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
