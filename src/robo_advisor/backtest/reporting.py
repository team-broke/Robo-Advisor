"""Combine existing Issue #27 comparison artifacts without loading or training a model."""

import argparse
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from robo_advisor.backtest.comparison import ComparisonResult, _aware
from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.diagnostics.inputs import read_pinned
from robo_advisor.diagnostics.ppo_diagnostics import _json_safe

WINDOWS = ("W1", "W2")
SEEDS = (42, 43, 44, 45, 46)
BASELINES = ("mvo", "equal_weight", "benchmark")
PENDING_DECISION = "pending_protocol_and_evidence"
REPORT_KINDS = {"synthetic", "research_candidate"}
NATIVE_INPUTS = {"returns.parquet", "rsi.parquet", "macd.parquet"}
_SHA256 = re.compile(r"[0-9a-f]{64}")
REWARDS = {"return", "sharpe", "mdd_penalty"}
THRESHOLDS = {
    "sharpe_vs_equal_weight": ("sharpe", "equal_weight", 0.2),
    "sharpe_vs_market": ("sharpe", "benchmark", 0.2),
    "cumulative_vs_market": ("cumulative_return", "benchmark", 0.1),
}


def _read_comparison(root, descriptor):
    manifest = json.loads(read_pinned(root, descriptor))
    daily_descriptor = {
        "path": str(Path(descriptor["path"]).parent / "daily_returns.csv"),
        "sha256": manifest["output_sha256"]["daily_returns.csv"],
    }
    daily = pd.read_csv(
        io.BytesIO(read_pinned(root, daily_descriptor)), float_precision="round_trip"
    )
    if (
        not daily["result_kind"].eq(manifest["kind"]).all()
        or not daily["policy_version"].eq(manifest["comparison_policy"]["version"]).all()
        or not daily["status"].eq("unverified").all()
        or not pd.api.types.is_bool_dtype(daily["training_approved"])
        or daily["training_approved"].any()
    ):
        raise ValueError("daily returns have inconsistent evidence labels")
    return ComparisonResult(manifest, {"daily_returns": daily})


def _paths(result):
    m = result.manifest
    if (
        m.get("schema_version") != 1
        or m.get("status") != "unverified"
        or m.get("training_approved") is not False
        or m.get("policy_status") != "candidate"
        or m.get("currency") != "KRW"
        or m.get("initial_nav") != 1
        or m.get("initial_cash_weight") != 1
        or m.get("kind") not in {"synthetic", "checkpoint_inference", "research_baselines"}
    ):
        raise ValueError("expected explicit, unapproved comparison evidence")
    policy, costs = m["comparison_policy"], m["costs"]
    if costs["benchmark"] != "cost_free_index" or m["rebalance_policy"].get("benchmark") != (
        "daily_50_50"
    ):
        raise ValueError("unexpected benchmark accounting")
    start, end = _aware([m["requested_test"][k] for k in ("start", "end")])
    daily = result.tables["daily_returns"].copy()
    if set(daily["strategy"]) - {*BASELINES, "ppo"}:
        raise ValueError("unknown strategy in comparison")
    paths = {}
    for strategy, frame in daily.groupby("strategy", sort=False):
        frame["return_start"] = _aware(frame["return_start"])
        frame = frame.set_index(_aware(frame.pop("return_end"))).rename_axis("return_end")
        numbers = frame["return"].to_numpy(dtype=float)
        if (
            not frame.index.is_monotonic_increasing
            or not frame.index.is_unique
            or np.isinf(numbers).any()
            or (numbers < -1).any()
            or (frame.index < start).any()
            or (frame.index >= end).any()
            or (frame["return_start"] >= frame.index).any()
            or not pd.DatetimeIndex(frame["return_start"].iloc[1:]).equals(frame.index[:-1])
        ):
            raise ValueError("invalid or discontinuous return transitions")
        frame["return"] = numbers
        paths[strategy] = frame
    if set(BASELINES) - paths.keys():
        raise ValueError("comparison is missing one or more baseline paths")
    benchmark_complete = _complete(paths["benchmark"])
    if benchmark_complete != (m.get("benchmark_calculation") == "complete") or (
        benchmark_complete and m.get("benchmark_source_status") not in {"passed", "unverified"}
    ):
        raise ValueError("benchmark path and declared completion or source status disagree")
    reference = paths["equal_weight"]
    expected = _aware([m[k] for k in ("first_return_start", "first_return_end", "last_return_end")])
    if (
        not _complete(reference)
        or not _complete(paths["mvo"])
        or not expected.equals(
            pd.DatetimeIndex(
                [reference["return_start"].iloc[0], reference.index[0], reference.index[-1]]
            )
        )
    ):
        raise ValueError("path coverage differs from the comparison manifest")
    for strategy, frame in paths.items():
        if strategy in BASELINES and not frame.index.equals(reference.index):
            raise ValueError("baseline evaluation dates differ")
        if not frame["return_start"].equals(reference["return_start"].reindex(frame.index)):
            raise ValueError("return start timestamps differ between strategies")
    return paths, (start, end), (policy, costs, m["rebalance_policy"]), m["kind"] == "synthetic"


def _complete(path):
    return len(path) >= 2 and path["return"].notna().all()


def _check_reference(paths, candidate):
    for strategy in BASELINES:
        left, right = paths[strategy], candidate[strategy]
        fields = ["return_start", "return"]
        if not left[fields].equals(right[fields]):
            raise ValueError("baseline paths differ between runs in the same window")


def _protocol(header):
    policy, costs, rules = header
    return policy, costs, {key: rules[key] for key in BASELINES}


def _summary_row(window, strategy, series, benchmark, seed=None):
    return {
        "window": window,
        "strategy": strategy,
        "seed": seed,
        **calculate_metrics(series, benchmark if strategy != "benchmark" else None),
    }


def _passes(delta, minimum):
    if not np.isfinite(delta):
        return None
    return bool(delta >= minimum or np.isclose(delta, minimum, rtol=0, atol=1e-12))


def _decisions(pooled, seed_rows, *, synthetic):
    if ("W1_W2", "ppo") not in pooled.index:
        return {"status": "insufficient_ppo_evidence", "checks": {}}
    total = pooled.loc["W1_W2"]
    checks, by_seed = {}, {}
    for name, (metric, comparator, minimum) in THRESHOLDS.items():
        reference = total.at[comparator, metric] if comparator in total.index else np.nan
        delta = total.at["ppo", metric] - reference
        seed_checks = [_passes(row[metric] - reference, minimum) for row in seed_rows]
        by_seed[name] = seed_checks
        checks[name] = {
            "threshold": minimum,
            "difference": delta,
            "passed": _passes(delta, minimum),
            "seeds_passed": sum(value is True for value in seed_checks),
            "seeds_evaluable": sum(value is not None for value in seed_checks),
        }

    def jointly(sharpe_key):
        names = (sharpe_key, "cumulative_vs_market")
        combined = [checks[key]["passed"] for key in names]
        per_seed = list(zip(*(by_seed[key] for key in names)))
        return {
            "both_pass": all(combined) if None not in combined else None,
            "seeds_passed": sum(all(values) for values in per_seed),
            "seeds_evaluable": sum(None not in values for values in per_seed),
        }

    return {
        "status": "synthetic_calculation" if synthetic else "candidate_calculation",
        "checks": checks,
        "assignment": jointly("sharpe_vs_equal_weight"),
        "team": jointly("sharpe_vs_market"),
    }


def aggregate_results(baselines, runs, *, selected_reward=None):
    """Report both test years and five preselected seeds, preserving exact transitions."""
    if set(baselines) - set(WINDOWS) or any(
        window not in WINDOWS or type(seed) is not int or seed not in SEEDS for window, seed in runs
    ):
        raise ValueError("expected W1/W2 and seeds 42 through 46")
    if runs and selected_reward not in REWARDS:
        raise ValueError("supply the reward selected independently of these Test results")
    reference, bounds, protocols, kinds = {}, {}, [], set()
    run_ids, checkpoints, per_run, incomplete = set(), set(), {}, []
    schedules, return_hashes, datasets = {}, {}, {}
    model_settings = []
    for window in WINDOWS:
        inputs = [(None, baselines[window])] if window in baselines else []
        inputs.extend((seed, runs[window, seed]) for seed in SEEDS if (window, seed) in runs)
        if not inputs:
            raise ValueError(f"{window} needs a baseline or a comparison artifact")
        for seed, result in inputs:
            paths, period, protocol, synthetic = _paths(result)
            meta = result.manifest
            ppo = meta.get("ppo")
            if seed is None and (
                "ppo" in paths or ppo is not None or meta["kind"] == "checkpoint_inference"
            ):
                raise ValueError("baseline descriptors must refer to checkpoint-free results")
            if seed is not None and (ppo is None or meta["kind"] == "research_baselines"):
                raise ValueError("a PPO run must have PPO execution metadata")
            if window in reference:
                _check_reference(reference[window], paths)
                if bounds[window] != period:
                    raise ValueError("test bounds differ across seeds")
            else:
                reference[window], bounds[window] = paths, period
            protocols.append(_protocol(protocol))
            kinds.add(synthetic)
            hashes = ppo.get("dataset_file_sha256") if ppo is not None else None
            source_hash = (
                meta.get("asset_returns_sha256")
                if seed is None
                else (hashes or {}).get("returns.parquet")
            )
            schedule_hash = meta["evaluation_schedule_sha256"]
            if not synthetic and not all(
                _valid_sha256(value) for value in (schedule_hash, source_hash)
            ):
                raise ValueError("research comparisons require schedule and return SHA-256 pins")
            if schedules.setdefault(window, schedule_hash) != schedule_hash:
                raise ValueError("evaluation schedules differ across seeds")
            if source_hash and return_hashes.setdefault(window, source_hash) != source_hash:
                raise ValueError("asset return sources differ across runs")
            if seed is None:
                continue
            provenance = ppo.get("provenance", {})
            run_id = provenance.get("run_id")
            checkpoint = provenance.get("checkpoint", {}).get("sha256")
            source_manifest = provenance.get("training_manifest", {}).get("sha256")
            if not synthetic and (
                provenance.get("kind") != "checkpoint_inference"
                or set(hashes or {}) not in (NATIVE_INPUTS, NATIVE_INPUTS | {"risk_tags.parquet"})
                or not all(
                    _valid_sha256(value)
                    for value in (*hashes.values(), checkpoint, source_manifest)
                )
            ):
                raise ValueError("research PPO comparisons require pinned inference evidence")
            reward = ppo.get("environment", {}).get("reward_variant")
            if (
                not isinstance(run_id, str)
                or not run_id
                or run_id in run_ids
                or type(ppo.get("seed")) is not int
                or ppo["seed"] != seed
                or reward != selected_reward
                or not hashes
                or checkpoint is not None
                and checkpoint in checkpoints
            ):
                raise ValueError("expected distinct runs for the selected reward and seed")
            run_ids.add(run_id)
            if checkpoint:
                checkpoints.add(checkpoint)
            if datasets.setdefault(window, hashes) != hashes:
                raise ValueError("PPO dataset file hashes differ in the same window")
            model_settings.append(
                (
                    ppo["environment"],
                    ppo.get("training_hyperparameters"),
                    ppo.get("training_total_timesteps"),
                    ppo.get("assets"),
                )
            )
            path = paths.get("ppo")
            if (
                meta.get("strategy_comparison_complete") is not True
                or path is None
                or not path.index.equals(paths["equal_weight"].index)
                or not _complete(path)
            ):
                incomplete.append((window, seed))
            else:
                per_run[window, seed] = path
    if any(settings != model_settings[0] for settings in model_settings):
        raise ValueError("PPO environment, hyperparameters or asset order differ")
    if len(kinds) != 1 or any(protocol != protocols[0] for protocol in protocols):
        raise ValueError("comparison policies, costs or data kinds differ")
    if bounds["W1"][1] != bounds["W2"][0] or (
        reference["W1"]["equal_weight"].index[-1]
        != reference["W2"]["equal_weight"]["return_start"].iloc[0]
    ):
        raise ValueError("W1/W2 test transitions are not adjacent")
    by_seed, rows, curves, allocations = [], [], [], []
    for window in (*WINDOWS, "W1_W2"):
        windows = WINDOWS if window == "W1_W2" else (window,)
        joined = {
            strategy: pd.concat([reference[w][strategy] for w in windows]) for strategy in BASELINES
        }
        benchmark = joined["benchmark"]["return"] if _complete(joined["benchmark"]) else None
        for strategy, path in joined.items():
            if _complete(path):
                rows.append(_summary_row(window, strategy, path["return"], benchmark))
                curves.extend(_curve_rows(window, strategy, path))
                allocations.extend(_allocation_rows(window, strategy, path))
        candidate_curves, candidate_weights, metrics = [], [], []
        for seed in SEEDS:
            if not all((w, seed) in per_run for w in windows):
                continue
            path = pd.concat([per_run[w, seed] for w in windows])
            metrics.append(_summary_row(window, "ppo", path["return"], benchmark, seed))
            candidate_curves.extend(_curve_rows(window, "ppo", path))
            candidate_weights.extend(_allocation_rows(window, "ppo", path))
        by_seed.extend(metrics)
        if len(metrics) == len(SEEDS):
            averages = pd.DataFrame(metrics).drop(columns=["window", "strategy", "seed"])
            rows.append(
                {"window": window, "strategy": "ppo", "seed": None, **averages.mean(skipna=False)}
            )
            curves.extend(_average(candidate_curves, "timestamp", ["nav", "drawdown"]))
            allocations.extend(_average(candidate_weights, "asset", ["weight"]))
    synthetic = kinds.pop()
    filtered = [row for row in by_seed if row["window"] == "W1_W2"]
    table = pd.DataFrame(rows).drop(columns="seed")
    return {
        "kind": "synthetic" if synthetic else "research_candidate",
        "official_performance_decision": PENDING_DECISION,
        "status": "unverified",
        "training_approved": False,
        "selected_reward": selected_reward,
        "missing_runs": sorted({(w, s) for w in WINDOWS for s in SEEDS} - set(runs)),
        "incomplete_runs": sorted(incomplete),
        "comparison_policy": protocols[0][0],
        "costs": protocols[0][1],
        "checks": _decisions(
            table.set_index(["window", "strategy"]), filtered, synthetic=synthetic
        ),
        "metrics": table,
        "metrics_by_seed": pd.DataFrame(
            by_seed, columns=["window", "strategy", "seed", *table.columns[2:]]
        ),
        "curves": pd.DataFrame(curves),
        "allocation": pd.DataFrame(allocations, columns=["window", "strategy", "asset", "weight"]),
        "bounds": {**bounds, "W1_W2": (bounds["W1"][0], bounds["W2"][1])},
    }


def _curve_rows(window, strategy, path):
    values = (1 + path["return"]).cumprod()
    nav = pd.concat([pd.Series([1.0], index=[path["return_start"].iloc[0]]), values])
    return pd.DataFrame(
        {
            "window": window,
            "strategy": strategy,
            "timestamp": nav.index,
            "nav": nav.to_numpy(),
            "drawdown": (1 - nav / nav.cummax()).to_numpy(),
        }
    ).to_dict("records")


def _allocation_rows(window, strategy, path):
    weights = path.filter(regex="^actual__").dropna(axis=1, how="all")
    if weights.empty:
        return []
    values = weights.to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("invalid daily actual allocation")
    return [
        {
            "window": window,
            "strategy": strategy,
            "asset": asset.removeprefix("actual__"),
            "weight": value,
        }
        for asset, value in weights.mean().items()
    ]


def _average(rows, axis, measures):
    if not rows:
        return []
    frame = pd.DataFrame(rows)
    group = frame.groupby(["window", "strategy", axis], sort=False)
    if not group.size().eq(len(SEEDS)).all():
        raise ValueError("PPO paths or actual allocation columns differ across seeds")
    return group[measures].mean().reset_index().to_dict("records")


def _write_json(path, value):
    path.write_text(
        json.dumps(_json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _valid_sha256(value):
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _plot(output, report):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    label = report["kind"].replace("_", " ").title()
    colors = {"ppo": "#19755b", "mvo": "#315a9d", "equal_weight": "#db8425", "benchmark": "#6752a4"}
    combined = report["curves"].query("window == 'W1_W2'")
    for name, heading in (
        ("cumulative_return", "Cumulative net return"),
        ("drawdown", "Drawdown from running peak"),
    ):
        figure = Figure(figsize=(9, 4), layout="constrained")
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        for strategy, frame in combined.groupby("strategy", sort=False):
            values = frame["nav"] - 1 if name == "cumulative_return" else frame["drawdown"]
            axis.plot(frame["timestamp"], values, label=strategy, color=colors[strategy])
        locator = AutoDateLocator(minticks=4, maxticks=7)
        axis.xaxis.set_major_locator(locator)
        axis.xaxis.set_major_formatter(ConciseDateFormatter(locator))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.legend()
        axis.set(title=f"{label} | {heading} (W1 + W2)", xlabel="Evaluation session")
        axis.grid(alpha=0.25)
        figure.savefig(output / f"{name}.png", dpi=150)
    weights = report["allocation"].query("window == 'W1_W2'")
    if not weights.empty:
        figure = Figure(figsize=(10, 4), layout="constrained")
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        table = weights.pivot(index="asset", columns="strategy", values="weight")
        table.plot.bar(ax=axis, color=[colors[strategy] for strategy in table.columns], rot=30)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set(
            title=f"{label} | Mean end-of-session allocation (W1 + W2)", xlabel="", ylabel="Weight"
        )
        figure.savefig(output / "allocation.png", dpi=150)


def _preview(output, report):
    """Write loader-compatible preview payloads with names that retain their scope."""
    output.mkdir()
    label = report["kind"]
    records, dashboard_metrics = [], []
    for row in report["metrics"].to_dict("records"):
        window, strategy = row.pop("window"), row.pop("strategy")
        start, end = report["bounds"][window]
        records.append(
            {
                "strategy": strategy,
                "window": f"{label}_{window}",
                "start": start,
                "end": end,
                "metrics": row,
            }
        )
        if window == "W1_W2":
            dashboard_metrics.append({"strategy": f"[{label}] {strategy}", "metrics": row})
    _write_json(output / "metrics.json", {"records": records})
    _write_json(
        output / "run_manifest.json",
        {
            "kind": label,
            "status": "unverified",
            "official_performance_decision": PENDING_DECISION,
            "training_approved": False,
            "files": {
                "metrics.json": {"path": "metrics.json", "sha256": _digest(output / "metrics.json")}
            },
        },
    )

    combined = report["curves"].query("window == 'W1_W2'")
    as_of = combined["timestamp"].max()
    cumulative, drawdown = [], []
    for row in combined.itertuples():
        common = {"timestamp": row.timestamp, "series": f"[{label}] {row.strategy}"}
        cumulative.append({**common, "value": row.nav - 1})
        drawdown.append({**common, "value": row.drawdown})
    payloads = {
        "rl_performance": {"metrics": dashboard_metrics, "comparison": cumulative},
        "risk_monitor": {"drawdown": drawdown},
    }
    sections = {}
    for section, data in payloads.items():
        path = output / f"{section}.json"
        _write_json(path, {"as_of": as_of, "data": data})
        sections[section] = {"path": path.name, "sha256": _digest(path)}
    _write_json(
        output / "dashboard_manifest.json",
        {
            "schema_version": 1,
            "kind": label,
            "status": "unverified",
            "official_performance_decision": PENDING_DECISION,
            "training_approved": False,
            "sections": sections,
        },
    )


def save_report(report, output, *, source_spec_sha256, inputs, preview=False):
    if (
        report.get("kind") not in REPORT_KINDS
        or report.get("status") != "unverified"
        or report.get("training_approved") is not False
        or report.get("official_performance_decision") != PENDING_DECISION
    ):
        raise ValueError("reports and API previews cannot certify research performance")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    table_keys = ("metrics", "metrics_by_seed", "curves", "allocation")
    labels = {"result_kind": report["kind"], "status": "unverified", "training_approved": False}
    for name in table_keys:
        report[name].assign(**labels).to_csv(
            output / f"{name}.csv",
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )
    _plot(output, report)
    if preview:
        _preview(output / "api_preview", report)
    _write_json(
        output / "manifest.json",
        {
            **{name: value for name, value in report.items() if name not in table_keys},
            "source_spec_sha256": source_spec_sha256,
            "inputs": inputs,
            "output_sha256": {
                p.relative_to(output).as_posix(): _digest(p)
                for p in sorted(output.rglob("*"))
                if p.is_file()
            },
        },
    )
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-preview", action="store_true")
    args = parser.parse_args(argv)
    spec_bytes = args.spec.read_bytes()
    spec = json.loads(spec_bytes)
    if spec.get("schema_version") != 1:
        raise ValueError("unsupported report specification")
    inputs = spec.get("baselines", {})
    baselines = {
        window: _read_comparison(args.root, descriptor) for window, descriptor in inputs.items()
    }
    runs = {}
    for row in spec.get("runs", []):
        key = (row["window"], row["seed"])
        if key[0] not in WINDOWS or type(key[1]) is not int or key[1] not in SEEDS:
            raise ValueError("expected W1/W2 and integer seeds 42 through 46")
        if key in runs:
            raise ValueError("duplicate window and seed")
        runs[key] = _read_comparison(args.root, row["manifest"])
    report = aggregate_results(baselines, runs, selected_reward=spec.get("selected_reward"))
    print(
        save_report(
            report,
            args.output,
            source_spec_sha256=hashlib.sha256(spec_bytes).hexdigest(),
            inputs=spec,
            preview=args.api_preview,
        )
    )


if __name__ == "__main__":
    main()
