"""Export the frozen PPO holdout to the product's derived-only serving format."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.data.research_source_use import DERIVED_OUTPUTS_ONLY
from robo_advisor.experiments.derived_serving import (
    _anova_section,
    _enrich_risk,
    _iso,
    _risk_as_of,
    _risk_inputs,
    _write,
)
from robo_advisor.ops.ppo_preflight import sha256
from robo_advisor.rl.market_execution_input import read_execution
from robo_advisor.rl.training import TrainingDataset
from scripts.evaluate_frozen_2026 import SEOUL, extend_tape, new_env
from scripts.run_walk_forward_mix import _authorized, replay
from scripts.run_walk_forward_recovery import (
    DRAWDOWN_LIMIT,
    TREND_MODES,
    RecoveryRegime,
    action_weights,
    recovery_signals,
)

FEATURES = ("market_trend", "market_risk", "fx", "relative_trend", "holdings", "guard_state")
GROUPS = ((0, 1, 2, 3, 4, 5, 11, 24), (6, 7, 25), (8,), (9, 10), tuple(range(12, 24)), (26,))
OUTPUT_FEATURES = (*FEATURES, "safeguard_override")


def explain_target(choose, observation, background, candidates):
    """Exact Shapley values for six observation groups, with today's allocations held fixed."""
    count = len(GROUPS)
    masks = np.zeros((1 << count, len(observation)), dtype=bool)
    for idx, group in enumerate(GROUPS):
        masks[:, group] = (np.arange(len(masks))[:, None] & (1 << idx)) != 0
    if sorted(position for group in GROUPS for position in group) != list(range(len(observation))):
        raise ValueError("explanation feature groups do not match frozen observation")
    hybrid = np.where(masks[:, None, :], observation, background[None, :, :])
    action = choose(hybrid.reshape(-1, len(observation)))
    values = candidates[action].reshape(len(masks), len(background), -1).mean(axis=1)
    attribution = np.zeros((len(OUTPUT_FEATURES), candidates.shape[1]))
    factorial = math.factorial
    for group in range(count):
        bit = 1 << group
        for subset in range(len(masks)):
            if subset & bit:
                continue
            size = subset.bit_count()
            multiplier = factorial(size) * factorial(count - size - 1) / factorial(count)
            attribution[group] += multiplier * (values[subset | bit] - values[subset])
    if not np.allclose(values[0] + attribution.sum(axis=0), values[-1], atol=1e-10, rtol=0):
        raise ValueError("target weight explanation does not reconcile")
    return values[-1], values[0], attribution


class ServingReplay(RecoveryRegime):
    """Capture effective target changes, with a separate attribution for guard overrides."""

    def __init__(self, data, config, bounds, signals, choose, background):
        super().__init__(data, config, *bounds, signals, modes=TREND_MODES)
        self.choose, self.background = choose, background

    def reset(self, *, seed=None, options=None):
        self.table = {}
        self.active = None
        return super().reset(seed=seed, options=options)

    def _order(self, target):
        observation = self._features() if target is not None else None
        effective = super()._order(target)
        if effective is not None:
            if self.stopped_at is not None:
                base = self.active[0] if self.active is not None else self.current_weights
                amounts = np.zeros((len(OUTPUT_FEATURES), len(effective)))
                amounts[-1] = effective - base
                self.active = effective, base, amounts
            else:
                self.active = explain_target(
                    self.choose, observation, self.background, self.regional[self.at]
                )
                np.testing.assert_allclose(self.active[0], effective, rtol=0, atol=1e-10)
        if self.active is not None:
            self.table[self.at] = self.active
        return effective


def dashboard_files(root, model_id, provenance, *, as_of, sections, anova_report):
    root.mkdir(parents=True, exist_ok=True)
    plots = {}
    if anova_report is not None:
        anova, plots = _anova_section(anova_report, root)
        anova["note"] += " 이 검정은 2026년 고정 정책과 별개의 W0·W1·W2 연구입니다."
        sections["anova"] = anova
    descriptors = {}
    for section, data in sections.items():
        name = f"{section}.json"
        stamp = _risk_as_of(data) if section == "risk_monitor" else as_of
        payload = {
            "as_of": stamp,
            "model_id": None if section == "anova" else model_id,
            "data": data,
        }
        if section == "anova":
            payload["plots"] = plots
        descriptors[section] = {"path": name, "sha256": _write(root / name, payload)}
    return _write(
        root / "manifest.json",
        {"schema_version": 1, "sections": descriptors, "provenance": provenance},
    )


def explanation_files(root, model_id, provenance, targets, base, contributions):
    tables = {"predictions.csv": targets, "base_values.csv": base}
    for asset, frame in contributions.items():
        tables[f"contributions__{asset}.csv"] = frame
    files = {}
    for name, table in tables.items():
        body = table.assign(timestamp=table.index.map(_iso))
        columns = ["timestamp", *table.columns]
        files[name] = {"sha256": _write(root / name, body[columns].to_csv(index=False))}
    return _write(
        root / "manifest.json",
        {
            "schema_version": 1,
            "kind": "derived_shap_attributions",
            "model_id": model_id,
            "outputs": list(targets.columns),
            "feature_names": list(OUTPUT_FEATURES),
            "feature_groups": list(OUTPUT_FEATURES),
            "unit": "target_weight",
            "files": files,
            "provenance": provenance,
            "method": {
                "method": "exact_grouped_shapley",
                "target": "effective_target_weight",
                "background_period": "2024 validation",
                "candidate_weights_fixed_as_of": True,
            },
        },
    )


def visible_metrics(daily):
    return {
        name: {
            metric: value if np.isfinite(value) else None
            for metric, value in calculate_metrics(daily[name], daily["market"]).items()
        }
        for name in daily
    }


def points(series, name):
    return [
        {"timestamp": _iso(at), "value": float(value), "series": name}
        for at, value in series.items()
    ]


def write_bundle(
    output,
    model_id,
    provenance,
    table,
    daily,
    holdings,
    guard_events,
    history,
    *,
    anova_report,
    risk_tags,
):
    cols = list(holdings.index)
    timestamps = pd.DatetimeIndex(table)
    targets = pd.DataFrame([item[0] for item in table.values()], index=timestamps, columns=cols)
    base = pd.DataFrame([item[1] for item in table.values()], index=timestamps, columns=cols)
    all_values = np.stack([item[2] for item in table.values()])
    contributions = {
        asset: pd.DataFrame(all_values[:, :, position], index=timestamps, columns=OUTPUT_FEATURES)
        for position, asset in enumerate(cols)
    }
    output.mkdir(parents=True, mode=0o700)
    as_of = _iso(timestamps[-1])
    decision_table = targets.assign(as_of=timestamps.map(_iso))[["as_of", *cols]]
    decision_digest = _write(output / "decisions/decisions.csv", decision_table.to_csv(index=False))
    decision_manifest = _write(
        output / "decisions/manifest.json",
        {
            "schema_version": 1,
            "kind": "derived_policy_decisions",
            "model_id": model_id,
            "assets": cols[:-1],
            "decision_kind": "historical_research",
            "semantics": "Most recent effective historical target, including cash safeguard overrides",
            "decisions": {"path": "decisions.csv", "sha256": decision_digest},
            "provenance": provenance,
        },
    )
    shap_manifest = explanation_files(
        output / "explanations", model_id, provenance, targets, base, contributions
    )

    stats = visible_metrics(daily)
    stats["benchmark"] = stats.pop("market")
    records = [
        {
            "strategy": name,
            "window": "test",
            "start": _iso(timestamps[0]),
            "end": as_of,
            "metrics": metrics,
        }
        for name, metrics in stats.items()
    ]
    metrics_digest = _write(output / "backtests/metrics.json", {"records": records})
    metrics_manifest = _write(
        output / "backtests/run_manifest.json",
        {
            "schema_version": 1,
            "kind": "derived_backtest_metrics",
            "model_id": model_id,
            "files": {"metrics.json": {"sha256": metrics_digest}},
            "provenance": provenance,
        },
    )

    wealth = (1 + daily.rename(columns={"market": "benchmark"})).cumprod()
    drawdown = wealth["ppo"] / wealth["ppo"].cummax().clip(lower=1) - 1
    risk = _enrich_risk(
        {
            "var_95": stats["ppo"]["var_95"],
            "cvar_95": stats["ppo"]["cvar_95"],
            "mdd_limit": DRAWDOWN_LIMIT,
            "drawdown": points(drawdown, "portfolio"),
        },
        stats["equal_weight"],
        as_of,
        risk_tags,
        None,
        None,
    )
    risk["safeguard_events"] = [
        {
            "timestamp": at,
            "reason": "drawdown liquidate" if event == "exit" else "reentry",
            "trace_id": f"holdout-{event}-{at[:10]}",
        }
        for event, at in guard_events
    ]
    selected = targets.iloc[-1].idxmax()
    force = contributions[selected].iloc[-1]
    average = contributions[selected].abs().mean()
    sections = {
        "portfolio": {
            "weights": {
                "asset_weights": [
                    {"asset": asset, "weight": float(holdings[asset])} for asset in cols[:-1]
                ],
                "cash_weight": float(holdings["CASH"]),
            },
            "cumulative_returns": points(wealth["ppo"] - 1, "portfolio"),
        },
        "rl_performance": {
            "learning_curve": [
                {"step": row["steps"], "value": row["score"], "series": "validation_joint_score"}
                for row in history
            ],
            "metrics": [{"strategy": name, "metrics": metrics} for name, metrics in stats.items()],
            "comparison": [point for name in wealth for point in points(wealth[name] - 1, name)],
        },
        "shap": {
            "summary": [
                {"feature": name, "mean_abs_shap": float(item)} for name, item in average.items()
            ],
            "force": [
                {"feature": name, "contribution": float(item)} for name, item in force.items()
            ],
            "base_value": float(base[selected].iloc[-1]),
            "prediction": float(targets[selected].iloc[-1]),
            "output": selected,
            "unit": "target_weight",
        },
        "risk_monitor": risk,
    }
    manifest = dashboard_files(
        output / "dashboard",
        model_id,
        provenance,
        as_of=as_of,
        sections=sections,
        anova_report=anova_report,
    )
    _write(
        output / "serving.env",
        (
            "API_POLICY_DECISIONS=decisions/manifest.json\n"
            f"API_POLICY_DECISIONS_SHA256={decision_manifest}\n"
            "API_SHAP_DERIVED=explanations/manifest.json\n"
            f"API_SHAP_DERIVED_SHA256={shap_manifest}\n"
            "API_BACKTEST_DIR=backtests\n"
            f"API_BACKTEST_MANIFEST_SHA256={metrics_manifest}\n"
            "API_DASHBOARD_MANIFEST=dashboard/manifest.json\n"
            f"API_DASHBOARD_MANIFEST_SHA256={manifest}\n"
        ),
    )


def export(args):
    freeze_bytes = args.freeze.read_bytes()
    freeze = json.loads(freeze_bytes)
    model_id = sha256(args.model.read_bytes())
    score_path = args.holdout / "scorecard.json"
    score = json.loads(score_path.read_bytes())
    if model_id != freeze["model_sha256"] or model_id != score["model_sha256"]:
        raise ValueError("serving checkpoint differs from the scored freeze")
    if score["freeze_sha256"] != sha256(freeze_bytes):
        raise ValueError("serving plan differs from the scored freeze")
    for name, expected in score["source_sha256"].items():
        if sha256((args.sources / name).read_bytes()) != expected:
            raise ValueError(f"serving source hash mismatch for {name}")
    cfg, gate, checked, bounds = _authorized("2025-replay", args.preflight)
    if gate.get("public_serving_allowed") != DERIVED_OUTPUTS_ONLY:
        raise ValueError("registered inputs do not permit derived-output serving")
    start = pd.Timestamp(freeze["test_start_inclusive_seoul"], tz=SEOUL)
    end = pd.Timestamp(freeze["test_end_exclusive_seoul"], tz=SEOUL)
    pinned_tape = args.preflight.parent / "native/market_execution.json"
    if sha256(pinned_tape.read_bytes()) != score["historical_tape_sha256"]:
        raise ValueError("serving tape differs from the scored holdout")
    tape, market = extend_tape(
        pinned_tape, args.sources, args.historical_indexes, freeze, start.date(), end.date()
    )
    execution = read_execution(tape, tuple(tape["asset_order"]))
    data = TrainingDataset(*execution.frames(), (), {}, execution)
    torch.set_num_threads(1)
    model = PPO.load(args.model, device="cpu")
    background = []
    validation_env = new_env(
        checked.dataset,
        cfg,
        bounds[1],
        recovery_signals(checked.dataset.execution, trend_modes=True),
    )

    def select_for_background(observation):
        background.append(observation.copy())
        return action_weights(model, observation)

    try:
        replay(validation_env, select_for_background)
    finally:
        validation_env.close()
    signals = recovery_signals(execution, trend_modes=True)
    env = ServingReplay(
        data,
        cfg.env,
        (start, end),
        signals,
        lambda obs: np.asarray(model.predict(obs, deterministic=True)[0], dtype=int),
        np.stack(background),
    )
    daily = pd.read_parquet(args.holdout / "private-daily.parquet").rename(
        columns={"equal": "equal_weight"}
    )
    try:
        result, _, _ = replay(env, lambda obs: action_weights(model, obs))
        if not result.index.equals(daily.index):
            raise ValueError("serving ledger dates differ from the scored holdout")
        np.testing.assert_allclose(result["return"], daily["ppo"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(market.reindex(daily.index), daily["market"], rtol=0, atol=1e-12)
        env.table[env.at] = env.active
        target_table, guards = env.table.copy(), list(env.guard_events)
        holdings = pd.Series(env.current_weights, index=[*tape["asset_order"], "CASH"])
    finally:
        env.close()
    baseline = new_env(data, cfg, (start, end), signals)
    try:
        mvo, _, _ = replay(baseline, lambda _: "mvo")
    finally:
        baseline.close()
    if not mvo.index.equals(daily.index):
        raise ValueError("serving baseline dates differ from the scored holdout")
    daily["mvo"] = mvo["return"]
    history = json.loads(args.selection.read_bytes())["selection_ppo"][str(freeze["model_seed"])]
    if history["best"]["steps"] != freeze["model_steps"]:
        raise ValueError("validation selection differs from the frozen steps")
    provenance = {
        "model_id": model_id,
        "source_use_policy": gate["source_use_policy"],
        "public_serving_allowed": DERIVED_OUTPUTS_ONLY,
        "redistribution_allowed": False,
        "training_approved": False,
        "status": "unverified",
        "mode": "historical_research",
        "scorecard_sha256": sha256(score_path.read_bytes()),
        "limitations": [
            "Frozen historical evaluation with no live order entry.",
            "Policy attribution holds the candidate portfolio construction fixed.",
            "Research-event tags were not policy inputs in this frozen model.",
        ],
    }
    write_bundle(
        args.output,
        model_id,
        provenance,
        target_table,
        daily,
        holdings,
        guards,
        history["history"],
        anova_report=args.anova_report,
        risk_tags=_risk_inputs(args.risk_tags, None, None),
    )
    print("FROZEN_BUNDLE_EXPORTED", args.output, len(target_table))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "freeze",
        "model",
        "preflight",
        "sources",
        "historical_indexes",
        "holdout",
        "selection",
        "output",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("--anova-report", type=Path)
    parser.add_argument("--risk-tags", type=Path)
    export(parser.parse_args())


if __name__ == "__main__":
    main()
