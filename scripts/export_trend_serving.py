"""동결한 상대 추세 PPO(#223)를 2026 보류 구간에 다시 돌려 API 서빙 묶음을 만든다.

``evaluate_frozen_2026``과 같은 입력·검증(동결 설정, 모델 해시, 2025 재현)을 거친 뒤 월별 결정마다
고른 모드, 모드별 확률, 그 모드의 목표 비중을 기록한다. 결과 형식은 ``derived_serving``과 같다.

- ``decisions/``: 결정 시각별 목표 비중. Safe-Guard 적용 전 정책이 고른 모드의 비중이다.
  Safe-Guard 상태는 ``risk_monitor``에 따로 싣는다.
- ``explanations/``: KernelSHAP. 출력은 자산별 기대 목표 비중(모드 확률 × 모드별 비중)이고
  단위는 ``target_weight``다. 모드별 비중이 결정 시각마다 달라 기준값을 행마다 저장한다.
- ``backtests/``: 2026 보류 구간(test)과 워크포워드 구간의 전략별 지표.
- ``dashboard/``: 화면 자료. ANOVA는 기존 2018 W2 묶음의 결과를 그대로 복사한다.

    python -m scripts.export_trend_serving FREEZE MODEL PREFLIGHT REFERENCE_DAILY SOURCES \\
        HISTORICAL_INDEXES WALK_FORWARD OUTPUT --anova-bundle DIR --risk-tags FILE
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.ops.ppo_preflight import sha256
from robo_advisor.experiments.derived_serving import _enrich_risk, _finite, _iso, _risk_as_of, _write
from robo_advisor.rl.market_execution_input import read_execution
from robo_advisor.rl.training import TrainingDataset
from scripts.evaluate_frozen_2026 import SEOUL, check_reference, extend_tape, new_env
from scripts.run_walk_forward_mix import _authorized, replay
from scripts.run_walk_forward_recovery import TREND_MODES, TREND_PROTOCOL, action_weights, recovery_signals

MODE_LABELS = {
    "balanced": "균형 50:50",
    "fast_trend": "빠른 추세",
    "slow_trend": "느린 추세",
    "defensive_trend": "방어형 추세",
    "trend_mvo": "추세·MVO 절반",
    "diversified": "MVO 분산",
}
CONTEXT_FEATURES = (
    *(f"trend_{h}d__{asset}" for h in (63, 126, 252) for asset in ("SPY", "KODEX_200")),
    "market_volatility_21d",
    "market_drawdown_252d",
    "usdkrw_trend_63d",
    "relative_trend_fast",
    "relative_trend_slow",
    "market_trend_63d",
)
CONTEXT_GROUPS = (
    *(["trend"] * 6),
    "risk",
    "risk",
    "fx",
    "relative_trend",
    "relative_trend",
    "trend",
)
STATE_FEATURES = ("market_trend_21d", "portfolio_drawdown", "safeguard_active")
STRATEGIES = {"ppo": "ppo", "mvo": "mvo", "equal": "equal_weight"}
BACKGROUND_ROWS = 64
NSAMPLES = 1000
DATASET_ID = "team12-w2-2018-h10-next-open-price-only-v1"
LIMITATIONS = [
    "Noncommercial academic research service only. ETF source-use permissions remain unverified.",
    "Only derived outputs (target weights, aggregate metrics, return curves, SHAP attributions, "
    "risk tag summaries) are served. Source prices, execution tape and model weights are not.",
    "Decisions are the frozen relative-trend PPO evaluated on the 2026 holdout without retraining.",
    "Target weights are the selected mode before the Safe-Guard overlay; guard state is reported "
    "separately in the risk monitor.",
]


def learning_curve(path, window="2025"):
    """report_trend_metrics의 학습 곡선(1만 스텝마다 Validation 점수)을 대시보드 형식으로 바꾼다."""
    if path is None:
        return []
    curves = json.loads(path.read_text(encoding="utf-8"))["learning_curves"][window]
    return [
        {"step": point["steps"], "value": point["score"], "series": f"validation_seed{seed}"}
        for seed, points in curves.items()
        for point in points
    ]


def mode_probabilities(model, observations):
    tensor, _ = model.policy.obs_to_tensor(np.asarray(observations, dtype=np.float32))
    with torch.no_grad():
        return model.policy.get_distribution(tensor).distribution.probs.cpu().numpy()


def run_recorded(env, model):
    """정책 결정마다 관측·모드·확률·모드별 비중과 Safe-Guard 상태를 기록하며 재생한다."""
    log = []

    def chooser(observation):
        share = action_weights(model, observation)
        log.append(
            {
                "at": env.at,
                "observation": np.asarray(observation, dtype=np.float64),
                "mode": int(np.argmax(share)),
                "probabilities": mode_probabilities(model, observation[None])[0],
                "portfolios": np.asarray(env.regional[env.at], dtype=np.float64),
                "guard_active": env.stopped_at is not None,
            }
        )
        return share

    ledger, _, _ = replay(env, chooser)
    return ledger, log


def collect_background(model, dataset, cfg, bounds, signals, rows, seed=0):
    env = new_env(dataset, cfg, bounds, signals)
    try:
        _, log = run_recorded(env, model)
    finally:
        env.close()
    observations = np.stack([item["observation"] for item in log])
    if len(observations) > rows:
        pick = np.random.default_rng(seed).choice(len(observations), rows, replace=False)
        observations = observations[np.sort(pick)]
    return observations


def explain(model, log, background, outputs, seed=0):
    import shap

    values = {output: [] for output in outputs}
    base_rows, prediction_rows = [], []
    for item in log:
        matrix = item["portfolios"]

        def expected(observations, matrix=matrix):
            return mode_probabilities(model, observations) @ matrix

        explainer = shap.KernelExplainer(expected, background, seed=seed)
        contributions = explainer.shap_values(item["observation"][None], nsamples=NSAMPLES, silent=True)
        contributions = np.asarray(contributions)
        if contributions.ndim == 3 and contributions.shape[0] == len(outputs):
            contributions = contributions[:, 0, :].T
        else:
            contributions = contributions.reshape(-1, len(outputs))
        base = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
        prediction = expected(item["observation"][None])[0]
        error = np.abs(base + contributions.sum(axis=0) - prediction).max()
        if error > 1e-6:
            raise ValueError(f"SHAP additivity error {error:.2e} at {item['at']}")
        for index, output in enumerate(outputs):
            values[output].append(contributions[:, index])
        base_rows.append(base)
        prediction_rows.append(prediction)
    return values, np.asarray(base_rows), np.asarray(prediction_rows)


def metric_record(strategy, window, returns, benchmark):
    metrics = calculate_metrics(returns, benchmark.reindex(returns.index))
    return {
        "strategy": strategy,
        "window": window,
        "start": _iso(returns.index[0]),
        "end": _iso(returns.index[-1]),
        "metrics": {key: _finite(value) for key, value in metrics.items()},
    }


def series(index, values, name):
    return [
        {"timestamp": _iso(at), "value": _finite(value), "series": name}
        for at, value in zip(index, values)
    ]


def export(args):
    freeze_bytes = args.freeze.read_bytes()
    freeze = json.loads(freeze_bytes)
    model_id = sha256(args.model.read_bytes())
    if model_id != freeze["model_sha256"] or freeze["protocol"] != TREND_PROTOCOL:
        raise ValueError("model or protocol does not match the frozen plan")
    start = pd.Timestamp(freeze["test_start_inclusive_seoul"], tz=SEOUL)
    end = pd.Timestamp(freeze["test_end_exclusive_seoul"], tz=SEOUL)
    cfg, _, checked, bounds = _authorized("2025-replay", args.preflight)
    torch.set_num_threads(1)
    model = PPO.load(args.model, device="cpu")
    check_reference(cfg, checked, bounds[-1], model, args.reference_daily)
    print("REFERENCE_REPLAY_MATCHED", flush=True)

    background = collect_background(
        model,
        checked.dataset,
        cfg,
        bounds[0],
        recovery_signals(checked.dataset.execution, trend_modes=True),
        BACKGROUND_ROWS,
    )
    print("BACKGROUND", background.shape, flush=True)

    pinned_tape = args.preflight.parent / "native" / "market_execution.json"
    tape, market = extend_tape(
        pinned_tape, args.sources, args.historical_indexes, freeze, start.date(), end.date()
    )
    execution = read_execution(tape, tuple(tape["asset_order"]))
    dataset = TrainingDataset(*execution.frames(), (), {}, execution)
    assets = list(execution.frames()[0].columns)
    outputs = [*assets, "CASH"]
    signals = recovery_signals(execution, trend_modes=True)
    context_width = signals[0][0].shape[1]
    if context_width != len(CONTEXT_FEATURES):
        raise ValueError(f"unexpected context width {context_width}")
    features = [*CONTEXT_FEATURES, *(f"weight__{name}" for name in outputs), *STATE_FEATURES]
    groups = [*CONTEXT_GROUPS, *(["weights"] * len(outputs)), *(["state"] * len(STATE_FEATURES))]
    if background.shape[1] != len(features):
        raise ValueError("observation width differs from the feature layout")

    env = new_env(dataset, cfg, (start, end), signals)
    try:
        ppo, log = run_recorded(env, model)
        guards = list(env.guard_events)
    finally:
        env.close()
    daily = {"ppo": ppo["return"]}
    for name in ("mvo", "equal"):
        comparator = new_env(dataset, cfg, (start, end), signals, safeguard=False)
        try:
            ledger, _, _ = replay(comparator, lambda _, name=name: name)
        finally:
            comparator.close()
        if not ledger.index.equals(ppo.index):
            raise ValueError(f"{name} evaluation dates differ")
        daily[name] = ledger["return"]
    daily = pd.DataFrame(daily)
    benchmark = market.reindex(daily.index)
    if not np.isfinite(benchmark.to_numpy()).all():
        raise ValueError("market benchmark is incomplete")
    print("DECISIONS", len(log), "GUARDS", guards, flush=True)

    values, base_rows, prediction_rows = explain(model, log, background, outputs)
    print("SHAP_DONE", flush=True)

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    stamps = [_iso(item["at"]) for item in log]
    provenance = {
        "run_id": freeze["experiment"],
        "dataset_id": DATASET_ID,
        "source_use_policy": "academic_derived_serving_unverified_v1",
        "public_serving_allowed": "derived_outputs_only",
        "redistribution_allowed": False,
        "training_approved": False,
        "status": "unverified",
        "freeze_sha256": sha256(freeze_bytes),
        "model_selection": freeze["model_selection"],
        "limitations": LIMITATIONS,
    }

    # 1) 결정 표: 정책이 고른 모드의 목표 비중.
    targets = np.stack([item["portfolios"][item["mode"]] for item in log])
    targets[np.abs(targets) < 1e-12] = 0.0
    decisions = pd.DataFrame(targets, columns=outputs)
    decisions.insert(0, "as_of", stamps)
    table_sha = _write(
        output / "decisions" / "decisions.csv",
        decisions.to_csv(index=False, lineterminator="\n", float_format="%.10g"),
    )
    decisions_sha = _write(
        output / "decisions" / "manifest.json",
        {
            "schema_version": 1,
            "kind": "derived_policy_decisions",
            "model_id": model_id,
            "assets": assets,
            "semantics": "Relative-trend PPO selected-mode target weights before the Safe-Guard overlay",
            "decisions": {"path": "decisions.csv", "sha256": table_sha},
            "provenance": provenance,
        },
    )

    # 2) 백테스트 지표: 2026 보류 구간과 워크포워드 구간.
    records = [
        metric_record(STRATEGIES[name], "test", daily[name], benchmark) for name in STRATEGIES
    ]
    walk_forward = []
    for fold in sorted(path for path in args.walk_forward.iterdir() if path.is_dir()):
        frame = pd.read_parquet(fold / "daily.parquet")
        if isinstance(frame.columns, pd.MultiIndex):
            frame = frame.xs("return", axis=1, level=-1)
        window = fold.name.replace("-replay", "")
        for name, strategy in STRATEGIES.items():
            if name in frame:
                returns = frame[name].dropna()
                metrics = calculate_metrics(returns)
                records.append(
                    {
                        "strategy": strategy,
                        "window": window,
                        "start": _iso(returns.index[0]),
                        "end": _iso(returns.index[-1]),
                        "metrics": {key: _finite(value) for key, value in metrics.items()},
                    }
                )
        walk_forward.append(window)
    metrics_sha = _write(output / "backtests" / "metrics.json", {"records": records})
    backtest_sha = _write(
        output / "backtests" / "run_manifest.json",
        {
            "schema_version": 1,
            "kind": "derived_backtest_metrics",
            "model_id": model_id,
            "files": {"metrics.json": {"sha256": metrics_sha}},
            "provenance": provenance,
        },
    )

    # 3) 화면 자료.
    nav = (1 + daily).cumprod()
    as_of = _iso(daily.index[-1])
    latest = targets[-1]
    ppo_metrics = records[0]["metrics"]
    baseline = next(r["metrics"] for r in records if r["strategy"] == "equal_weight")
    decision_log = [
        {
            "as_of": stamp,
            "mode": TREND_MODES[item["mode"]],
            "mode_label": MODE_LABELS[TREND_MODES[item["mode"]]],
            "probabilities": {
                TREND_MODES[i]: float(p) for i, p in enumerate(item["probabilities"])
            },
            "safeguard_active": bool(item["guard_active"]),
        }
        for stamp, item in zip(stamps, log)
    ]
    guard_active = bool(guards) and guards[-1][0] == "exit"
    sections = {
        "portfolio": {
            "weights": {
                "asset_weights": [
                    {"asset": asset, "weight": float(latest[i])} for i, asset in enumerate(assets)
                ],
                "cash_weight": float(latest[-1]),
            },
            "cumulative_returns": series(nav.index, nav["ppo"] - 1, "portfolio"),
            "decision_log": decision_log,
        },
        "rl_performance": {
            "learning_curve": learning_curve(args.learning_curves),
            "metrics": [
                {"strategy": r["strategy"], "metrics": r["metrics"]}
                for r in records
                if r["window"] == "test"
            ],
            "comparison": [
                point
                for name, strategy in STRATEGIES.items()
                for point in series(nav.index, nav[name] - 1, strategy)
            ],
            "walk_forward": [
                {"window": r["window"], "strategy": r["strategy"], "metrics": r["metrics"]}
                for r in records
                if r["window"] != "test"
            ],
        },
        "risk_monitor": {
            "var_95": ppo_metrics.get("var_95"),
            "cvar_95": ppo_metrics.get("cvar_95"),
            "mdd_limit": 0.15,
            "drawdown": series(nav.index, nav["ppo"] / nav["ppo"].cummax() - 1, "portfolio"),
            "safeguard_active": guard_active,
            "safeguard_events": [
                {
                    "timestamp": _iso(pd.Timestamp(at)),
                    "reason": f"safeguard_{kind}",
                    "trace_id": "guard-"
                    + hashlib.sha256(f"{at}|{kind}".encode()).hexdigest()[:16],
                }
                for kind, at in guards
            ],
        },
    }
    tags = None
    if args.risk_tags is not None:
        payload = json.loads(args.risk_tags.read_text(encoding="utf-8"))
        tags = payload["data"]["tags"] if "data" in payload else payload["tags"]
    risk = _enrich_risk(sections["risk_monitor"], baseline, as_of, tags, None, None)
    sections["risk_monitor"] = risk
    section_stamps = dict.fromkeys(sections, as_of)
    section_stamps["risk_monitor"] = _risk_as_of(risk)

    latest_row = len(log) - 1
    focus = outputs[int(np.argmax(latest[:-1]))]
    frame = pd.DataFrame(values[focus], columns=features)
    force = frame.iloc[latest_row]
    force = force.reindex(force.abs().sort_values(ascending=False).index[:12])
    summary = frame.abs().mean().sort_values(ascending=False).iloc[:12]
    sections["shap"] = {
        "summary": [{"feature": k, "mean_abs_shap": float(v)} for k, v in summary.items()],
        "force": [{"feature": k, "contribution": float(v)} for k, v in force.items()],
        "base_value": float(base_rows[latest_row][outputs.index(focus)]),
        "prediction": float(prediction_rows[latest_row][outputs.index(focus)]),
        "output": focus,
        "unit": "target_weight",
    }
    section_stamps["shap"] = stamps[-1]

    descriptors = {}
    for name, data in sections.items():
        sha = _write(
            output / "dashboard" / f"{name}.json",
            {"as_of": section_stamps[name], "model_id": model_id, "data": data},
        )
        descriptors[name] = {"path": f"{name}.json", "sha256": sha}
    if args.anova_dir is not None:
        source = args.anova_dir
        document = {
            "as_of": as_of,
            "model_id": model_id,
            "data": json.loads((source / "anova.json").read_text(encoding="utf-8")),
        }
        anova = {"path": "anova.json", "sha256": _write(output / "dashboard" / "anova.json", document)}
        plots = json.loads((source / "plots.json").read_text(encoding="utf-8"))
        for key, plot in plots.items():
            shutil.copyfile(source / plot["path"], output / "dashboard" / plot["path"])
            digest = hashlib.sha256((output / "dashboard" / plot["path"]).read_bytes()).hexdigest()
            plots[key] = {**plot, "sha256": digest}
        anova["plots"] = plots
        descriptors["anova"] = anova
    elif args.anova_bundle is not None:
        source = args.anova_bundle / "dashboard"
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        anova = manifest["sections"]["anova"]
        document = json.loads((source / anova["path"]).read_text(encoding="utf-8"))
        document.update(as_of=as_of, model_id=model_id)
        anova = dict(anova, sha256=_write(output / "dashboard" / anova["path"], document))
        for plot in anova.get("plots", {}).values():
            shutil.copyfile(source / plot["path"], output / "dashboard" / plot["path"])
            digest = hashlib.sha256((output / "dashboard" / plot["path"]).read_bytes()).hexdigest()
            if digest != plot["sha256"]:
                raise ValueError(f"ANOVA plot {plot['path']} changed")
        descriptors["anova"] = anova
    dashboard_sha = _write(
        output / "dashboard" / "manifest.json",
        {"schema_version": 1, "sections": descriptors, "provenance": provenance},
    )

    # 4) SHAP 기여도.
    files = {}
    for index, name in enumerate(outputs):
        table = pd.DataFrame(values[name], columns=features)
        table.insert(0, "timestamp", stamps)
        files[f"contributions__{name}.csv"] = _write(
            output / "explanations" / f"contributions__{name}.csv",
            table.to_csv(index=False, lineterminator="\n", float_format="%.8g"),
        )
    for name, rows in (("predictions.csv", prediction_rows), ("base_values.csv", base_rows)):
        table = pd.DataFrame(rows, columns=outputs)
        table.insert(0, "timestamp", stamps)
        files[name] = _write(
            output / "explanations" / name,
            table.to_csv(index=False, lineterminator="\n", float_format="%.10g"),
        )
    shap_sha = _write(
        output / "explanations" / "manifest.json",
        {
            "schema_version": 1,
            "kind": "derived_shap_attributions",
            "model_id": model_id,
            "unit": "target_weight",
            "outputs": outputs,
            "feature_names": features,
            "feature_groups": groups,
            "base_values": {name: float(base_rows[:, i].mean()) for i, name in enumerate(outputs)},
            "files": {name: {"sha256": sha} for name, sha in files.items()},
            "method": {
                "method": "KernelSHAP",
                "target": "expected_target_weight_under_mode_probabilities",
                "background_rows": int(len(background)),
                "background_strata": "train_policy_rollout",
                "nsamples": NSAMPLES,
                "seed": 0,
            },
            "provenance": provenance,
        },
    )

    env_lines = {
        "API_POLICY_DECISIONS": "decisions/manifest.json",
        "API_POLICY_DECISIONS_SHA256": decisions_sha,
        "API_BACKTEST_DIR": "backtests",
        "API_BACKTEST_MANIFEST_SHA256": backtest_sha,
        "API_DASHBOARD_MANIFEST": "dashboard/manifest.json",
        "API_DASHBOARD_MANIFEST_SHA256": dashboard_sha,
        "API_SHAP_DERIVED": "explanations/manifest.json",
        "API_SHAP_DERIVED_SHA256": shap_sha,
    }
    _write(
        output / "serving.env",
        "# 경로는 이 파일이 있는 폴더 기준. scripts/dev.sh가 절대 경로로 바꿔 API에 넘긴다.\n"
        + "".join(f"{key}={value}\n" for key, value in env_lines.items()),
    )
    print(
        "EXPORT_DONE",
        {
            "model_id": model_id,
            "decisions": len(log),
            "latest": stamps[-1],
            "latest_mode": decision_log[-1]["mode"],
            "test": {r["strategy"]: r["metrics"]["sharpe"] for r in records if r["window"] == "test"},
            "walk_forward": walk_forward,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "freeze",
        "model",
        "preflight",
        "reference_daily",
        "sources",
        "historical_indexes",
        "walk_forward",
        "output",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("--anova-bundle", type=Path, help="ANOVA 섹션을 가져올 기존 서빙 묶음")
    parser.add_argument("--risk-tags", type=Path, help="risk_monitor.json 또는 태그 JSON")
    parser.add_argument(
        "--anova-dir", type=Path, help="report_trend_metrics가 만든 anova-trend/dashboard 폴더"
    )
    parser.add_argument(
        "--learning-curves", type=Path, help="report_trend_metrics의 w2-relative-trend-metrics.json"
    )
    export(parser.parse_args())


if __name__ == "__main__":
    main()
