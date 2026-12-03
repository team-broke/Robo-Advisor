"""학습 PC의 비교 결과에서 공개 가능한 파생 결과만 골라 API 산출물로 내보낸다.

``academic_derived_serving_unverified_v1``처럼 ``derived_outputs_only``로 등록된 입력에서 학습한
실행만 받는다. 원천 가격·체결 테이프·관측·모델 가중치는 내보내지 않는다. 결과는 세 묶음이다.

- ``decisions/``: 결정 시각별 PPO 비중 표(``/optimize``가 체크포인트 대신 읽는다).
  ``--shap``을 주면 정책 평균에서 계산한 목표 비중, 없으면 체결 뒤 보유 비중이다.
- ``explanations/``: ``--shap``을 주면 결정별 SHAP 기여도·정책 평균(``/explain``). 관측값은 뺀다.
- ``backtests/``: 전략·구간별 집계 지표(``/backtest``)
- ``dashboard/``: 화면 자료 JSON(``/dashboard/{section}``)

    python -m robo_advisor.experiments.derived_serving \\
        --comparison ~/ra-runs/w2-comparison \\
        --training ~/ra-runs/artifacts/training/<run-id> --output ~/ra-runs/served/<run-id> \\
        --shap ~/ra-runs/w2-shap
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import pandas as pd
from pydantic import TypeAdapter

from robo_advisor.data.research_source_use import DERIVED_OUTPUTS_ONLY
from robo_advisor.schemas.risk import RiskTag

# rebalance_history(체결 가격)·daily_returns 원장·관측은 읽지 않는다.
_STRATEGIES = ("ppo", "mvo", "equal_weight")
_BOOKKEEPING = {"result_kind", "policy_version", "status", "training_approved"}
_METRIC_SKIP = {"strategy", "complete", "reason", "benchmark_comparable", "period", "scope", "rows"}
_WEIGHT_TOLERANCE = 1e-6
_ACTION_BOUND = 20.0
_TOP_FEATURES = 12
_MDD_NEAR_FRACTION = 0.9
_RISK_TAGS = TypeAdapter(list[RiskTag])


def _finite(value):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return float(value)


def _iso(stamp):
    return pd.Timestamp(stamp).tz_convert("UTC").isoformat().replace("+00:00", "Z")


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, (dict, list)):
        payload = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    data = payload.encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _read(directory, name):
    frame = pd.read_csv(directory / f"{name}.csv")
    return frame.drop(columns=[c for c in frame.columns if c in _BOOKKEEPING])


def _metrics(row):
    return {key: _finite(value) for key, value in row.items() if key not in _METRIC_SKIP}


def _authorize(comparison, training):
    gate = training.get("input_gate") or {}
    if (
        gate.get("public_serving_allowed") != DERIVED_OUTPUTS_ONLY
        or gate.get("redistribution_allowed") is not False
    ):
        raise ValueError("training input is not registered for derived-output serving")
    if (
        comparison.get("kind") != "checkpoint_inference"
        or comparison.get("status") != "unverified"
        or comparison.get("training_approved") is not False
    ):
        raise ValueError("comparison output is not an unverified checkpoint inference")
    if comparison.get("run_id") != training.get("run_id") or comparison.get(
        "checkpoint_sha256"
    ) != (training.get("checkpoint_sha256") or {}).get("best_model.zip"):
        raise ValueError("comparison was not produced from this run's selected checkpoint")
    return gate


def _target_weights(means, env=None):
    """결정론적 실행과 같은 변환: 경계로 자른 정책 평균을 학습 환경의 action_mode대로 비중으로 바꾼다."""
    from robo_advisor.rl.environment import target_weights_from_logits

    env = env or {}
    logits = means.clip(-_ACTION_BOUND, _ACTION_BOUND)
    values = [
        target_weights_from_logits(
            row,
            means.shape[1] - 1,
            env.get("action_mode", "softmax"),
            env.get("max_tilt", 0.03),
        )
        for row in logits.to_numpy()
    ]
    return pd.DataFrame(values, index=means.index, columns=means.columns)


def _load_shap(shap_dir, model_id, outputs):
    from robo_advisor.explain.shap_values import load_shap_result

    result = load_shap_result(shap_dir)
    if result.metadata.get("model_id") != model_id:
        raise ValueError("SHAP result was computed for another checkpoint")
    if result.metadata.get("explained_period") != "test" or result.outputs != tuple(outputs):
        raise ValueError("SHAP result must explain every output over the Test period")
    return result


def _export_shap(result, directory, model_id, provenance):
    """기여도·정책 평균·기준값만 쓴다. result.observations는 쓰지 않는다."""
    files = {}
    for output, frame in result.values.items():
        name = f"contributions__{output}.csv"
        table = frame.copy()
        table.insert(0, "timestamp", [_iso(at) for at in frame.index])
        files[name] = _write(
            directory / name, table.to_csv(index=False, lineterminator="\n", float_format="%.8g")
        )
    predictions = result.predictions.copy()
    predictions.insert(0, "timestamp", [_iso(at) for at in predictions.index])
    files["predictions.csv"] = _write(
        directory / "predictions.csv",
        predictions.to_csv(index=False, lineterminator="\n", float_format="%.10g"),
    )
    keep = ("method", "target", "background_rows", "background_strata", "nsamples", "seed")
    return _write(
        directory / "manifest.json",
        {
            "schema_version": 1,
            "kind": "derived_shap_attributions",
            "model_id": model_id,
            "outputs": list(result.outputs),
            "feature_names": list(result.values[result.outputs[0]].columns),
            "feature_groups": list(result.feature_groups),
            "base_values": result.base_values,
            "files": {name: {"sha256": sha} for name, sha in files.items()},
            "method": {key: result.metadata.get(key) for key in keep},
            "max_additivity_error": result.metadata.get("max_additivity_error"),
            "provenance": provenance,
        },
    )


def _shap_section(result, targets):
    latest = targets.index[-1]
    output = targets.loc[latest].drop("CASH").idxmax()
    values = result.values[output]
    force = values.loc[latest]
    force = force.reindex(force.abs().sort_values(ascending=False).index[:_TOP_FEATURES])
    summary = values.abs().mean().sort_values(ascending=False).iloc[:_TOP_FEATURES]
    return _iso(latest), {
        "summary": [{"feature": k, "mean_abs_shap": float(v)} for k, v in summary.items()],
        "force": [{"feature": k, "contribution": float(v)} for k, v in force.items()],
        "base_value": float(result.base_values[output]),
        "prediction": float(result.predictions.loc[latest, output]),
        "output": output,
    }


def _anova_section(report, dashboard_dir):
    """Read published aggregates only. The exploratory two-regime test is kept out.

    검정 3은 공개 보고서에서 수행 가능(feasible)으로 판정된 경우에만 싣는다(#215).
    """
    summary = json.loads((report / "2018-sweep-summary.json").read_text(encoding="utf-8"))
    test3 = summary["test3_strategy_regime"]
    blocks = test3["regime_blocks_by_window"]
    down = sum(window.get("down", 0) for window in blocks.values())
    minimum = test3["rules"]["min_blocks_per_cell"]
    feasible = bool(test3["feasible"]) and not test3.get("insufficient_cells")
    windows = "·".join(blocks)
    if feasible:
        note = (
            f"2018년 확장 {windows} 연구 결과입니다. 검정 3은 하락 국면 {down}블록을 포함해 "
            f"셀당 최소 {minimum}블록 조건을 충족해 수행했습니다."
        )
    elif down >= minimum:
        raise ValueError("regime cells look sufficient but the published test 3 is missing")
    else:
        note = (
            f"2018년 확장 {windows} 연구 결과입니다. 검정 3은 하락 국면이 {down}블록으로 "
            f"셀당 최소 {minimum}블록에 미달해 수행하지 않았습니다."
        )
    data = {
        "results": [],
        "diagnostics": [],
        "tukey": [],
        "metric": "sharpe",
        "alpha": 0.05,
        "note": note,
    }
    plots = {}
    tests = [
        (1, "test1-reward", "보상별 Sharpe", "box_factor_0.png"),
        (2, "test2-strategy", "전략별 블록 Sharpe", "box_factor_0.png"),
    ]
    if feasible:
        tests.append((3, "test3-strategy-regime", "전략 × 국면 블록 Sharpe", "box_interaction.png"))
    for test, folder, title, plot in tests:
        source = report / "anova-2018" / folder
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["metric"], manifest["alpha"]) != (data["metric"], data["alpha"]):
            raise ValueError(f"unexpected ANOVA metric or significance level: {folder}")
        for key in ("results", "diagnostics", "tukey"):
            name = f"{key}.csv"
            raw = _verified_anova_file(source, manifest, name)
            frame = pd.read_csv(BytesIO(raw))
            if key == "results":
                frame = frame.loc[frame["effect_id"] != "residual"]
            frame.insert(0, "test_id", str(test))
            data[key].extend(frame.astype(object).where(frame.notna(), None).to_dict("records"))
        raw = _verified_anova_file(source, manifest, f"plots/{plot}")
        name = f"anova-test-{test}.png"
        (dashboard_dir / name).write_bytes(raw)
        plots[f"anova-test-{test}"] = {
            "path": name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "title": title,
            "role": "summary",
        }
    return data, plots


def _verified_anova_file(source, manifest, name):
    raw = (source / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["files"][name]:
        raise ValueError(f"ANOVA evidence hash mismatch: {source / name}")
    return raw


def _drawdown_events(drawdown, mdd_limit):
    """Emit first crossings, with a new episode of alerts after recovery below the band."""
    if not mdd_limit:
        return []
    events = []
    previous_band = 0
    for point in sorted(drawdown, key=lambda item: pd.Timestamp(item["timestamp"])):
        if point["value"] is None:
            continue
        loss = -point["value"]
        if math.isclose(loss, mdd_limit, rel_tol=0, abs_tol=1e-12):
            band, reason = 2, "mdd_limit_reached"
        elif loss > mdd_limit:
            band, reason = 3, "mdd_limit_exceeded"
        elif loss >= _MDD_NEAR_FRACTION * mdd_limit - 1e-12:
            band, reason = 1, "mdd_limit_near"
        else:
            band, reason = 0, None
        if band > previous_band:
            stamp = _iso(pd.Timestamp(point["timestamp"]))
            identity = hashlib.sha256(f"{stamp}|{reason}".encode()).hexdigest()[:16]
            events.append(
                {"timestamp": stamp, "reason": reason, "trace_id": f"drawdown-{identity}"}
            )
        previous_band = 0 if band == 0 else max(previous_band, band)
    return events


def _risk_inputs(risk_tags, var_limit, cvar_limit):
    for name, value in (("var_limit", var_limit), ("cvar_limit", cvar_limit)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be a positive finite loss fraction")
    if risk_tags is None:
        return None
    payload = json.loads(risk_tags.read_bytes())
    tags = _RISK_TAGS.validate_python(payload.get("tags") if isinstance(payload, dict) else payload)
    if any(tag.available_at > datetime.now(timezone.utc) for tag in tags):
        raise ValueError("risk tags contain a future availability time")
    return [tag.model_dump(mode="json") for tag in tags]


def _enrich_risk(data, baseline, as_of, tags, var_limit, cvar_limit):
    data = dict(data)
    data["metrics_as_of"] = data.get("metrics_as_of") or as_of
    for key, override in (("var", var_limit), ("cvar", cvar_limit)):
        field = f"{key}_limit"
        if override is not None:
            limit, basis = override, "configured"
        elif data.get(field) is not None:
            limit, basis = data[field], data.get(f"{field}_basis")
        else:
            limit = _finite(baseline.get(f"{key}_95"))
            limit, basis = (limit, "equal_weight_test") if limit and limit > 0 else (None, None)
        data[field], data[f"{field}_basis"] = limit, basis
    alerts = {
        item["timestamp"]: item
        for item in _drawdown_events(data.get("drawdown", []), data.get("mdd_limit"))
    }
    alerts.update(
        (_iso(pd.Timestamp(item["timestamp"])), item)
        for item in data.get("safeguard_events", [])
        if not item["trace_id"].startswith("drawdown-")
    )
    data["safeguard_events"] = sorted(
        alerts.values(), key=lambda item: pd.Timestamp(item["timestamp"])
    )
    if tags is not None:
        data["tags"] = tags
    return data


def _risk_as_of(data):
    stamps = [data["metrics_as_of"], *(tag["available_at"] for tag in data.get("tags", []))]
    return _iso(max(map(pd.Timestamp, stamps)))


def _bundle_section(directory, manifest, name):
    descriptor = manifest["sections"][name]
    raw = (directory / descriptor["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != descriptor["sha256"]:
        raise ValueError(f"{name} section hash mismatch")
    return json.loads(raw)


def augment_bundle(bundle, output, report=None, *, risk_tags=None, var_limit=None, cvar_limit=None):
    """Copy a derived bundle and refresh its pinned risk and optional ANOVA sections."""
    if output.resolve().is_relative_to(bundle.resolve()):
        raise ValueError("output must be outside the source bundle")
    tags = _risk_inputs(risk_tags, var_limit, cvar_limit)
    dashboard = bundle / "dashboard" / "manifest.json"
    original = dashboard.read_bytes()
    manifest = json.loads(original)
    provenance = manifest["provenance"]
    if (
        provenance.get("public_serving_allowed") != DERIVED_OUTPUTS_ONLY
        or provenance.get("redistribution_allowed") is not False
    ):
        raise ValueError("expected a derived-output serving bundle")
    if report is not None and provenance.get("dataset_id") != (
        "team12-w2-2018-h10-next-open-price-only-v1"
    ):
        raise ValueError("ANOVA evidence requires the matching 2018 W2 derived serving bundle")
    env = (bundle / "serving.env").read_text(encoding="utf-8")
    old_pin = f"API_DASHBOARD_MANIFEST_SHA256={hashlib.sha256(original).hexdigest()}"
    if old_pin not in env.splitlines():
        raise ValueError("dashboard manifest does not match serving.env")
    context = _bundle_section(dashboard.parent, manifest, "portfolio")
    risk = _bundle_section(dashboard.parent, manifest, "risk_monitor")
    performance = _bundle_section(dashboard.parent, manifest, "rl_performance")
    baseline = next(
        (
            row["metrics"]
            for row in performance["data"]["metrics"]
            if row["strategy"] == "equal_weight"
        ),
        {},
    )
    output.mkdir(parents=True, exist_ok=False)
    try:
        for name in ("decisions", "backtests", "dashboard", "explanations"):
            if (bundle / name).is_dir():
                shutil.copytree(bundle / name, output / name)
        if report is not None:
            data, plots = _anova_section(report, output / "dashboard")
            sha = _write(
                output / "dashboard" / "anova.json",
                {"as_of": context["as_of"], "model_id": context["model_id"], "data": data},
            )
            manifest["sections"]["anova"] = {"path": "anova.json", "sha256": sha, "plots": plots}
        data = _enrich_risk(risk["data"], baseline, risk["as_of"], tags, var_limit, cvar_limit)
        risk.update(as_of=_risk_as_of(data), data=data)
        name = manifest["sections"]["risk_monitor"]["path"]
        manifest["sections"]["risk_monitor"]["sha256"] = _write(output / "dashboard" / name, risk)
        sha = _write(output / "dashboard" / "manifest.json", manifest)
        _write(output / "serving.env", env.replace(old_pin, f"API_DASHBOARD_MANIFEST_SHA256={sha}"))
    except BaseException:
        shutil.rmtree(output)
        raise
    return output


def export_derived(
    comparison_dir,
    training_dir,
    output,
    shap_dir=None,
    *,
    risk_tags=None,
    var_limit=None,
    cvar_limit=None,
):
    tags = _risk_inputs(risk_tags, var_limit, cvar_limit)
    comparison_dir, training_dir, output = map(Path, (comparison_dir, training_dir, output))
    comparison = json.loads((comparison_dir / "manifest.json").read_text(encoding="utf-8"))
    training = json.loads((training_dir / "manifest.json").read_text(encoding="utf-8"))
    gate = _authorize(comparison, training)
    model_id = comparison["checkpoint_sha256"]
    provenance = {
        "run_id": training["run_id"],
        "dataset_id": gate["dataset_id"],
        "source_use_policy": gate["source_use_policy"],
        "public_serving_allowed": gate["public_serving_allowed"],
        "redistribution_allowed": False,
        "training_approved": False,
        "status": "unverified",
        "limitations": gate["limitations"],
    }

    allocation = _read(comparison_dir, "allocation_history")
    for column in ("return_start", "return_end"):
        allocation[column] = pd.to_datetime(allocation[column], utc=True)
    assets = [
        column
        for column in allocation.columns
        if column
        not in {"return_start", "return_end", "return", "nav", "turnover", "cost", "strategy"}
        and column != "CASH"
    ]
    ppo = allocation[allocation.strategy.eq("ppo")].sort_values("return_end")
    weights = ppo[[*assets, "CASH"]].clip(lower=0.0)
    if ((weights.sum(axis=1) - 1).abs() > _WEIGHT_TOLERANCE).any():
        raise ValueError("PPO weights do not sum to one")
    weights = weights.div(weights.sum(axis=1), axis=0)
    shap_result = _load_shap(shap_dir, model_id, [*assets, "CASH"]) if shap_dir else None
    output.mkdir(parents=True, exist_ok=False)

    # 1) 결정 표. SHAP이 있으면 같은 관측에서 계산한 목표 비중, 없으면 평가 시각의 보유 비중.
    if shap_result is not None:
        targets = _target_weights(
            shap_result.predictions[[*assets, "CASH"]], (training.get("config") or {}).get("env")
        )
        decisions = targets.assign(as_of=[_iso(at) for at in targets.index])
        semantics = (
            "PPO deterministic target weights "
            "(clipped policy means mapped by the training action_mode)"
        )
    else:
        decisions = weights.assign(as_of=ppo.return_end.map(_iso))
        semantics = "PPO holding weights at each test valuation time after next-open fills"
    decisions = decisions[["as_of", *assets, "CASH"]]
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
            "semantics": semantics,
            "decisions": {"path": "decisions.csv", "sha256": table_sha},
            "provenance": provenance,
        },
    )

    # 2) 백테스트 지표: Test 구간의 세 전략과 PPO의 Train·Validation 진단.
    def span(frame):
        return _iso(frame.return_start.min()), _iso(frame.return_end.max())

    test_start, test_end = span(ppo)
    records = [
        {
            "strategy": row["strategy"],
            "window": "test",
            "start": test_start,
            "end": test_end,
            "metrics": _metrics(row),
        }
        for row in _read(comparison_dir, "strategy_metrics").to_dict("records")
        if row["strategy"] in _STRATEGIES and row["complete"]
    ]
    general = _read(comparison_dir, "generalization_metrics")
    paths = _read(comparison_dir, "generalization_nav")
    for column in ("return_start", "return_end"):
        paths[column] = pd.to_datetime(paths[column], utc=True)
    for row in general.to_dict("records"):
        if row["period"] == "test" or not row["complete"]:
            continue
        start, end = span(paths[paths.period.eq(row["period"])])
        records.append(
            {
                "strategy": "ppo",
                "window": row["period"],
                "start": start,
                "end": end,
                "metrics": _metrics(row),
            }
        )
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
    as_of = test_end
    nav = _read(comparison_dir, "nav_history")
    nav["evaluation_at"] = pd.to_datetime(nav.evaluation_at, utc=True)
    curves = {
        name: frame.sort_values("evaluation_at")
        for name, frame in nav.groupby("strategy")
        if name in _STRATEGIES
    }

    def series(frame, values, name):
        return [
            {"timestamp": _iso(at), "value": _finite(value), "series": name}
            for at, value in zip(frame.evaluation_at, values)
        ]

    latest = weights.iloc[-1]
    ppo_nav = curves["ppo"].nav
    learning = pd.read_csv(training_dir / "curves.csv").drop_duplicates("timesteps", keep="last")
    validation = training.get("validation", {}).get("history", [])
    ppo_metrics = next(r["metrics"] for r in records if r["strategy"] == "ppo")
    baseline = next(
        (
            r["metrics"]
            for r in records
            if r["strategy"] == "equal_weight" and r["window"] == "test"
        ),
        {},
    )
    sections = {
        "portfolio": {
            "weights": {
                "asset_weights": [
                    {"asset": asset, "weight": float(latest[asset])} for asset in assets
                ],
                "cash_weight": float(latest["CASH"]),
            },
            "cumulative_returns": series(curves["ppo"], ppo_nav - 1, "portfolio"),
        },
        "rl_performance": {
            "learning_curve": [
                {"step": int(step), "value": _finite(value), "series": "episode_reward"}
                for step, value in zip(learning.timesteps, learning.reward_smoothed)
            ]
            + [
                {
                    "step": int(item["timesteps"]),
                    "value": _finite(item["score"]),
                    "series": "validation_sharpe",
                }
                for item in validation
            ],
            "metrics": [
                {"strategy": r["strategy"], "metrics": r["metrics"]}
                for r in records
                if r["window"] == "test"
            ],
            "comparison": [
                point
                for name, frame in curves.items()
                for point in series(frame, frame.nav - 1, name)
            ],
        },
        "risk_monitor": {
            "var_95": ppo_metrics.get("var_95"),
            "cvar_95": ppo_metrics.get("cvar_95"),
            # 학습·평가 환경의 Safe-Guard 낙폭 한도(설정값). 없으면 표시하지 않는다.
            "mdd_limit": _finite((training.get("config") or {}).get("env", {}).get("mdd_limit")),
            "drawdown": series(curves["ppo"], ppo_nav / ppo_nav.cummax() - 1, "portfolio"),
        },
    }
    stamps = dict.fromkeys(sections, as_of)
    risk = _enrich_risk(sections["risk_monitor"], baseline, as_of, tags, var_limit, cvar_limit)
    sections["risk_monitor"] = risk
    stamps["risk_monitor"] = _risk_as_of(risk)
    if shap_result is not None:
        stamps["shap"], sections["shap"] = _shap_section(shap_result, targets)
    descriptors = {}
    for name, data in sections.items():
        sha = _write(
            output / "dashboard" / f"{name}.json",
            {"as_of": stamps[name], "model_id": model_id, "data": data},
        )
        descriptors[name] = {"path": f"{name}.json", "sha256": sha}
    dashboard_sha = _write(
        output / "dashboard" / "manifest.json",
        {"schema_version": 1, "sections": descriptors, "provenance": provenance},
    )

    env = {
        "API_POLICY_DECISIONS": "decisions/manifest.json",
        "API_POLICY_DECISIONS_SHA256": decisions_sha,
        "API_BACKTEST_DIR": "backtests",
        "API_BACKTEST_MANIFEST_SHA256": backtest_sha,
        "API_DASHBOARD_MANIFEST": "dashboard/manifest.json",
        "API_DASHBOARD_MANIFEST_SHA256": dashboard_sha,
    }
    if shap_result is not None:
        env["API_SHAP_DERIVED"] = "explanations/manifest.json"
        env["API_SHAP_DERIVED_SHA256"] = _export_shap(
            shap_result, output / "explanations", model_id, provenance
        )
    _write(
        output / "serving.env",
        "# 경로는 이 파일이 있는 폴더 기준. scripts/dev.sh가 절대 경로로 바꿔 API에 넘긴다.\n"
        + "".join(f"{key}={value}\n" for key, value in env.items()),
    )
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--training", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shap", type=Path, help="next_open_shap 결과(학습 PC에만 있는 원본)")
    parser.add_argument("--bundle", type=Path, help="기존 2018 W2 파생 서빙 묶음")
    parser.add_argument("--anova-report", type=Path, help="2018년 실험 집계가 있는 보고서 디렉터리")
    parser.add_argument(
        "--risk-tags", type=Path, help="RiskTag JSON 배열 또는 tags 배열을 담은 JSON"
    )
    parser.add_argument("--var-limit", type=float, help="VaR 한도의 양수 손실 비율")
    parser.add_argument("--cvar-limit", type=float, help="CVaR 한도의 양수 손실 비율")
    args = parser.parse_args(argv)
    risk_options = {
        "risk_tags": args.risk_tags,
        "var_limit": args.var_limit,
        "cvar_limit": args.cvar_limit,
    }
    if args.bundle:
        if args.comparison or args.training or args.shap:
            parser.error("--bundle excludes training export inputs")
        print(augment_bundle(args.bundle, args.output, args.anova_report, **risk_options))
    else:
        if not args.comparison or not args.training or args.anova_report:
            parser.error("training export requires --comparison and --training")
        print(
            export_derived(args.comparison, args.training, args.output, args.shap, **risk_options)
        )


if __name__ == "__main__":
    main()
