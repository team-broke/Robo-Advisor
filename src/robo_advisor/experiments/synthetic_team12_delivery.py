"""Export a shareable synthetic Team12 PPO pilot and its local API service."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import shutil

from fastapi import HTTPException
from fastapi.testclient import TestClient
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
import uvicorn

from robo_advisor.api.app import create_app
from robo_advisor.api.lifecycle import PreloadSettings, _load_optimizer, _manifest
from robo_advisor.api.schemas import OptimizeRequest
from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.backtest.mvo_backtest import run_mvo_backtest
from robo_advisor.data.snapshot import write_frame
from robo_advisor.experiments.synthetic_allocation import PROFILES, personalize
from robo_advisor.experiments.synthetic_team12 import ASSETS, GROUPS
from robo_advisor.explain.policy import ObservationLayout
from robo_advisor.ops.ppo_preflight import json_bytes, object_json
from robo_advisor.rl.accounting import rebalance_step
from robo_advisor.rl.curves import load_episodes, smooth_curves
from robo_advisor.rl.evaluation import evaluation_env_config
from robo_advisor.rl.training import TrainingConfig, TrainingDataset, _make_env
from robo_advisor.api.services import NotFoundError

RUN = "synthetic-team12-return-seed42"
NAMES = [*ASSETS, "CASH"]
STATUS = {
    "kind": "synthetic",
    "training_approved": False,
    "formal_performance_decision": "withheld",
}


def write_json(path, data):
    path.write_bytes(json_bytes(data))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def plot(path, title, ylabel, frame=None, *, stacked=False):
    fig = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    if stacked:
        frame.plot.area(ax=ax, alpha=0.8)
    else:
        frame.plot(ax=ax)
    ax.set(title=f"SYNTHETIC | {title}", ylabel=ylabel)
    ax.grid(alpha=0.22)
    fig.savefig(path, dpi=220)


def softmax(logits):
    values = np.exp(logits - np.max(logits))
    return values / values.sum()


def evaluate(model, dataset, config, profile=None):
    env = _make_env(dataset, evaluation_env_config(config), seed=42)
    try:
        obs, first = env.reset(seed=42)
        rows = []
        while True:
            at = first["timestamp"]
            action, _ = model.predict(obs, deterministic=True)
            raw = softmax(action)
            target = raw if profile is None else personalize(raw, profile)[0]
            submitted = (
                action if profile is None else np.clip(np.log(np.maximum(target, 1e-15)), -20, 20)
            )
            following, _, done, stop, info = env.step(submitted)
            rows.append(
                (
                    at,
                    info["timestamp"],
                    obs.copy(),
                    raw,
                    info["nav"] / first["nav"] - 1,
                    info["turnover"],
                    info["target_weights"],
                    info["weights"],
                )
            )
            obs, first = following, info
            if done or stop:
                return rows, info["reason"]
    finally:
        env.close()


def monthly(returns, target, commission, slippage):
    weights = np.r_[np.zeros(len(target) - 1), 1.0]
    nav, month = 1.0, None
    daily, turnovers = [], []
    for at, row in returns.iterrows():
        next_month = (at.year, at.month)
        step = rebalance_step(
            nav,
            weights,
            target if month != next_month else weights,
            row.to_numpy(),
            commission,
            slippage,
        )
        daily.append(step.nav / nav - 1)
        turnovers.append(step.turnover)
        nav, weights, month = step.nav, step.weights, next_month
    return pd.Series(daily, index=returns.index), np.mean(turnovers)


def collect_results(raw, model, config, stage, out):
    split = object_json((stage / "splits.json").read_bytes())
    start, end = pd.Timestamp(split["test"]), pd.Timestamp(split["end_exclusive"])
    index = raw[0].index
    first = index.searchsorted(start)
    mask = slice(first - config.env.lookback, (index < end).sum())
    history = TrainingDataset(*(frame.iloc[mask] for frame in raw), (), {})
    expected = index[(index >= start) & (index < end)]
    if first < 252:
        raise ValueError("MVO requires at least 252 strictly prior observations")
    costs = dict(commission_rate=config.env.commission_rate, slippage_rate=config.env.slippage_rate)
    mvo = run_mvo_backtest(raw[0], start=start, end=end, **costs)
    ew, ew_turnover = monthly(raw[0].loc[expected], np.r_[np.ones(12) / 12, 0], *costs.values())
    market_frame = raw[0].loc[expected]
    # Two hypothetical index legs; no KOSPI or S&P 500 market data is used.
    indices = pd.DataFrame(
        {
            "proxy_1": market_frame.iloc[:, :4].mean(axis=1),
            "proxy_2": market_frame.iloc[:, 4:].mean(axis=1),
        }
    )
    benchmark, _ = monthly(indices, np.array([0.5, 0.5, 0]), 0, 0)
    paths = {"mvo": mvo.returns, "equal_weight": ew, "synthetic_index_50_50": benchmark}
    turnovers = {
        "mvo": mvo.rebalances.turnover.sum() / len(expected),
        "equal_weight": ew_turnover,
        "synthetic_index_50_50": 0.0,
    }
    completed = {strategy: True for strategy in paths}
    allocation = []
    for profile in (None, *PROFILES):
        name = profile or "ppo_raw"
        rows, reason = evaluate(model, history, config.env, profile)
        paths[name] = pd.Series(
            [row[4] for row in rows], index=pd.DatetimeIndex([row[1] for row in rows])
        )
        completed[name] = paths[name].index.equals(expected) and reason == "data_exhausted"
        turnovers[name] = np.mean([row[5] for row in rows])
        allocation.extend(
            {
                "strategy": name,
                "decision_at": row[0],
                **dict(zip(NAMES, row[6])),
                "kind": "synthetic",
            }
            for row in rows
        )
        if profile is None:
            original = rows
    records = {}
    for name, path in paths.items():
        comparison = benchmark if completed[name] else None
        values = calculate_metrics(path, comparison)
        records[name] = {
            **{k: float(v) if np.isfinite(v) else None for k, v in values.items()},
            "turnover": float(turnovers[name]),
            "rows": len(path),
            "complete": completed[name],
            **STATUS,
        }
    metrics = pd.DataFrame.from_dict(records, orient="index")
    metrics.to_csv(out / "backtest" / "metrics.csv", index_label="strategy")
    write_json(out / "backtest" / "metrics.json", records)
    alloc = pd.DataFrame(allocation)
    alloc.to_csv(out / "backtest" / "historical-target-weights.csv", index=False)
    nav = pd.DataFrame({name: (1 + path).cumprod() for name, path in paths.items()})
    nav.to_csv(out / "backtest" / "nav.csv", index_label="return_end")
    plot(
        out / "charts" / "nav.png", "Held-out NAV (partial paths end early)", "NAV", nav.iloc[:, :4]
    )
    drawdown = 1 - nav / nav.cummax().clip(lower=1)
    plot(
        out / "charts" / "drawdown.png",
        "Held-out drawdown",
        "Fraction of peak NAV",
        drawdown.iloc[:, :4],
    )
    return original, metrics


def comparisons(rows, labels, out):
    records = []
    for at, _, _, raw, *_ in rows:
        for profile in PROFILES:
            weights, reasons = personalize(raw, profile)
            records.append(
                {
                    "decision_at": at,
                    "scenario": labels.at[at],
                    "profile": profile,
                    "reasons": "|".join(reasons),
                    "kind": "synthetic",
                    **{f"raw_{name}": float(w) for name, w in zip(NAMES, raw)},
                    **dict(zip(NAMES, weights)),
                    **{
                        f"group_{key}": weights[list(columns)].sum()
                        for key, columns in GROUPS.items()
                    },
                }
            )
    table = pd.DataFrame(records)
    table.to_csv(out / "backtest" / "profile-allocations.csv", index=False)
    groups = [f"group_{key}" for key in GROUPS]
    control = table[table.decision_at.eq(table.decision_at.iloc[0])].set_index("profile")
    control.to_csv(out / "backtest" / "same-market-profiles.csv")
    neutral = table[table.profile.eq(PROFILES[2])]
    scenario = neutral.groupby("scenario")[groups].mean()
    scenario.to_csv(out / "backtest" / "same-profile-markets.csv")
    for name, title, frame in (
        ("profiles", "Same observation, different profiles", control[groups]),
        ("scenarios", "Balanced profile across market scenarios", scenario),
    ):
        fig = Figure(figsize=(11, 5), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        frame.set_axis(range(1, len(frame) + 1)).plot.bar(stacked=True, ax=ax, rot=0)
        ax.set(title=f"SYNTHETIC | {title}", ylabel="Weight", xlabel="Row in accompanying CSV")
        fig.savefig(out / "charts" / f"{name}.png", dpi=220)
    plot(
        out / "charts" / "allocation.png",
        "Balanced profile through Test",
        "Weight",
        neutral.set_index("decision_at")[groups],
        stacked=True,
    )
    if control[groups].drop_duplicates().shape[0] < 2 or scenario.drop_duplicates().shape[0] < 4:
        raise ValueError("Demonstration did not produce allocation differences")


class ProfileRequest(OptimizeRequest):
    profile: str


def local_api(root, *, checkpoint_sha256=None, policy_sha256=None):
    config = object_json((root / "api" / "service.json").read_bytes())
    if config["kind"] != "synthetic" or config["training_approved"] is not False:
        raise ValueError("The demonstration only accepts its own synthetic bundle")
    settings = PreloadSettings(
        _env_file=None,
        checkpoint_path=root / "models" / "best_model.zip",
        checkpoint_sha256=checkpoint_sha256 or config["model_id"],
        policy_manifest=root / "manifests" / "policy-manifest.json",
        policy_manifest_sha256=policy_sha256 or config["policy_manifest_sha256"],
        backtest_dir=None,
        dashboard_manifest=None,
        shap_dir=None,
        research_manifest=None,
        database_url=None,
    )

    def load_synthetic_optimizer(settings):
        manifest = _manifest(settings.policy_manifest, settings.policy_manifest_sha256)
        if (
            manifest.get("kind") != "synthetic"
            or manifest.get("training_approved") is not False
            or tuple(manifest.get("assets", ())) != ASSETS
        ):
            raise ValueError("Policy manifest is not a synthetic Team12 export")
        return _load_optimizer(settings)

    app = create_app(preload_settings=settings, loaders={"optimizer": load_synthetic_optimizer})
    app.title = "Synthetic Team12 PPO demo"

    @app.middleware("http")
    async def mark_synthetic(request, call_next):
        response = await call_next(request)
        response.headers["X-Result-Kind"] = "synthetic"
        response.headers["X-Training-Approved"] = "false"
        return response

    @app.post("/demo/profile-allocation")
    def allocate(body: ProfileRequest):
        if body.profile not in PROFILES:
            raise HTTPException(422, "Unknown profile classification")
        optimizer = app.state.services.optimizer
        if optimizer is None:
            raise HTTPException(503, "Synthetic optimizer unavailable")
        try:
            prediction = optimizer.optimize(body.as_of)
        except NotFoundError as exc:
            raise HTTPException(404, "No observation at requested timestamp") from exc
        by_asset = {item.asset: item.weight for item in prediction.asset_weights}
        raw = np.array([*(by_asset[name] for name in ASSETS), prediction.cash_weight])
        adjusted, reasons = personalize(raw, body.profile)
        return {
            **STATUS,
            "profile": body.profile,
            "as_of": body.as_of,
            "model_id": optimizer.model_id,
            "ppo_weights": dict(zip(NAMES, raw.tolist())),
            "recommended_weights": dict(zip(NAMES, adjusted.tolist())),
            "risk_constraints_applied": bool(reasons),
            "reasons": reasons,
        }

    return app


def verify_api(root):
    config = object_json((root / "api" / "service.json").read_bytes())
    at = config["example_as_of"]
    with TestClient(local_api(root)) as client:
        health = client.get("/health")
        assert health.status_code == 200 and health.json()["services"]["optimizer"]
        answers = {}
        requests = [{"as_of": at, "profile": profile} for profile in PROFILES]
        for request in requests + requests[:1]:
            response = client.post("/demo/profile-allocation", json=request)
            assert response.status_code == 200, response.text
            assert response.headers["X-Result-Kind"] == "synthetic"
            body = response.json()
            assert body["profile"] == request["profile"] and len(body["recommended_weights"]) == 13
            if body["profile"] in answers:
                assert answers[body["profile"]] == body
            answers[body["profile"]] = body
        raw = client.post("/optimize", json={"as_of": at})
        assert raw.status_code == 200 and raw.json()["model_id"] == config["model_id"]
        missing = (pd.Timestamp(at) - pd.Timedelta(minutes=1)).isoformat()
        assert client.post("/optimize", json={"as_of": missing}).status_code == 404
    for failure in ({"checkpoint_sha256": "0" * 64}, {"policy_sha256": "0" * 64}):
        with TestClient(local_api(root, **failure)) as client:
            assert client.post("/optimize", json={"as_of": at}).status_code == 503
    write_json(
        root / "api" / "responses.json",
        {
            **STATUS,
            "health": 200,
            "optimize": 200,
            "missing_timestamp": 404,
            "bad_pin": 503,
            "raw_response": raw.json(),
            "profiles": answers,
        },
    )


def create(stage, out, expected_model_sha256):
    manifest_path = stage / "training" / RUN / "manifest.json"
    run = object_json(manifest_path.read_bytes())
    gate = run["input_gate"]
    if gate["kind"] != "synthetic_test" or gate["training_approved"] is not False:
        raise ValueError("Source must be the isolated synthetic pilot")
    config = TrainingConfig.model_validate(run["config"], context={"smoke": True})
    raw = []
    for name in ("returns", "rsi", "macd"):
        file = f"{name}.parquet"
        payload = (stage / "data" / file).read_bytes()
        if sha256(payload).hexdigest() != gate["file_sha256"][file]:
            raise ValueError("Input Parquet hash differs from the training manifest")
        frame = pd.read_parquet(BytesIO(payload))
        if tuple(frame.columns) != ASSETS:
            raise ValueError("Unexpected synthetic asset order")
        raw.append(frame)
    model_path = stage / "models" / RUN / "best_model.zip"
    checkpoint = model_path.read_bytes()
    model_id = sha256(checkpoint).hexdigest()
    if model_id != expected_model_sha256:
        raise ValueError("Checkpoint pin mismatch")
    model = PPO.load(BytesIO(checkpoint), device="cpu")
    layout = ObservationLayout(ASSETS, config.env.lookback)
    out.mkdir()
    for name in (
        "models",
        "observations",
        "manifests",
        "configs",
        "logs",
        "charts",
        "backtest",
        "api",
        "tests",
    ):
        (out / name).mkdir()
    (out / "models" / "best_model.zip").write_bytes(checkpoint)
    shutil.copyfile(model_path.with_name("final_model.zip"), out / "models" / "final_model.zip")
    shutil.copyfile(manifest_path, out / "manifests" / "run_manifest.json")
    shutil.copyfile(stage / "training-config.json", out / "configs" / "training-config.json")
    shutil.copyfile(stage / "splits.json", out / "configs" / "splits.json")
    shutil.copytree(stage / "data", out / "configs" / "synthetic-inputs")
    shutil.copyfile(stage / "features-72.parquet", out / "configs" / "features-72.parquet")
    shutil.copyfile(stage / "regimes-audit-only.csv", out / "configs" / "regimes-audit-only.csv")
    shutil.copyfile(manifest_path.parent / "train.log", out / "logs" / "train.log")
    episodes = load_episodes(manifest_path.parent)
    smooth = smooth_curves(episodes)
    episodes.assign(kind="synthetic").to_csv(out / "logs" / "episodes.csv", index=False)
    shutil.copytree(manifest_path.parent / "monitor", out / "logs" / "monitor")
    for name, y, values in (
        ("episode-reward", "Log reward", episodes.reward),
        ("episode-length", "Steps", episodes.length),
        (
            "safe-guard-rate",
            "Trailing 20-episode fraction",
            episodes.safeguard.rolling(20, min_periods=1).mean(),
        ),
    ):
        plot(
            out / "charts" / (name + ".png"),
            name.replace("-", " "),
            y,
            pd.Series(values.to_numpy(), index=episodes.timesteps, name=name),
        )
    smooth.assign(kind="synthetic").to_csv(out / "logs" / "smoothed-curves.csv", index=False)
    rows, metrics = collect_results(raw, model, config, stage, out)
    labels = pd.read_csv(stage / "regimes-audit-only.csv", index_col=0, parse_dates=True).scenario
    comparisons(rows, labels, out)
    # Save the entire decision-state path actually seen by the PPO in the held-out evaluation.
    obs = layout.to_frame(
        np.stack([row[2] for row in rows]), index=pd.DatetimeIndex([row[0] for row in rows])
    )
    file = out / "observations" / "held-out.parquet"
    descriptor = write_frame(obs, file)
    # API artifact descriptors must be inside the policy manifest directory.
    local_obs = out / "manifests" / file.name
    shutil.copyfile(file, local_obs)
    manifest = out / "manifests" / "policy-manifest.json"
    write_json(
        manifest,
        {
            **STATUS,
            "model_id": model_id,
            "assets": list(ASSETS),
            "lookback": layout.lookback,
            "observations": {**descriptor, "path": local_obs.name},
        },
    )
    write_json(
        out / "api" / "service.json",
        {
            **STATUS,
            "model_id": model_id,
            "policy_manifest_sha256": digest(manifest),
            "example_as_of": obs.index[0].isoformat(),
            "observations": len(obs),
            "endpoint": "/demo/profile-allocation",
        },
    )
    (out / "api" / "environment.example").write_text(
        "API_CHECKPOINT_PATH=models/best_model.zip\n"
        f"API_CHECKPOINT_SHA256={model_id}\n"
        "API_POLICY_MANIFEST=manifests/policy-manifest.json\n"
        f"API_POLICY_MANIFEST_SHA256={digest(manifest)}\n",
        encoding="utf-8",
    )
    write_json(
        out / "manifests" / "delivery.json",
        {
            **STATUS,
            "run_id": RUN,
            "actual_timesteps": run["actual_timesteps"],
            "elapsed_seconds": (
                pd.Timestamp(run["finished_at"]) - pd.Timestamp(run["started_at"])
            ).total_seconds(),
            "file_sha256_at_training": gate["file_sha256"],
            "model_ids": {"best": model_id, "final": digest(out / "models" / "final_model.zip")},
            "observation_dimensions": len(layout.feature_names),
            "action_dimensions": 13,
            "test_observations": len(obs),
            "safeguard_episode_count": int(episodes.safeguard.sum()),
            "episodes": len(episodes),
            "normalization": "no external scaler; RSI / 100 in environment",
            "checkpoint_sha256_observed": "at packaging",
        },
    )
    lines = [
        "# 합성 PPO 성과",
        "",
        "| 전략 | 완주 | 누적수익률 | Sharpe | MDD |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name, row in metrics.iterrows():
        lines.append(
            f"| {name} | {row.complete} | {row.cumulative_return:.2%} |"
            f" {row.sharpe:.3f} | {row.mdd:.2%} |"
        )
    (out / "backtest" / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    verify_api(out)
    (out / "README.md").write_text(
        "# Synthetic Team12 PPO\n\n"
        "This is a synthetic service demonstration, with training_approved=false.\n"
        "The risk constraints are deterministic post-processing, not PPO outputs. "
        "Percentages in the report are synthetic experiment results.\n\n"
        "In the project Python environment run:\n\n"
        "    python -m robo_advisor.experiments.synthetic_team12_delivery "
        "serve PATH_TO_THIS_DIRECTORY\n\n"
        "The loopback server listens on port 8765. Use api/service.json for the exact timestamp. "
        "The profile endpoint takes an explicit label for demonstration "
        "and stores no account data. "
        "Production account lookup belongs in the authenticated frontend integration.\n",
        encoding="utf-8",
    )
    (out / "CHECKSUMS.sha256").write_text(
        "".join(
            f"{digest(file)}  {file.relative_to(out).as_posix()}\n"
            for file in sorted(out.rglob("*"))
            if file.is_file()
        ),
        encoding="utf-8",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("create")
    generate.add_argument("stage", type=Path)
    generate.add_argument("root", type=Path)
    generate.add_argument("--model-sha256", required=True)
    for name in ("serve", "verify-api"):
        sub.add_parser(name).add_argument("root", type=Path)
    args = parser.parse_args(argv)
    if args.command == "create":
        create(args.stage, args.root, args.model_sha256)
    elif args.command == "verify-api":
        verify_api(args.root)
    else:
        uvicorn.run(local_api(args.root), host="127.0.0.1", port=8765)


if __name__ == "__main__":
    main()
