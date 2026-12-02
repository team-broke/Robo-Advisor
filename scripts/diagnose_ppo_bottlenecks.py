"""Run PPO bottleneck controls and optional local, reviewed Train/Validation replays."""

import argparse
import io
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.backtest.next_open_comparison import (
    _rollout,
    load_reviewed_checkpoint,
    replay_period,
)
from robo_advisor.experiments.ppo_bottleneck import (
    action_attribution,
    distribution,
    lagged_factor_score,
    monthly_ics,
    reward_trace,
)
from robo_advisor.experiments.ppo_bottleneck_control import run_control
from robo_advisor.ops.ppo_preflight import sha256
from robo_advisor.rl.evaluation import evaluation_env_config
from robo_advisor.rl.training import seed_everything

NETWORKS = (256, 128, 64, 32)


def _descriptor(root, path):
    file = root / path
    return {"path": file.relative_to(root).as_posix(), "sha256": sha256(file.read_bytes())}


def _replay(env, model, dates, recorded_actions=None):
    obs, info = env.reset(seed=0)
    actions, means, stds, current, targets, realized, rows = [], [], [], [], [], [], []
    for start, end in zip(dates, dates[1:]):
        current.append(info["weights"].copy())
        with torch.no_grad():
            tensor, _ = model.policy.obs_to_tensor(obs)
            normal = model.policy.get_distribution(tensor).distribution
            means.append(normal.mean.cpu().numpy().ravel())
            stds.append(normal.stddev.cpu().numpy().ravel())
        action, _ = model.predict(obs, deterministic=True)
        actions.append(action)
        obs, _, terminated, truncated, info = env.step(action)
        if (info["reward_start_at"], info["reward_end_at"]) != (start, end):
            raise ValueError("replay diverged from the reviewed decision calendar")
        targets.append(info["target_weights"])
        realized.append(info["weights"])
        rows.append(info)
        if terminated or truncated:
            break
    complete = (
        len(rows) == len(dates) - 1
        and info["execution_complete"]
        and info["reason"] == "data_exhausted"
    )
    logs = [row["portfolio_log_return"] for row in rows]
    if recorded_actions is not None and complete:
        recorded_actions.extend(actions)
    sampled = np.random.default_rng(109).normal(np.asarray(means), np.asarray(stds))
    metrics = calculate_metrics(pd.Series(np.expm1(logs), index=dates[1 : len(rows) + 1]))
    return {
        "complete": complete,
        "reason": info["reason"],
        "transitions": len(rows),
        "metrics": {
            key: float(metrics[key]) if complete and np.isfinite(metrics[key]) else None
            for key in ("sharpe", "mdd", "cumulative_return", "volatility")
        },
        "raw_action_mean": distribution(means),
        "gaussian_std_by_slot": np.mean(stds, axis=0).tolist(),
        "shadow_sample_raw_action": distribution(sampled),
        "shadow_sample_clip_fraction": float((np.abs(sampled) > 20).mean()),
        "clipped_logit": distribution(actions),
        "clipped_logit_fraction": float((np.abs(means) > 20).mean()),
        "target_change_l1": distribution(np.abs(np.diff(targets, axis=0)).sum(axis=1)),
        "target_vs_realized_l1": distribution(np.abs(np.subtract(targets, realized)).sum(axis=1)),
        "actual_turnover": distribution([row["turnover"] for row in rows]),
        "actual_band_suppression_rate": float(
            np.mean([not row["order_submitted"] for row in rows])
        ),
        "fixed_state_counterfactual": action_attribution(actions, current),
        "fixed_path_reward": reward_trace(logs),
    }


def _tilt_replays(subset, env_config, actions, decisions):
    """Freeze one checkpoint's logits and recompute holdings separately for each setting."""
    if len(actions) != len(decisions) - 1:
        return {"status": "unavailable", "reason": "reference policy replay incomplete"}
    results = {}
    for multiplier in (1, 20):
        for band in (0.0, 0.01, 0.02):
            config = env_config.model_copy(update={"action_mode": "tilt", "trade_band": band})
            with subset.execution.environment(subset.returns.index, config, ()) as env:
                env.reset(seed=0)
                rows = []
                for action, start, end in zip(actions, decisions, decisions[1:]):
                    _, _, terminated, truncated, info = env.step(
                        np.clip(action * multiplier, -20, 20)
                    )
                    if (info["reward_start_at"], info["reward_end_at"]) != (start, end):
                        raise ValueError("tilt replay diverged from the reviewed decision calendar")
                    rows.append(info)
                    if terminated or truncated:
                        break
            results[f"div{20 // multiplier}_band{band}"] = {
                "complete": len(rows) == len(actions)
                and info["reason"] == "data_exhausted"
                and info["execution_complete"],
                "transitions": len(rows),
                "suppression_rate": float(np.mean([not row["order_submitted"] for row in rows])),
                "turnover_sum": float(sum(row["turnover"] for row in rows)),
            }
    return results


def _fixed_policies(subset, env_config, decisions):
    assets = len(subset.returns.columns)
    risky_equal = np.r_[np.full(assets, 1 / assets), 0]
    all_slots = np.full(assets + 1, 1 / (assets + 1))
    month = None

    def monthly_equal(at, valuation):
        nonlocal month
        new_month = valuation.tz_convert("Asia/Seoul").strftime("%Y-%m")
        if new_month == month:
            return None
        month = new_month
        return risky_equal

    result = {}
    for name, actor in (
        ("uniform_including_cash_daily", lambda *_: all_slots),
        ("risky_equal_weight_monthly", monthly_equal),
    ):
        path, _, complete, reason = _rollout(subset, env_config, decisions, actor=actor)
        metrics = calculate_metrics(path.set_index("return_end")["return"]) if complete else {}
        result[name] = {
            "complete": complete,
            "reason": reason,
            "transitions": len(path),
            **{key: metrics.get(key) for key in ("sharpe", "mdd", "cumulative_return")},
        }
    return result


def _signals(checked):
    # Prices from the reviewed tape at the available decision timestamps, not fill prices.
    periods = {p.name: p for p in checked.periods if p.name in {"train", "validation"}}
    end = pd.Timestamp(periods["validation"].end)
    dataset = checked.dataset
    retained = dataset.execution.decisions
    marks, _ = dataset.execution.tape.closing_panel(retained[retained < end])
    returns = marks.pct_change(fill_method=None)
    log = np.log1p(returns)
    candidates = {
        "momentum60": log.rolling(60).sum(),
        "momentum120": log.rolling(120).sum(),
        "momentum250": log.rolling(250).sum(),
        "momentum12_1": log.rolling(230).sum().shift(21),
        "factor_beta_ridge_proxy": lagged_factor_score(returns),
        "reversal5": -log.rolling(5).sum(),
    }
    results = {}
    for name, signal in candidates.items():
        values = {
            key: monthly_ics(signal, returns, pd.Timestamp(p.start), pd.Timestamp(p.end))
            for key, p in periods.items()
        }
        train, validation = values["train"], values["validation"]
        sign = 1 if train.size and train.mean() >= 0 else -1 if train.size else None
        results[name] = {
            "train": distribution(train),
            "train_sign": sign,
            "validation_raw": distribution(validation),
            "validation_oriented": distribution(validation * sign) if sign else None,
        }
    return results


def reviewed_financial(root):
    results = {"training_approved": False, "runs": {}}
    for size in NETWORKS:
        run_id = f"w2-return-s42-arch{size}-25k-pr176"
        run_path = Path("artifacts/training") / run_id / "manifest.json"
        best_path = Path("models") / run_id / "best_model.zip"
        spec_path = Path("inputs") / f"preflight-return-s42-arch{size}-25k.json"
        spec = {
            "training_manifest": _descriptor(root, run_path),
            "checkpoint": _descriptor(root, best_path),
            "preflight": _descriptor(root, spec_path),
        }
        checked, best, run, provenance = load_reviewed_checkpoint(spec, root)
        if run["status"] != "completed" or run["run_id"] != run_id:
            raise ValueError("trusted local run identity or completion differs")
        if size == NETWORKS[0]:
            results["signal_ic"] = _signals(checked)
        final_bytes = (root / "models" / run_id / "final_model.zip").read_bytes()
        final_digest = sha256(final_bytes)
        if run["checkpoint_sha256"]["final_model.zip"] != final_digest:
            raise ValueError("final checkpoint digest mismatch")
        final = PPO.load(io.BytesIO(final_bytes), device="cpu")
        output = {
            "provenance": provenance,
            "final_sha256": final_digest,
            "seed": checked.config.seed,
            "best_trained_through": run["validation"]["best"].get("trained_through"),
            "recorded_initial_validation_sharpe": run["validation"]["history"][0]["score"],
            "slices": {},
        }
        # Use training Validation's configured Safe-Guard, the one used to select best_model.
        env_config = evaluation_env_config(checked.config.env)
        for period in checked.periods:
            if period.name not in {"train", "validation"}:
                continue
            subset, dates = replay_period(checked, period)
            subset.execution.check_coverage(subset.returns.index, env_config.lookback)
            actions = [] if size == NETWORKS[0] and period.name == "validation" else None
            with subset.execution.environment(subset.returns.index, env_config, ()) as env:
                if subset.risk_tags:
                    raise ValueError("this W2 profile expects no risk-tag inputs")
                seed_everything(checked.config.seed, "cpu")
                initial = PPO(
                    "MlpPolicy",
                    env,
                    seed=checked.config.seed,
                    device="cpu",
                    policy_kwargs={"net_arch": checked.config.ppo.net_arch.model_dump()},
                    **checked.config.ppo.model_dump(exclude={"net_arch"}),
                )
                output["slices"][period.name] = {
                    label: _replay(env, model, dates, actions if label == "best" else None)
                    for label, model in (("initial", initial), ("best", best), ("final", final))
                }
            if actions is not None:
                output["validation_frozen_logit_tilt_replays"] = _tilt_replays(
                    subset, env_config, actions, dates
                )
                results["validation_no_learning"] = _fixed_policies(subset, env_config, dates)
        initial_score = output["slices"]["validation"]["initial"]["metrics"]["sharpe"]
        output["initial_reconstructed_matches"] = initial_score is not None and bool(
            np.isclose(initial_score, output["recorded_initial_validation_sharpe"], atol=1e-6)
        )
        results["runs"][str(size)] = output
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, help="trusted, local #176 input/run bundle")
    parser.add_argument("--control-steps", type=int, default=4096)
    parser.add_argument("--base-commit", required=True, help="git rev-parse HEAD of the checkout")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = {
        "training_approved": False,
        "evaluation_splits": ["train", "validation"],
        "environment": {name: version(name) for name in ("torch", "stable-baselines3", "numpy")},
        "base_commit": args.base_commit,
    }
    if args.run_root:
        result["reviewed_financial"] = reviewed_financial(args.run_root.resolve(strict=True))
    result["synthetic_control"] = run_control(args.control_steps)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
