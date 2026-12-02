"""Run paired A–D PPO ablations on generated next-open tapes only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.experiments.ppo_bottleneck import distribution
from robo_advisor.experiments.ppo_bottleneck_control import SEEDS, UpdateProbe
from robo_advisor.experiments.ppo_reward_state import RewardState
from robo_advisor.rl.market_execution import (
    AssetExecutionTape,
    MarketSessions,
    MarketTape,
    NextOpenPortfolioEnv,
    PointInTimeQuotes,
)
from robo_advisor.rl.training import seed_everything

ROLLOUT = 256
WARMUP = 72
TRAIN = (701, "2000-01-03", 384)
VALIDATION = (702, "2002-01-02", 256)
ARMS = {"A": ("A", 1, 0.0), "B": ("B", 1, 0.0), "C": ("C", 1, 0.0), "D": ("D", 1, 0.0)}
TILT_ARMS = {
    "tilt_reference": ("C", 1, 0.01),
    "tilt_scale_only": ("C", 20, 0.01),
    "tilt_band_only": ("C", 1, 0.0),
}


def synthetic_tapes(seed, start, active):
    """Generate two investable assets and a separate synthetic two-index market proxy."""
    days = pd.bdate_range(start, periods=WARMUP + active)
    seoul, ny = "Asia/Seoul", "America/New_York"

    def times(zone, hour, minute=0):
        offset = pd.Timedelta(hours=hour, minutes=minute)
        return (days + offset).tz_localize(zone).tz_convert("UTC")

    sessions = {
        "KRX": MarketSessions(times(seoul, 9), times(seoul, 15, 30)),
        "US": MarketSessions(times(ny, 9, 30), times(ny, 16)),
    }
    rng = np.random.default_rng(seed)
    n = len(days)
    tilt = np.repeat(rng.choice([-1, 1], (n + 11) // 12), 12)[:n] * 0.003
    common = rng.normal(0.0003, 0.002, n)
    fx_at = times(seoul, 8)
    fx = PointInTimeQuotes(pd.Series(1200.0, index=fx_at), fx_at, timing_status="synthetic")

    def asset(market, daily):
        clock = sessions[market]
        closes = 100 * np.exp(np.cumsum(daily))
        opens = np.r_[100.0, closes[:-1]] * np.exp(0.2 * daily)
        return AssetExecutionTape(
            market,
            "KRW" if market == "KRX" else "USD",
            PointInTimeQuotes(
                pd.Series(closes, index=clock.closes),
                clock.closes + pd.Timedelta(minutes=30),
                timing_status="synthetic",
            ),
            pd.Series(opens, index=clock.opens),
        )

    assets = {
        "SYNTH_KR": asset("KRX", common + tilt + rng.normal(0, 0.001, n)),
        "SYNTH_US": asset("US", common - tilt + rng.normal(0, 0.001, n)),
    }
    indices = {
        "INDEX_KR": asset("KRX", common + rng.normal(0, 0.001, n)),
        "INDEX_US": asset("US", common + rng.normal(0, 0.001, n)),
    }
    return (
        MarketTape(assets, sessions, fx=fx, fx_max_age="7d"),
        MarketTape(indices, sessions, fx=fx, fx_max_age="7d"),
        times(seoul, 15, 30)[1:],
    )


class ScaledAction(RewardState):
    """Use the existing bounded tilt transform after changing only its action scale."""

    def __init__(self, env, arm, scale):
        super().__init__(env, arm)
        self.scale = scale

    def step(self, action):
        return super().step(np.clip(action * self.scale, -20, 20))


def make_env(tape, dates, arm, *, training=False, tilt=False):
    state, scale, band = arm
    env = NextOpenPortfolioEnv(
        tape,
        dates,
        period_start=dates[WARMUP - 1],
        period_end=dates[-1] + pd.Timedelta(nanoseconds=1),
        lookback=20,
        reward_variant="sharpe",
        action_mode="tilt" if tilt else "softmax",
        trade_band=band,
        mdd_limit=0.15,
        commission_rate=0.00015,
        slippage_rate=0.0005,
        random_start=training,
        min_episode_steps=60 if training else 1,
        max_episode_steps=252 if training else None,
    )
    return ScaledAction(env, state, scale) if scale != 1 else RewardState(env, state)


class LoggedPPO(PPO):
    """Read optimizer outputs after each real PPO update."""

    def __init__(self, *args, **kwargs):
        self.update_logs = []
        super().__init__(*args, **kwargs)

    def train(self):
        super().train()
        logs = self.logger.name_to_value
        self.update_logs.append(
            {
                "collected_steps": self.num_timesteps,
                "approx_kl": float(logs["train/approx_kl"]),
                "entropy": -float(logs["train/entropy_loss"]),
                "clip_fraction": float(logs["train/clip_fraction"]),
            }
        )


class AblationProbe(UpdateProbe):
    def __init__(self):
        super().__init__()
        self.order_submitted = []

    def _on_step(self):
        self.order_submitted.extend(info["order_submitted"] for info in self.locals["infos"])
        return super()._on_step()


def shared_initialization(model, control):
    weights = model.policy.state_dict()
    for name, existing in control.items():
        parameter = weights[name]
        if parameter.shape == existing.shape:
            parameter.copy_(existing)
        else:
            if (
                parameter.ndim != 2
                or parameter.shape[0] != existing.shape[0]
                or parameter.shape[1] <= existing.shape[1]
            ):
                raise ValueError("only the first actor and critic input columns may grow")
            parameter.zero_()
            parameter[:, : existing.shape[1]].copy_(existing)
    model.policy.load_state_dict(weights)


def _evaluate(env, active_dates, reference, model=None):
    obs, reset = env.reset(seed=0)
    nav = reset["nav"]
    returns, cost, blocked, max_drawdown = [], 0.0, 0, 0.0
    current_month = None
    if reset["timestamp"] != active_dates[0] or not reference.index.equals(active_dates[1:]):
        raise ValueError("evaluation inputs and market proxy must share the fixed schedule")
    for start, end in zip(active_dates, active_dates[1:]):
        if model is None:
            month = end.tz_convert("Asia/Seoul").strftime("%Y-%m")
            target = np.array([0.5, 0.5, 0.0]) if month != current_month else None
            obs, _, terminated, truncated, info = env.unwrapped.step_target(target)
            current_month = month
        else:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            blocked += not info["order_submitted"]
        if (info["reward_start_at"], info["reward_end_at"]) != (start, end):
            raise ValueError("evaluation diverged from the fixed schedule")
        returns.append(info["nav"] / nav - 1)
        nav = info["nav"]
        cost += info["cost"]
        max_drawdown = max(max_drawdown, info["safeguard"]["drawdown"])
        if terminated or truncated:
            break
    complete = (
        len(returns) == len(reference)
        and info["reason"] == "data_exhausted"
        and info["execution_complete"]
    )
    result = {
        "complete": complete,
        "reason": info["reason"],
        "transitions": len(returns),
        "total_cost_in_initial_nav_units": float(cost),
        "suppression_rate": float(blocked / len(returns)) if model is not None else None,
    }
    if complete:
        values = pd.Series(returns, index=reference.index)
        metrics = calculate_metrics(values, reference)
        result.update(
            sharpe=float(metrics["sharpe"]),
            max_drawdown=float(max_drawdown),
            cumulative_excess_market=float(nav / reset["nav"] - (1 + reference).prod()),
            cumulative_return=float(metrics["cumulative_return"]),
        )
    return result


def _train_pair(train, validation, active_dates, reference, *, seed, steps, control):
    model = LoggedPPO(
        "MlpPolicy",
        train,
        seed=seed,
        device="cpu",
        n_steps=ROLLOUT,
        batch_size=64,
        n_epochs=4,
        policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
    )
    if control is not None:
        shared_initialization(model, control)
    initial = {name: param.detach().clone() for name, param in model.policy.state_dict().items()}
    untrained = _evaluate(validation, active_dates, reference, model)
    probe = AblationProbe()
    hooks = [p.register_hook(probe.gradient) for p in model.policy.parameters()]
    hooks.append(model.policy.optimizer.register_step_pre_hook(probe.optimizer_step))
    error = None
    try:
        seed_everything(seed, "cpu")
        model.learn(total_timesteps=steps, callback=probe)
        trained = _evaluate(validation, active_dates, reference, model)
    except (ArithmeticError, RuntimeError, ValueError) as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
        trained = {"complete": False, "reason": "training_or_evaluation_error"}
    finally:
        for hook in hooks:
            hook.remove()
    return (
        {
            "seed": seed,
            "steps": model.num_timesteps,
            "untrained": untrained,
            "trained": trained,
            "error": error,
            "updates": model.update_logs,
            "reward": distribution(probe.rewards),
            "gradient_preclip": distribution(probe.norms),
            "gradient_clipped_fraction": (
                float(np.mean(np.asarray(probe.norms) > model.max_grad_norm))
                if probe.norms
                else None
            ),
            "training_suppression_rate": (
                float(1 - np.mean(probe.order_submitted)) if probe.order_submitted else None
            ),
        },
        initial,
    )


def summarize(results):
    """Compute paired changes without silently dropping failed seeds."""
    changes = {}
    for name, runs in results.items():
        values = [run["trained"] for run in runs]
        changes[name] = {"complete_seeds": sum(row["complete"] for row in values)}
        for field in (
            "sharpe",
            "gain_over_untrained",
            "gain_over_equal",
            "cumulative_excess_market",
            "max_drawdown",
            "total_cost_in_initial_nav_units",
            "suppression_rate",
        ):
            numbers = [row.get(field) for row in values]
            changes[name][field] = (
                {"mean": float(np.mean(numbers)), "sample_std": float(np.std(numbers, ddof=1))}
                if None not in numbers and len(numbers) >= 2
                else None
            )
    return changes


def paired_sharpe(results):
    pairs = [("A", "B"), ("B", "C"), ("C", "D")]
    if "tilt_reference" in results:
        pairs.extend((("tilt_reference", "tilt_scale_only"), ("tilt_reference", "tilt_band_only")))
    comparisons = {}
    for before, after in pairs:
        deltas = {}
        for base, changed in zip(results[before], results[after], strict=True):
            if base["seed"] != changed["seed"] or base["seed"] in deltas:
                raise ValueError("seed mismatch in paired comparison")
            x, y = base["trained"].get("sharpe"), changed["trained"].get("sharpe")
            deltas[base["seed"]] = y - x if x is not None and y is not None else None
        values = list(deltas.values())
        comparisons[f"{after}_minus_{before}"] = {
            "by_seed": deltas,
            "mean": float(np.mean(values)) if values and None not in values else None,
            "sample_std": (
                float(np.std(values, ddof=1)) if len(values) >= 2 and None not in values else None
            ),
        }
    return comparisons


def run(steps, *, diagnose_tilt_if_needed=False):
    if steps < ROLLOUT or steps % ROLLOUT:
        raise ValueError("steps must be a positive multiple of 256")
    torch.set_num_threads(1)
    tr_tape, _, tr_dates = synthetic_tapes(*TRAIN)
    va_tape, market, va_dates = synthetic_tapes(*VALIDATION)
    active_dates = va_dates[WARMUP - 1 :]
    index_levels, _ = market.closing_panel(active_dates)
    reference = index_levels.pct_change(fill_method=None).iloc[1:].mean(axis=1)
    with make_env(va_tape, va_dates, ARMS["A"]) as validation:
        equal = _evaluate(validation, active_dates, reference)
    settings = dict(ARMS)
    results, controls = {}, {}

    def evaluate_arms(arms):
        for name, setting in arms.items():
            results[name] = []
            tilt = name in TILT_ARMS
            for seed in SEEDS:
                with (
                    make_env(tr_tape, tr_dates, setting, training=True, tilt=tilt) as train,
                    make_env(va_tape, va_dates, setting, tilt=tilt) as validation,
                ):
                    result, params = _train_pair(
                        train,
                        validation,
                        active_dates,
                        reference,
                        seed=seed,
                        steps=steps,
                        control=controls.get(seed),
                    )
                if name == "A":
                    controls[seed] = params
                fitted = result["trained"]
                if fitted.get("sharpe") is not None:
                    for label, baseline in (("untrained", result["untrained"]), ("equal", equal)):
                        if baseline.get("sharpe") is not None:
                            fitted[f"gain_over_{label}"] = fitted["sharpe"] - baseline["sharpe"]
                results[name].append(result)

    evaluate_arms(ARMS)
    consistent_improvement = all(
        all("sharpe" in run["trained"] for run in (a, c))
        and c["trained"]["sharpe"] > a["trained"]["sharpe"]
        for a, c in zip(results["A"], results["C"])
    )
    if diagnose_tilt_if_needed and not consistent_improvement:
        settings.update(TILT_ARMS)
        evaluate_arms(TILT_ARMS)
    return {
        "data_kind": "synthetic",
        "training_approved": False,
        "steps_per_arm_seed": steps,
        "train": TRAIN,
        "validation": VALIDATION,
        "shares_market_and_evaluation_timing": "synthetic 50:50 KRW index proxy",
        "equal_weight_monthly": equal,
        "settings": settings,
        "observation_state_improved_all_seeds": consistent_improvement,
        "runs": results,
        "summary": summarize(results),
        "paired_validation_sharpe": paired_sharpe(results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--diagnose-tilt-if-needed", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    result = run(args.steps, diagnose_tilt_if_needed=args.diagnose_tilt_if_needed)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
