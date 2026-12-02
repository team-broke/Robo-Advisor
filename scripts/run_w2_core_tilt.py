"""Test bounded PPO tilts against the same market core and trading rule on W2 Validation."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.backtest.next_open_comparison import (
    evaluation_environment,
    load_reviewed_checkpoint,
    replay_period,
)
from robo_advisor.ops.ppo_preflight import execution_period

CORE_ASSETS = ("SPY", "KODEX_200")
CORE_SHARES = (0.65, 0.75, 0.85)
NEUTRAL = 1
TRADE_BAND = 0.02
TIMESTEPS = 100_000
MIN_SHARPE_GAIN = 0.02
SEEDS = (42, 123)
TRAIN_START = pd.Timestamp("2021-01-01", tz="Asia/Seoul")
SPEC = "comparisons/w2-11asset-2008-sharpe-seed42-v1.spec.json"
CONTROLS = (
    ("core_unfiltered", NEUTRAL, 0.0),
    ("core_fixed_band", NEUTRAL, TRADE_BAND),
    ("core_fixed_65_band", 0, TRADE_BAND),
    ("core_fixed_85_band", 2, TRADE_BAND),
)


def core_targets(assets):
    """Build fully invested long-only targets, including the cash dimension."""
    if len(assets) != 11 or not set(CORE_ASSETS) <= set(assets):
        raise ValueError("expected the reviewed 11 assets, including SPY and KODEX 200")
    core = np.array([0.5 if asset in CORE_ASSETS else 0.0 for asset in assets])
    return np.array([np.r_[share * core + (1 - share) / len(assets), 0.0] for share in CORE_SHARES])


def requested_target(target, held, band):
    if band and np.abs(target - held).max() <= band:
        return None
    return target


class CoreTilt(gym.Wrapper):
    def __init__(self, daily, targets, band):
        super().__init__(daily)
        self.action_space = gym.spaces.Discrete(len(targets))
        self.targets = targets
        self.band = band

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.held = info["weights"]
        return observation, info

    def step(self, action):
        target = requested_target(self.targets[int(action)], self.held, self.band)
        observation, reward, terminated, truncated, info = self.env.step_target(target)
        self.held = info["weights"]
        return observation, reward, terminated, truncated, {**info, "submitted": target is not None}


def replay(env, dates, actor, path):
    obs, info = env.reset(seed=0)
    if info["timestamp"] != dates[0]:
        raise ValueError("initial decision does not match Validation calendar")
    previous = info["nav"]
    rows = []
    for at, valuation in zip(dates[:-1], dates[1:]):
        action = int(actor(obs))
        obs, _, done, truncated, info = env.step(action)
        if (info["reward_start_at"], info["reward_end_at"]) != (at, valuation):
            raise ValueError("replay dates differ from reviewed Validation calendar")
        nav = info["nav"]
        rows.append(
            dict(
                return_start=at,
                return_end=valuation,
                daily_return=nav / previous - 1,
                action=action,
                submitted=info["submitted"],
                turnover=info["turnover"],
                cost=info["cost"],
            )
        )
        previous = nav
        if done or truncated:
            break
    ledger = pd.DataFrame(rows)
    ledger.to_csv(path, index=False)
    complete = (
        len(rows) == len(dates) - 1
        and info["execution_complete"]
        and info["reason"] == "data_exhausted"
    )
    return dict(
        complete=bool(complete),
        reason=info["reason"],
        transitions=len(rows),
        orders=int(ledger.submitted.sum()),
        turnover=float(ledger.turnover.sum()),
        action_counts={int(k): int(v) for k, v in ledger.action.value_counts().items()},
        **(calculate_metrics(ledger.set_index("return_end").daily_return) if complete else {}),
    )


def promotion_gate(fixed, policies):
    return bool(
        fixed["complete"]
        and len(policies) == len(SEEDS)
        and all(
            policy["complete"]
            and policy["trained_steps"] >= TIMESTEPS
            and policy["sharpe"] >= fixed["sharpe"] + MIN_SHARPE_GAIN
            and policy["cumulative_return"] >= fixed["cumulative_return"]
            for policy in policies
        )
    )


def summarize(output):
    names = [*(name for name, _, _ in CONTROLS), *(f"ppo-{seed}" for seed in SEEDS)]
    results = {name: json.loads((output / f"{name}.json").read_text()) for name in names}
    fixed = max(
        (name for name, _, band in CONTROLS if band and results[name]["complete"]),
        key=lambda name: results[name]["sharpe"],
        default=None,
    )
    passed = fixed is not None and promotion_gate(
        results[fixed], [results[f"ppo-{seed}"] for seed in SEEDS]
    )
    keys = (
        "complete",
        "sharpe",
        "cumulative_return",
        "mdd",
        "orders",
        "action_counts",
        "trained_steps",
    )
    summary = {
        "promote_to_official_walk_forward": passed,
        "best_fixed_band_control": fixed,
        "validation": {
            name: {key: row[key] for key in keys if key in row} for name, row in results.items()
        },
    }
    (output / "validation-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


def run(root, output, *, seed=None):
    output.mkdir(parents=True, exist_ok=True)
    checked, _, _, binding = load_reviewed_checkpoint(json.loads((root / SPEC).read_text()), root)
    train, validation, _ = checked.periods
    end_train = pd.Timestamp(train.end)
    if end_train <= TRAIN_START:
        raise ValueError("W2 training interval is too short")
    validation_data, dates = replay_period(checked, validation)
    valid_config, safeguard = evaluation_environment(checked)
    train_config = checked.config.env
    if (
        train_config.mdd_limit,
        valid_config.mdd_limit,
        train_config.training_safeguard,
        valid_config.commission_rate,
        valid_config.slippage_rate,
    ) != (0.15, 0.15, "terminate", 0.00015, 0.0005):
        raise ValueError("expected 15% Safe-Guard and assignment costs")
    targets = core_targets(tuple(checked.dataset.returns.columns))

    def make_env(dataset, config, band):
        daily = dataset.execution.environment(dataset.returns.index, config, dataset.risk_tags)
        return CoreTilt(daily, targets, band)

    if seed is None:
        for name, action, band in CONTROLS:
            with make_env(validation_data, valid_config, band) as env:
                summary = replay(env, dates, lambda _: action, output / f"{name}.csv")
            (output / f"{name}.json").write_text(json.dumps(summary, indent=2))
            print(name, summary.get("sharpe"), summary.get("cumulative_return"), flush=True)
        return

    torch.set_num_threads(1)
    train_data = execution_period(checked.dataset, TRAIN_START, end_train, train_config.lookback)
    with Monitor(
        make_env(train_data, train_config, TRADE_BAND), str(output / f"ppo-{seed}-learning")
    ) as training:
        model = PPO(
            "MlpPolicy",
            training,
            seed=seed,
            device="cpu",
            n_steps=512,
            batch_size=128,
            n_epochs=5,
            policy_kwargs={"net_arch": [64, 64]},
        )
        model.learn(total_timesteps=TIMESTEPS)
        model.save(output / f"ppo-{seed}")
    with make_env(validation_data, valid_config, TRADE_BAND) as env:
        result = replay(
            env,
            dates,
            lambda obs: model.predict(obs, deterministic=True)[0],
            output / f"ppo-{seed}.csv",
        )
    result.update(
        seed=seed,
        trained_steps=model.num_timesteps,
        safeguard=safeguard,
        train_start=TRAIN_START.isoformat(),
        train_end=end_train.isoformat(),
        data_pins=binding["data_file_sha256"],
    )
    (output / f"ppo-{seed}.json").write_text(json.dumps(result, indent=2))
    print(
        seed, model.num_timesteps, result.get("sharpe"), result.get("cumulative_return"), flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seed", type=int, choices=SEEDS)
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.output)
        return
    if args.root is None:
        parser.error("--root is required for replays and training")
    run(args.root, args.output, seed=args.seed)


if __name__ == "__main__":
    main()
