"""Train and compare monthly MVO allocations on one registered chronological fold."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.baselines.mvo import rolling_markowitz
from robo_advisor.data.next_open_assets import MIX_FOLD_DATASETS
from robo_advisor.ops.ppo_preflight import execution_period, json_bytes, object_json, pinned
from robo_advisor.rl.training import TrainingConfig, seed_everything
from robo_advisor.rl.training_gate import authorize_research
from scripts.prepare_walk_forward_mix import MVO_SHARES, PROTOCOL, SEEDS, WINDOWS


def _month(timestamp):
    local = timestamp.tz_convert("Asia/Seoul")
    return local.year, local.month


def _signals(execution):
    returns = execution.frames()[0].dropna()
    market = returns.mean(axis=1).shift(1)
    context = pd.DataFrame(
        {
            "return_21": 10 * market.rolling(21).sum(),
            "return_63": 10 * market.rolling(63).sum(),
            "vol_21": 40 * market.rolling(21).std(),
            "vol_63": 40 * market.rolling(63).std(),
        }
    )
    first = returns.groupby(returns.index.tz_convert("Asia/Seoul").strftime("%Y-%m")).head(1)
    weights = {}
    fallback = []
    for at in first.index:
        if returns.index.searchsorted(at) < 252:
            weights[at] = np.full(len(returns.columns), 1 / len(returns.columns))
            fallback.append(at)
        else:
            estimate = rolling_markowitz(returns, as_of=at, lookback=252)
            weights[at] = estimate.weights.to_numpy()
            if estimate.used_fallback:
                fallback.append(at)
    return context, weights, fallback


class MonthlyMix(gym.Env):
    """One policy action per month, with the existing daily next-open accounting."""

    def __init__(self, data, config, start, end, signals):
        super().__init__()
        subset = execution_period(data, start, end, config.lookback)
        self.daily = data.execution.environment(subset.returns.index, config, subset.risk_tags)
        self.dates = subset.returns.index[config.lookback - 1 :]
        context, weights, _ = signals
        self.weights = weights
        self.context = context
        self.action_space = gym.spaces.Discrete(len(MVO_SHARES))
        self.observation_space = gym.spaces.Box(-10, 10, (5,), dtype=np.float32)
        self.baseline = None
        self.record = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        _, info = self.daily.reset(seed=seed)
        self.at = info["timestamp"]
        self.nav = float(info["nav"])
        self.current_weights = info.get("weights")
        self.finished = False
        self.ledger = []
        return self._features(), info

    def _features(self):
        values = np.r_[self.context.loc[self.at].to_numpy(), self.weights[self.at].max()]
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite monthly observation at {self.at}")
        return np.clip(values, -10, 10).astype(np.float32)

    def step(self, action):
        return self.advance(MVO_SHARES[action])

    def _target(self, share):
        base = self.weights[self.at]
        return np.r_[share * base + (1 - share) / len(base), 0.0]

    def _order(self, target):
        return target

    def advance(self, share):
        if self.finished:
            raise gym.error.ResetNeeded("reset is required before stepping")
        start, initial_nav = self.at, self.nav
        target = self._target(share)
        complete = True
        turnover = cost = 0.0
        while True:
            _, _, terminated, truncated, info = self.daily.step_target(self._order(target))
            target = None
            at, nav = info["timestamp"], float(info["nav"])
            complete &= info["execution_complete"]
            turnover += float(info["turnover"])
            cost += float(info["cost"])
            if self.record:
                self.ledger.append((at, nav / self.nav - 1, info["turnover"], info["cost"]))
            self.at, self.nav = at, nav
            self.current_weights = info.get("weights")
            if terminated or truncated or _month(at) != _month(start):
                break
        self.finished = terminated or truncated
        if not complete or terminated:
            raise ValueError(f"incomplete next-open replay at {at}: {info['reason']}")
        log_return = float(np.log(self.nav / initial_nav))
        reference = 0.0 if self.baseline is None else self.baseline[start]
        observation = (
            np.zeros(self.observation_space.shape, dtype=np.float32)
            if self.finished
            else self._features()
        )
        return (
            observation,
            (log_return - reference) * 100,
            terminated,
            truncated,
            {
                "timestamp": at,
                "reason": info["reason"],
                "log_return": log_return,
                "monthly_start": start,
                "turnover": turnover,
                "cost": cost,
            },
        )

    def close(self):
        self.daily.close()


def replay(env, chooser):
    env.record = True
    observation, _ = env.reset(seed=0)
    monthly = {}
    shares = []
    while not env.finished:
        share = chooser(observation)
        observation, _, _, _, info = env.advance(share)
        monthly[info["monthly_start"]] = info["log_return"]
        shares.append(share)
    ledger = pd.DataFrame(env.ledger, columns=("at", "return", "turnover", "cost")).set_index("at")
    if not ledger.index.equals(env.dates[1:]):
        raise ValueError("monthly policy did not cover all daily intervals")
    return ledger, monthly, shares


def _model_share(model, observation):
    action, _ = model.predict(observation, deterministic=True)
    return MVO_SHARES[int(action)]


def _fit(train, validation, config, seed, output):
    seed_everything(seed, "cpu")
    options = config.ppo.model_dump()
    architecture = options.pop("net_arch")
    model = PPO(
        "MlpPolicy",
        train,
        seed=seed,
        device="cpu",
        policy_kwargs={"net_arch": architecture},
        **options,
    )
    best = None
    best_parameters = None
    history = []
    for steps in range(0, config.total_timesteps + 1, config.validation.eval_freq):
        if steps:
            model.learn(config.validation.eval_freq, reset_num_timesteps=False)
        daily, _, shares = replay(validation, lambda obs: _model_share(model, obs))
        score = calculate_metrics(daily["return"])["sharpe"]
        if not np.isfinite(score):
            raise ValueError("nonfinite validation Sharpe")
        row = {"steps": steps, "sharpe": score, "mean_mvo_share": float(np.mean(shares))}
        history.append(row)
        if best is None or score > best["sharpe"]:
            best = row
            best_parameters = {
                key: value.detach().clone() for key, value in model.policy.state_dict().items()
            }
        print(f"seed {seed} · {steps:4d} monthly steps · Validation Sharpe {score:.4f}", flush=True)
    model.policy.load_state_dict(best_parameters)
    model.save(output / f"best-seed{seed}.zip")
    return model, {"seed": seed, "best": best, "history": history}


def _authorized(fold, path):
    content = path.read_bytes()
    spec = object_json(content)
    if spec.get("dataset_id") != MIX_FOLD_DATASETS[fold]:
        raise ValueError("preflight must match the requested walk-forward fold")
    raw = object_json(pinned(path.parent, spec["training_config"]))
    raw["data"]["dataset_dir"] = str(path.parent / raw["data"]["dataset_dir"])
    config = TrainingConfig.model_validate(raw, context={"research_preflight": True})
    gate, checked = authorize_research(config, path)
    policy = object_json(checked.evidence["evaluation_policy"])
    protocol = policy["monthly_mix"]
    if (
        protocol["protocol"] != PROTOCOL
        or protocol["fold"] != fold
        or protocol["seeds"] != list(SEEDS)
        or protocol["mvo_shares"] != list(MVO_SHARES)
    ):
        raise ValueError("preflight must pin the monthly policy, candidates and seeds")
    start, *ends = ("2008-01-01", *WINDOWS[fold])
    expected = [pd.Timestamp(day, tz="Asia/Seoul").tz_convert("UTC") for day in (start, *ends)]
    bounds = [(pd.Timestamp(period.start), pd.Timestamp(period.end)) for period in checked.periods]
    if bounds != list(zip(expected, expected[1:])):
        raise ValueError("preflight must pin the chronological splits")
    return config, gate, checked, bounds


def run(fold, path, output):
    config, gate, checked, bounds = _authorized(fold, path)
    torch.set_num_threads(1)
    signals = _signals(checked.dataset.execution)
    envs = [MonthlyMix(checked.dataset, config.env, start, end, signals) for start, end in bounds]
    train, validation, test = envs
    output.mkdir(parents=True, mode=0o700)
    results = {}
    ledgers = {}
    try:
        _, train.baseline, _ = replay(train, lambda _: 1.0)
        train.record = False
        fixed = []
        for share in MVO_SHARES:
            ledger, _, _ = replay(validation, lambda _, a=share: a)
            fixed.append(
                {"mvo_share": share, "sharpe": calculate_metrics(ledger["return"])["sharpe"]}
            )
        chosen = max(fixed, key=lambda row: row["sharpe"])
        fitted = [_fit(train, validation, config, seed, output) for seed in SEEDS]
        models = [model for model, _ in fitted]
        actors = {
            "mvo": lambda _: 1.0,
            "fixed": lambda _: chosen["mvo_share"],
            "ppo": lambda obs: float(np.mean([_model_share(model, obs) for model in models])),
            **{
                f"ppo_seed{seed}": lambda obs, model=model: _model_share(model, obs)
                for seed, model in zip(SEEDS, models)
            },
        }
        for name, actor in actors.items():
            ledger, _, shares = replay(test, actor)
            ledgers[name] = ledger
            results[name] = {
                **{
                    key: value
                    for key, value in calculate_metrics(ledger["return"]).items()
                    if key in {"sharpe", "cumulative_return", "mdd", "volatility"}
                },
                "mean_mvo_share": float(np.mean(shares)),
                "monthly_decisions": len(shares),
            }
        pd.concat(ledgers, axis=1).to_parquet(output / "daily.parquet")
        summary = {
            "fold": fold,
            "protocol": PROTOCOL,
            "bounds": [[a.isoformat(), b.isoformat()] for a, b in bounds],
            "role": "replay" if fold == "2025-replay" else "walk_forward",
            "training_data": gate["file_sha256"],
            "fixed_validation": fixed,
            "selected_fixed": chosen,
            "ppo_validation": [history for _, history in fitted],
            "test": results,
            "test_transitions": len(ledgers["mvo"]),
            "mvo_fallback_dates": [
                at.isoformat() for at in signals[2] if bounds[0][0] <= at < bounds[-1][1]
            ],
        }
        (output / "summary.json").write_bytes(json_bytes(summary))
    finally:
        for env in envs:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", choices=WINDOWS)
    parser.add_argument("preflight", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.fold, args.preflight.resolve(strict=True), args.output)


if __name__ == "__main__":
    main()
