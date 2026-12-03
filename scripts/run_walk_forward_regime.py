"""Compare regime-aware monthly PPO and fixed policies on registered research folds."""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.ops.ppo_preflight import json_bytes
from robo_advisor.rl.training import seed_everything
from scripts.prepare_walk_forward_mix import SEEDS, WINDOWS
from scripts.run_walk_forward_mix import MonthlyMix, _authorized, _signals, replay

PROTOCOL = "w2-monthly-regime-v1"
EQUITY = ("SPY", "KODEX_200", "IWM", "EFA", "EEM", "VNQ")
DEFENSIVE = ("IEF", "TIP", "LQD", "GLD")
HORIZONS = (63, 126, 252)
MIXES = np.array(((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)))
CUTOFF = 0.15
CHECKPOINTS = (0, 256, 512, 768, 1024)


def build_signals(execution):
    returns = execution.frames()[0].iloc[1:]
    assets = returns.columns
    if not set((*EQUITY, *DEFENSIVE)).issubset(assets):
        raise ValueError("registered ETF universe is missing allocation inputs")

    lagged = returns.shift(1)
    growth = np.log1p(lagged)
    trends = {h: growth.rolling(h).sum() for h in HORIZONS}
    market = lagged[["SPY", "KODEX_200"]].mean(axis=1)
    vol = market.rolling(21).std() * np.sqrt(252)
    market_level = (1 + market.fillna(0)).cumprod()
    drawdown = market_level / market_level.rolling(252, min_periods=1).max() - 1
    # SPY/KODEX returns above are already KRW. FX is independently observed as of each
    # decision, then lagged by one decision to match the price feature convention.
    tape = execution.tape
    fx = pd.Series(
        [tape.fx.latest(at, max_age=tape.fx_max_age).value for at in returns.index],
        index=returns.index,
    ).shift(1)
    fx_trend = np.log(fx / fx.shift(63))
    context = pd.concat(
        [*(trends[h][["SPY", "KODEX_200"]] for h in HORIZONS), vol, drawdown, fx_trend],
        axis=1,
    ).fillna(0)

    anchor = pd.Series(0.0, index=assets)
    anchor[["SPY", "KODEX_200"]] = 0.5
    sheltered = 0.2 * anchor
    sheltered[list(DEFENSIVE)] = 0.15
    first = returns.groupby(returns.index.tz_convert("Asia/Seoul").strftime("%Y-%m")).head(1)
    portfolios = {}
    fixed = {}
    for at in first.index:
        scores = pd.concat([trends[h].loc[at, list(EQUITY)] for h in HORIZONS], axis=1)
        aggressive = anchor.copy()
        if scores.notna().all().all():
            top = scores.mean(axis=1).nlargest(3).index
            aggressive = 0.2 * anchor
            aggressive[top] += 0.8 / len(top)
        portfolios[at] = np.vstack((np.r_[anchor, 0], np.r_[aggressive, 0], np.r_[sheltered, 0.2]))
        trend = trends[126].loc[at, ["SPY", "KODEX_200"]]
        if (trend < 0).all():
            fixed[at] = 2
        elif (trend > 0).all() and vol.loc[at] < 0.20:
            fixed[at] = 1
        else:
            fixed[at] = 0
    _, mvo, _ = _signals(execution)
    return context, portfolios, fixed, mvo


class MonthlyRegime(MonthlyMix):
    """Monthly decision with daily accounting and cash liquidation after a 15% loss from peak."""

    def __init__(self, data, config, start, end, signals):
        self.context, self.candidates, self.fixed, self.mvo = signals
        super().__init__(data, config, start, end, (self.context, self.mvo, []))
        self.action_space = gym.spaces.Discrete(len(MIXES))
        weights_count = next(iter(self.candidates.values())).shape[1]
        self.cash_target = np.r_[np.zeros(weights_count - 1), 1.0]
        self.observation_space = gym.spaces.Box(
            -10, 10, (self.context.shape[1] + weights_count,), dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        self.peak = 1.0
        self.guard_at = None
        self.liquidation_submitted = False
        return super().reset(seed=seed, options=options)

    def _features(self):
        values = np.r_[4 * self.context.loc[self.at].to_numpy(), self.current_weights]
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite regime observation at {self.at}")
        return np.clip(values, -10, 10).astype(np.float32)

    def step(self, action):
        return self.advance(MIXES[action])

    def _target(self, mix):
        if isinstance(mix, str):
            if mix == "equal":
                n = self.candidates[self.at].shape[1] - 1
                return np.r_[np.full(n, 1 / n), 0.0]
            if mix == "mvo":
                return np.r_[self.mvo[self.at], 0.0]
            mix = MIXES[self.fixed[self.at]]
        return mix @ self.candidates[self.at]

    def _order(self, target):
        self.peak = max(self.peak, self.nav)
        if self.guard_at is None and 1 - self.nav / self.peak >= CUTOFF:
            self.guard_at = self.at
        if self.guard_at is None:
            return target
        if self.liquidation_submitted or self.daily.book.pending:
            return None
        self.liquidation_submitted = True
        return self.cash_target


def policy_mix(model, obs):
    action, _ = model.predict(obs, deterministic=True)
    return MIXES[int(action)]


def metrics(returns):
    all_metrics = calculate_metrics(returns)
    return {key: all_metrics[key] for key in ("sharpe", "cumulative_return", "mdd", "volatility")}


def fit(train, validation, seed, output):
    seed_everything(seed, "cpu")
    model = PPO(
        "MlpPolicy",
        train,
        seed=seed,
        device="cpu",
        n_steps=128,
        batch_size=64,
        n_epochs=4,
        learning_rate=3e-4,
        gamma=0.99,
        ent_coef=0.01,
        policy_kwargs={"net_arch": {"pi": [32, 32], "vf": [32, 32]}},
    )
    history = []
    best = None
    for index, steps in enumerate(CHECKPOINTS):
        if index:
            model.learn(steps - CHECKPOINTS[index - 1], reset_num_timesteps=False)
        daily, _, _ = replay(validation, lambda obs: policy_mix(model, obs))
        score = metrics(daily["return"])["sharpe"]
        history.append({"steps": steps, "sharpe": score})
        if best is None or score > best["sharpe"]:
            best = history[-1]
            model.save(output / f"seed-{seed}.zip")
        print(f"seed={seed} monthly_steps={steps} validation_sharpe={score:.5f}", flush=True)
    return PPO.load(output / f"seed-{seed}.zip", device="cpu"), {"best": best, "history": history}


def run_fold(data_root, benchmark, output, fold):
    torch.set_num_threads(1)
    cfg, gate, checked, bounds = _authorized(fold, data_root / fold / "preflight.json")
    signals = build_signals(checked.dataset.execution)
    train, validation, test = [
        MonthlyRegime(checked.dataset, cfg.env, start, end, signals) for start, end in bounds
    ]
    strategies = {
        "equal": "equal",
        "mvo": "mvo",
        "fixed": "fixed",
        "core": MIXES[0],
        "trend": MIXES[1],
        "defensive": MIXES[2],
    }
    folder = output / fold
    folder.mkdir(mode=0o700)
    result = {"bounds": [[str(a), str(b)] for a, b in bounds], "input": gate["file_sha256"]}
    try:
        for name, env in (("train", train), ("validation", validation)):
            result[name] = {}
            for strategy, action in strategies.items():
                daily, _, _ = replay(env, lambda _, a=action: a)
                result[name][strategy] = metrics(daily["return"])
            print(
                f"{fold} {name} baselines "
                + " ".join(f"{k}:{v['sharpe']:.3f}" for k, v in result[name].items()),
                flush=True,
            )
        train.record = False
        fitted = [fit(train, validation, seed, folder) for seed in SEEDS]
        models = [model for model, _ in fitted]
        result["selection"] = {seed: history for seed, (_, history) in zip(SEEDS, fitted)}
        actors = {name: (lambda _, a=action: a) for name, action in strategies.items()}
        actors["ppo"] = lambda obs: np.mean([policy_mix(model, obs) for model in models], axis=0)
        for seed, model in zip(SEEDS, models):
            actors[f"ppo_{seed}"] = lambda obs, m=model: policy_mix(m, obs)
        ledgers = {}
        guards = {}
        actions = {}
        for name, actor in actors.items():
            ledger, _, choices = replay(test, actor)
            ledgers[name] = ledger["return"]
            guards[name] = str(test.guard_at) if test.guard_at is not None else None
            if name.startswith("ppo"):
                actions[name] = np.mean(choices, axis=0).tolist()
        daily = pd.DataFrame(ledgers)
        daily["market"] = benchmark.reindex(daily.index)
        if not np.isfinite(daily.to_numpy()).all():
            missing = daily.index[daily["market"].isna()]
            raise ValueError(f"unmatched benchmark/strategy dates: {list(missing[:10])}")
        daily.to_parquet(folder / "daily.parquet")
        result.update(
            test={name: metrics(daily[name]) for name in daily},
            guard_at=guards,
            mean_ppo_mix=actions,
            returns=len(daily),
        )
        (folder / "summary.json").write_bytes(json_bytes(result))
        print(
            f"{fold} TEST_DONE"
            + " ".join(
                f" {k}={v['sharpe']:.3f}/{v['cumulative_return']:.4f}"
                for k, v in result["test"].items()
            ),
            flush=True,
        )
        return result, daily
    finally:
        for env in (train, validation, test):
            env.close()


def scorecard(values):
    return {
        name: {
            **result,
            "sharpe_delta": result["sharpe"] - values["equal"]["sharpe"],
            "return_delta": result["cumulative_return"] - values["market"]["cumulative_return"],
        }
        for name, result in values.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, len(WINDOWS) + 1), default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    benchmark = pd.read_csv(args.benchmark, index_col="return_end")["return"]
    benchmark.index = pd.to_datetime(benchmark.index, utc=True)
    if not benchmark.index.is_unique:
        raise ValueError("duplicate benchmark timestamps")
    args.output.mkdir(mode=0o700)
    results = {}
    daily_folds = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as workers:
        runs = {
            fold: workers.submit(run_fold, args.data_root, benchmark, args.output, fold)
            for fold in WINDOWS
        }
        for fold, job in runs.items():
            result, daily = job.result()
            results[fold] = scorecard(result["test"])
            if fold != "2025-replay":
                daily_folds.append(daily)
    pooled = pd.concat(daily_folds, verify_integrity=True)
    results["2018-2023-linked"] = scorecard({name: metrics(pooled[name]) for name in pooled})
    path = args.output / "scorecard.json"
    path.write_bytes(
        json_bytes(
            {
                "protocol": PROTOCOL,
                "benchmark_sha256": hashlib.sha256(args.benchmark.read_bytes()).hexdigest(),
                "results": results,
            }
        )
    )
    print(f"REGIME_EXPERIMENT_COMPLETE {path}", flush=True)


if __name__ == "__main__":
    main()
