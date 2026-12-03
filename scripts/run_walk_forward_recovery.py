"""Validate volatility-aware regional PPO and drawdown recovery on matched research folds."""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from robo_advisor.ops.ppo_preflight import json_bytes
from robo_advisor.rl.training import seed_everything
from scripts.prepare_walk_forward_mix import SEEDS, WINDOWS
from scripts.run_walk_forward_mix import _authorized, replay
from scripts.run_walk_forward_regime import MonthlyRegime, build_signals, metrics, scorecard

PROTOCOL = "w2-monthly-regional-recovery-v2"
TREND_PROTOCOL = "w2-monthly-relative-trend-v3"
REGIONS = ("SPY", "KODEX_200")
DEFENSE = ("IEF", "TIP", "GLD")
MODES = ("balanced", "us", "kr", "relative_trend", "risk_balanced", "risk_trend")
TREND_MODES = (
    "balanced",
    "fast_trend",
    "slow_trend",
    "defensive_trend",
    "trend_mvo",
    "diversified",
)
CHECKPOINTS = (256, 512, 768, 1024)
DRAWDOWN_LIMIT = 0.15
COOLDOWN_DECISIONS = 21
TARGET_VOLATILITY = 0.15


def recovery_signals(execution, *, trend_modes=False):
    context, candidates, fixed, mvo = build_signals(execution)
    returns = execution.frames()[0].iloc[1:]
    assets = list(returns.columns)
    regional = returns[list(REGIONS)].shift(1)
    market = regional.mean(axis=1)
    short_trend = np.log1p(market).rolling(21).sum().fillna(0)
    trend = np.log1p(regional).rolling(126).sum().fillna(0)
    vol = market.rolling(21).std().mul(np.sqrt(252)).fillna(TARGET_VOLATILITY)
    relative_daily = np.log1p(regional["SPY"]) - np.log1p(regional["KODEX_200"])
    relative_fast = relative_daily.ewm(span=21, min_periods=21).mean().mul(21).fillna(0)
    relative_slow = relative_daily.rolling(63).sum().fillna(0)
    market_medium = np.log1p(market).rolling(63).sum().fillna(0)
    portfolios = {}
    for at in candidates:
        risk_budget = np.clip(TARGET_VOLATILITY / max(vol.loc[at], 0.01), 0.45, 1.0)
        relative = trend.loc[at, "SPY"] - trend.loc[at, "KODEX_200"]
        trend_share = 0.5 + 0.3 * np.clip(relative / 0.10, -1, 1)
        alloc = (
            (0.5, 1),
            (0.8, 1),
            (0.2, 1),
            (trend_share, 1),
            (0.5, risk_budget),
            (trend_share, risk_budget),
        )
        if trend_modes:
            signal = 0.65 * relative_fast.loc[at] + 0.35 * relative_slow.loc[at] / 3
            fast_share = 0.5 + 0.4 * np.clip(signal / 0.03, -1, 1)
            slow_share = 0.5 + 0.35 * np.clip(relative_slow.loc[at] / 0.08, -1, 1)
            under_pressure = short_trend.loc[at] < 0 and market_medium.loc[at] < 0
            protective_budget = risk_budget if under_pressure else 1.0
            alloc = (
                (0.5, 1),
                (fast_share, 1),
                (slow_share, 1),
                (fast_share, protective_budget),
                (fast_share, 1),
                (0.5, 1),
            )
        matrix = np.zeros((len(alloc), len(assets) + 1))
        for row, (us_share, risky) in zip(matrix, alloc):
            row[assets.index("SPY")] = risky * us_share
            row[assets.index("KODEX_200")] = risky * (1 - us_share)
            for ticker in DEFENSE:
                row[assets.index(ticker)] = (1 - risky) / 4
            row[-1] = (1 - risky) / 4
        if trend_modes:
            mvo_target = np.r_[mvo[at], 0.0]
            matrix[4] = 0.5 * matrix[1] + 0.5 * mvo_target
            matrix[5] = mvo_target
        portfolios[at] = matrix
    if trend_modes:
        context = pd.concat([context, relative_fast, relative_slow, market_medium], axis=1)
    return (context, candidates, fixed, mvo), portfolios, short_trend


class RecoveryRegime(MonthlyRegime):
    """Exit on drawdown and resume at a monthly decision after confirmed recovery."""

    def __init__(self, data, config, start, end, signals, *, safeguard=True, modes=MODES):
        base_signals, self.regional, self.short_trend = signals
        self.safeguard = safeguard
        self.modes = modes
        super().__init__(data, config, start, end, base_signals)
        self.action_space = gym.spaces.Discrete(len(self.modes))
        self.observation_space = gym.spaces.Box(
            -10, 10, (self.observation_space.shape[0] + 3,), dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        self.guard_events = []
        self.decision_count = 0
        self.stopped_at = None
        self.full_peak = 1.0
        return super().reset(seed=seed, options=options)

    def _features(self):
        assets = super()._features()
        risk = 1 - self.nav / max(self.peak, self.nav)
        state = [4 * self.short_trend.loc[self.at], 5 * risk, float(self.stopped_at is not None)]
        return np.clip(np.r_[assets, state], -10, 10).astype(np.float32)

    def step(self, action):
        return self.advance(np.eye(len(self.modes))[action])

    def advance(self, share):
        initial_drawdown = 1 - self.nav / max(self.full_peak, self.nav)
        obs, reward, terminated, truncated, info = super().advance(share)
        final_drawdown = 1 - self.nav / max(self.full_peak, self.nav)
        reward -= 25.0 * max(0.0, final_drawdown - initial_drawdown)
        return obs, reward, terminated, truncated, info

    def _target(self, target):
        if isinstance(target, str):
            if target in self.modes:
                return self.regional[self.at][self.modes.index(target)]
            return super()._target(target)
        return target @ self.regional[self.at]

    def _order(self, target):
        self.decision_count += 1
        self.full_peak = max(self.full_peak, self.nav)
        self.peak = max(self.peak, self.nav)
        if not self.safeguard:
            return target
        if self.stopped_at is None and 1 - self.nav / self.peak >= DRAWDOWN_LIMIT:
            self.stopped_at = self.decision_count
            self.liquidation_submitted = False
            self.guard_events.append(("exit", self.at.isoformat()))
        if self.stopped_at is None:
            return target
        if self.daily.book.pending:
            return None
        if not self.liquidation_submitted:
            self.liquidation_submitted = True
            return self.cash_target
        if (
            target is not None
            and self.current_weights[-1] >= 0.999
            and self.decision_count - self.stopped_at >= COOLDOWN_DECISIONS
            and self.short_trend.loc[self.at] > 0
        ):
            self.stopped_at = None
            self.peak = self.nav
            self.guard_events.append(("reentry", self.at.isoformat()))
            return target
        return None


def action_weights(model, observation):
    action, _ = model.predict(observation, deterministic=True)
    return np.eye(model.action_space.n)[int(action)]


def selection_score(daily, equal, market):
    outcome = metrics(daily)
    sharpe_delta = outcome["sharpe"] - equal["sharpe"]
    return_delta = outcome["cumulative_return"] - market["cumulative_return"]
    return {
        "score": min(sharpe_delta / 0.2, return_delta / 0.10),
        "sharpe_delta": sharpe_delta,
        "return_delta": return_delta,
    }


def fit(train, validation, comparators, seed, folder, checkpoints=CHECKPOINTS):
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
    best = None
    history = []
    path = folder / f"seed-{seed}.zip"
    trained = 0
    for steps in checkpoints:
        # 체크포인트 사이만큼 이어서 학습한다. 기본 일정(256 간격)에서는 기존과 같다(#223).
        model.learn(steps - trained, reset_num_timesteps=False)
        trained = steps
        daily, _, _ = replay(validation, partial(action_weights, model))
        row = {"steps": steps, **selection_score(daily["return"], *comparators)}
        history.append(row)
        if best is None or row["score"] > best["score"]:
            best = row
            model.save(path)
    print(f"seed={seed} selected={best}", flush=True)
    return PPO.load(path, device="cpu"), {"best": best, "history": history}


def run_fold(root, benchmark, output, fold, trend_modes, checkpoints=CHECKPOINTS, seeds=SEEDS):
    torch.set_num_threads(1)
    cfg, gate, checked, bounds = _authorized(fold, root / fold / "preflight.json")
    modes = TREND_MODES if trend_modes else MODES
    signals = recovery_signals(checked.dataset.execution, trend_modes=trend_modes)
    folder = output / fold
    folder.mkdir(mode=0o700)

    def make_env(bounds, *, guard=True):
        return RecoveryRegime(
            checked.dataset, cfg.env, *bounds, signals, safeguard=guard, modes=modes
        )

    train, validation, test = [make_env(interval) for interval in bounds]
    bare_validation, bare_test = [make_env(interval, guard=False) for interval in bounds[1:]]
    try:
        equal, _, _ = replay(bare_validation, lambda _: "equal")
        market = benchmark.reindex(equal.index)
        reference = "market"
        if market.isna().any():
            # Published market series starts in November 2017. Use the tradable core
            # for the complete 2017 validation window and retain the official test market.
            if fold != "2018-2019":
                raise ValueError(f"incomplete validation benchmark in {fold}")
            core, _, _ = replay(bare_validation, lambda _: "balanced")
            market = core["return"]
            reference = "tradable_core"
        comparators = (metrics(equal["return"]), metrics(market))
        baselines = {}
        for mode in ("mvo", *modes):
            daily, _, _ = replay(validation, lambda _, mode=mode: mode)
            baselines[mode] = selection_score(daily["return"], *comparators)
        fixed = max(baselines, key=lambda mode: baselines[mode]["score"])
        fitted = [
            fit(train, validation, comparators, seed, folder, checkpoints) for seed in seeds
        ]
        models = [model for model, _ in fitted]
        chosen = max(range(len(seeds)), key=lambda idx: fitted[idx][1]["best"]["score"])
        actors = {
            "equal_guarded": lambda _: "equal",
            "mvo": lambda _: "mvo",
            **{mode: (lambda _, mode=mode: mode) for mode in modes},
            "fixed": lambda _: fixed,
            "ppo": partial(action_weights, models[chosen]),
            "ppo_ensemble": lambda obs: np.mean([action_weights(m, obs) for m in models], axis=0),
            **{f"ppo_{seed}": partial(action_weights, model) for seed, model in zip(seeds, models)},
        }
        returns = {}
        events = {}
        exposure = {}
        for name, actor in actors.items():
            daily, _, choices = replay(test, actor)
            returns[name] = daily["return"]
            events[name] = list(test.guard_events)
            if name.startswith("ppo"):
                exposure[name] = np.mean(choices, axis=0).tolist()
        equal, _, _ = replay(bare_test, lambda _: "equal")
        daily = pd.DataFrame(returns)
        daily["equal"] = equal["return"]
        daily["market"] = benchmark.reindex(daily.index)
        if not equal.index.equals(daily.index) or not np.isfinite(daily.to_numpy()).all():
            raise ValueError("strategies and official benchmark lack matched test returns")
        daily.to_parquet(folder / "daily.parquet")
        payload = {
            "input": gate["file_sha256"],
            "validation_reference": reference,
            "selection_baselines": baselines,
            "selected_fixed": fixed,
            "selected_seed": seeds[chosen],
            "selection_ppo": {seed: fit[1] for seed, fit in zip(seeds, fitted)},
            "guard_events": events,
            "ppo_requested_mix": exposure,
            "test_intervals": len(daily),
            "test": scorecard({name: metrics(daily[name]) for name in daily}),
        }
        (folder / "summary.json").write_bytes(json_bytes(payload))
        print(
            f"{fold} TEST_DONE selected_seed={seeds[chosen]} {payload['test']['ppo']}", flush=True
        )
        return payload, daily
    finally:
        for env in (train, validation, test, bare_validation, bare_test):
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, len(WINDOWS) + 1), default=1)
    parser.add_argument("--trend-modes", action="store_true", help="Use relative-trend allocations")
    parser.add_argument(
        "--checkpoints",
        type=int,
        nargs="+",
        default=list(CHECKPOINTS),
        help="누적 학습 스텝 일정(증가). 각 지점에서 2024 Validation으로 평가해 최고를 고른다(#223)",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(SEEDS), help="학습 seed 목록(평가 프로토콜은 42–46)"
    )
    parser.add_argument(
        "--folds", nargs="+", choices=WINDOWS, default=list(WINDOWS), help="실행할 창(기본: 전체)"
    )
    args = parser.parse_args()
    if any(b <= a for a, b in zip([0, *args.checkpoints], args.checkpoints)):
        parser.error("--checkpoints must be positive and strictly increasing")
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
        jobs = {
            fold: workers.submit(
                run_fold,
                args.data_root,
                benchmark,
                args.output,
                fold,
                args.trend_modes,
                tuple(args.checkpoints),
                tuple(args.seeds),
            )
            for fold in args.folds
        }
        for fold, job in jobs.items():
            payload, daily = job.result()
            results[fold] = payload["test"]
            if fold != "2025-replay":
                daily_folds.append(daily)
    if daily_folds:
        pooled = pd.concat(daily_folds, verify_integrity=True)
        results["2018-2023-linked"] = scorecard({name: metrics(pooled[name]) for name in pooled})
    path = args.output / "scorecard.json"
    path.write_bytes(
        json_bytes(
            {
                "protocol": TREND_PROTOCOL if args.trend_modes else PROTOCOL,
                "checkpoints": list(args.checkpoints),
                "seeds": list(args.seeds),
                "benchmark_sha256": hashlib.sha256(args.benchmark.read_bytes()).hexdigest(),
                "results": results,
            }
        )
    )
    print(f"RECOVERY_EXPERIMENT_COMPLETE {path}", flush=True)


if __name__ == "__main__":
    main()
