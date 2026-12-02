"""Annual W2 research replays on the reviewed 11-asset 2008 tape."""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.backtest.next_open_comparison import _monthly, _rollout, load_reviewed_checkpoint
from robo_advisor.baselines.mvo import rolling_markowitz
from robo_advisor.ops.ppo_preflight import execution_period
from robo_advisor.rl.evaluation import evaluation_env_config
from robo_advisor.rl.training import _make_env

YEARS = tuple(range(2012, 2026))
PILOT_YEARS = (2020, 2022)
SEEDS = (42, 123, 2024)
ARMS = ("rolling", "expanding_2008", "expanding_2018")
CHECKPOINTS = (100_000, 125_000)
SPEC = "comparisons/w2-11asset-2008-sharpe-seed42-v1.spec.json"


def year_start(year):
    return pd.Timestamp(f"{year}-01-01", tz="Asia/Seoul")


def window_bounds(year, arm):
    if arm not in ARMS or year not in YEARS or (arm != "rolling" and year < 2022):
        raise ValueError("invalid year or training arm")
    start = year - 4 if arm == "rolling" else int(arm.rsplit("_", 1)[-1])
    return tuple(year_start(y) for y in (start, year - 1, year, year + 1))


def jobs(years, *, reward_sweep=False):
    for year in years:
        yield year, "baselines", None, None
        arms = ARMS if year >= 2022 else ("rolling",)
        for arm in arms:
            for seed in SEEDS:
                yield year, arm, seed, "sharpe"
    if reward_sweep:
        for year in sorted({2024, 2025}.intersection(years)):
            for reward in ("return", "mdd_penalty"):
                for seed in SEEDS:
                    yield year, "rolling", seed, reward


def _period(data, config, start, end, *, train=False):
    if train:
        dates = data.returns.index
        first = max(config.lookback - 1, dates.searchsorted(start))
        start = dates[first]
    subset = execution_period(data, start, end, config.lookback)
    return subset, subset.returns.index[config.lookback - 1 :]


def _evaluate(data, config, dates, *, model=None, target=None):
    path, _, complete, reason = _rollout(data, config, dates, actor=target, model=model)
    result = {
        "complete": bool(complete),
        "reason": reason,
        "days": len(path),
        "expected_days": len(dates) - 1,
    }
    if len(path) >= 2:
        values = calculate_metrics(path.set_index("return_end")["return"])
        result["observed_mdd"] = values["mdd"]
        if complete:
            result.update({key: value for key, value in values.items() if np.isfinite(value)})
    return path, result


def _load_data(root):
    spec = json.loads((root / SPEC).read_text())
    checked, _, _, binding = load_reviewed_checkpoint(spec, root)
    return checked, binding


def _save(folder, result):
    temporary = folder / "summary.tmp"
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(folder / "summary.json")


def run_job(root, output, job):
    year, arm, seed, reward = job
    folder = output / f"{year}-{arm}" if seed is None else output / f"{year}-{arm}-{reward}-s{seed}"
    if (folder / "summary.json").is_file():
        return f"{folder.name} cached"
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    checked, binding = _load_data(root)
    original_config = checked.config.env
    config = original_config.model_copy(
        update={"reward_variant": type(original_config.reward_variant)(reward or "sharpe")}
    )
    if (
        config.training_safeguard,
        config.mdd_limit,
        config.commission_rate,
        config.slippage_rate,
    ) != ("terminate", 0.15, 0.00015, 0.0005):
        raise ValueError("expected reviewed 15% MDD limit and trading costs")
    eval_config = evaluation_env_config(config)
    data = checked.dataset
    result = {
        "year": year,
        "arm": arm,
        "seed": seed,
        "reward": reward,
        "source_binding": binding,
        "mdd_limit": config.mdd_limit,
    }
    train_start, valid_start, test_start, end = window_bounds(
        year, "rolling" if seed is None else arm
    )
    test_data, test_dates = _period(data, eval_config, test_start, end)

    if seed is None:

        def mvo(at):
            estimate = rolling_markowitz(data.returns, as_of=at, lookback=252)
            if estimate.observation_count < 252:
                raise ValueError("MVO needs 252 observations before the order")
            if estimate.used_fallback:
                falls.append(at.isoformat())
            return np.r_[estimate.weights.to_numpy(), 0.0]

        asset_count = len(data.returns.columns)
        falls = []
        equal = np.r_[np.full(asset_count, 1 / asset_count), 0.0]
        for name, actor in (("equal_weight", lambda _: equal), ("mvo", mvo)):
            path, result[name] = _evaluate(
                test_data, eval_config, test_dates, target=_monthly(actor)
            )
            path.to_csv(folder / f"{name}.csv", index=False)
        result["mvo_fallback_dates"] = falls
        _save(folder, result)
        return f"{folder.name} done"

    train_data, train_dates = _period(data, config, train_start, valid_start, train=True)
    if not train_dates[-1] < valid_start <= test_start:
        raise ValueError("training dates overlap Validation or Test")
    valid_data, valid_dates = _period(data, eval_config, valid_start, test_start)
    options = checked.config.ppo.model_dump()
    architecture = options.pop("net_arch")
    options.update(n_steps=1024, batch_size=512, n_epochs=5)
    with _make_env(train_data, config, seed, folder / "episode") as env:
        model = PPO(
            "MlpPolicy",
            env,
            seed=seed,
            device="cpu",
            policy_kwargs={"net_arch": architecture},
            **options,
        )
        candidates = []
        for count in CHECKPOINTS:
            model.learn(count - model.num_timesteps, reset_num_timesteps=False)
            path, score = _evaluate(valid_data, eval_config, valid_dates, model=model)
            score.update(steps=model.num_timesteps)
            candidates.append(score)
            path.to_csv(folder / f"validation-{model.num_timesteps}.csv", index=False)
            model.save(folder / f"steps-{model.num_timesteps}")

    def rank(candidate):
        # A completed Validation ranks ahead of a stopped path. If both stop,
        # select the one that survived more dates; keep that limitation in the result.
        return (
            candidate["complete"],
            candidate.get("sharpe", candidate["days"]),
            -candidate["steps"],
        )

    chosen = max(candidates, key=rank)
    selected = PPO.load(folder / f"steps-{chosen['steps']}", device="cpu")
    path, score = _evaluate(test_data, eval_config, test_dates, model=selected)
    path.to_csv(folder / "test.csv", index=False)
    result.update(
        train_first=train_dates[0].isoformat(),
        train_last=train_dates[-1].isoformat(),
        train_decisions=len(train_dates),
        validation_first=valid_dates[0].isoformat(),
        test_first=test_dates[0].isoformat(),
        test_last=test_dates[-1].isoformat(),
        validation=candidates,
        selected_steps=chosen["steps"],
        test=score,
    )
    _save(folder, result)
    return f"{folder.name} {score['reason']} Sharpe={score.get('sharpe', 'unavailable')}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("pilot", "all", "remainder"), required=True)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--reward-sweep", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    priority = (2022, 2023, 2024, 2025, 2020)
    selected = (
        PILOT_YEARS
        if args.stage == "pilot"
        else (*priority, *(year for year in YEARS if year not in priority))
    )
    if args.stage == "remainder":
        selected = tuple(year for year in selected if year not in PILOT_YEARS)
    context = multiprocessing.get_context("spawn")
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        pending = {
            pool.submit(run_job, args.root, args.output, job): job
            for job in jobs(selected, reward_sweep=args.reward_sweep)
        }
        for future in as_completed(pending):
            try:
                print(future.result(), flush=True)
            except Exception as error:
                errors.append(f"{pending[future]}: {type(error).__name__}: {error}")
                print(errors[-1], flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} annual jobs failed. Read the messages above.")


if __name__ == "__main__":
    main()
