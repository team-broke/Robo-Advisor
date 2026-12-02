"""Compare a reviewed next-open PPO checkpoint with matched MVO and equal weight."""

import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
import yaml

from robo_advisor.backtest.comparison import ComparisonResult, save_comparison
from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.baselines.mvo import rolling_markowitz
from robo_advisor.diagnostics.ppo_diagnostics import _validate_contract
from robo_advisor.experiments.regimes import label_market_regimes
from robo_advisor.ops.ppo_preflight import execution_period, object_json, pinned, sha256
from robo_advisor.rl.evaluation import evaluation_env_config
from robo_advisor.rl.market_execution import ENVIRONMENT_VERSION
from robo_advisor.rl.training import TrainingConfig
from robo_advisor.rl.training_gate import approval_binding, authorize_research


def _rollout(dataset, config, decisions, actor=None, *, model=None, observations=None):
    """observations 리스트를 주면 PPO가 결정에 쓴 관측을 (결정 시각, 관측)으로 모은다."""
    env = dataset.execution.environment(dataset.returns.index, config, dataset.risk_tags)
    rows, fills = [], []
    try:
        observation, initial = env.reset(seed=0)
        if initial["timestamp"] != decisions[0]:
            raise ValueError("initial decision differs from the reviewed test calendar")
        previous = initial["nav"]
        for at, valuation in zip(decisions, decisions[1:]):
            if model is None:
                observation, _, terminated, truncated, info = env.step_target(actor(at, valuation))
            else:
                if observations is not None:
                    observations.append((at, observation.copy()))
                action, _ = model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, info = env.step(action)
            if (info["reward_start_at"], info["reward_end_at"]) != (at, valuation):
                raise ValueError("execution environment deviated from the reviewed test calendar")
            nav = info["nav"]
            rows.append(
                {
                    "return_start": at,
                    "return_end": valuation,
                    "return": nav / previous - 1,
                    "nav": nav,
                    "turnover": info["turnover"],
                    "cost": info["cost"],
                    **dict(zip([*dataset.returns.columns, "CASH"], info["weights"])),
                }
            )
            fills.extend(
                {key: value for key, value in event.items() if key != "fx"}
                for event in info["execution_events"]
            )
            previous = nav
            if terminated or truncated:
                break
        if observations is not None and model is not None and rows:
            # 마지막 평가 시각의 관측. 다음 체결 구간은 없지만 그 시각의 결정 근거가 된다.
            observations.append((rows[-1]["return_end"], observation.copy()))
    finally:
        env.close()
    complete = (
        len(rows) == len(decisions) - 1
        and info["execution_complete"]
        and info["reason"] == "data_exhausted"
    )
    return pd.DataFrame(rows), fills, complete, info["reason"]


def _monthly(target):
    previous = None

    def orders(at, valuation):
        nonlocal previous
        local = valuation.tz_convert("Asia/Seoul")
        month = (local.year, local.month)
        if month == previous:
            return None
        previous = month
        return target(at)

    return orders


def evaluation_environment(checked):
    """검토된 평가 정책(safeguard)을 반영한 결정론적 평가 환경 설정."""
    policy = object_json(checked.evidence["evaluation_policy"])
    environment = evaluation_env_config(checked.config.env)
    safeguard = policy.get("safeguard", "configured")
    if safeguard == "observe_only":
        environment = environment.model_copy(update={"mdd_limit": 1.0})
    elif safeguard != "configured":
        raise ValueError("unknown reviewed safeguard policy")
    return environment, safeguard


def replay_period(checked, period):
    """학습기와 같은 방식으로 구간 안에서 시작하는 (실행 데이터, 결정 시각)."""
    dataset, lookback = checked.dataset, checked.config.env.lookback
    dates = dataset.returns.index
    start, end = pd.Timestamp(period.start), pd.Timestamp(period.end)
    if period.name == "train":
        # Start inside Train exactly as the learner does. Earlier sessions are not evaluated.
        in_period = (dates >= start) & (dates < end)
        start = dates[in_period][lookback - 1]
    subset = execution_period(dataset, start, end, lookback)
    return subset, subset.returns.index[lookback - 1 :]


def _generalization(checked, model, environment, test_path, test_summary, validation_history):
    dataset = checked.dataset
    dates = dataset.returns.index
    summaries = []
    histories = []
    for period, scope in zip(checked.periods, ("in_sample", "model_selection")):
        subset, decisions = replay_period(checked, period)
        path, _, complete, reason = _rollout(subset, environment, decisions, model=model)
        stats = calculate_metrics(path.set_index("return_end")["return"]) if complete else {}
        summaries.append(
            {
                "period": period.name,
                "scope": scope,
                "complete": complete,
                "reason": reason,
                "rows": len(path),
                **stats,
            }
        )
        histories.append(path.assign(period=period.name, strategy="ppo"))
    summaries.append(
        {**test_summary, "period": "test", "scope": "held_out", "rows": len(test_path)}
    )
    histories.append(test_path.assign(period="test", strategy="ppo"))
    keys = ("cumulative_return", "sharpe", "mdd", "volatility")
    gap = {
        key: (
            summaries[2][key] - summaries[0][key]
            if key in summaries[2] and key in summaries[0]
            else None
        )
        for key in keys
    }

    # The label is a research proxy using portfolio-input returns, with preceding data only.
    proxy = dataset.returns.mean(axis=1)
    regimes = label_market_regimes(
        proxy,
        trading_calendar=dates,
        block_anchor=test_path["return_start"].iloc[0],
        block_size=21,
        min_blocks_per_regime=1,
    )
    labels = test_path["return_start"].map(regimes.labels).fillna("unknown")
    by_regime = []
    for regime, group in test_path.groupby(labels):
        by_regime.append(
            {
                "regime": regime,
                "observed_transitions": len(group),
                "mean_daily_return": group["return"].mean(),
                "first_decision_at": group["return_start"].iloc[0],
                "test_complete": test_summary["complete"],
                "label_source": "prior_60_decisions_equal_weight_asset_return_proxy",
            }
        )
    scores = [
        {
            "timesteps": row["timesteps"],
            "score": row.get("score"),
            "reason": row.get("reason"),
            **(row.get("metrics") or {}),
        }
        for row in validation_history
    ]
    return {
        "generalization_metrics": pd.DataFrame(summaries),
        "generalization_nav": pd.concat(histories, ignore_index=True),
        "train_test_gap": pd.DataFrame([{"direction": "test_minus_train", **gap}]),
        "test_regime_metrics": pd.DataFrame(by_regime),
        "validation_history": pd.DataFrame(
            scores, columns=None if scores else ["timesteps", "score"]
        ),
    }


def compare_next_open(checked, model, *, validation_history=()):
    dataset, config = checked.dataset, checked.config
    policy = object_json(checked.evidence["evaluation_policy"])
    period = checked.periods[-1]
    start, end = pd.Timestamp(period.start), pd.Timestamp(period.end)
    dates = dataset.returns.index
    decisions = dates[(dates >= start) & (dates < end)]
    test = execution_period(dataset, start, end, config.env.lookback)
    dataset.execution.check_coverage(test.returns.index, config.env.lookback)
    environment, safeguard = evaluation_environment(checked)
    assets = len(dataset.returns.columns)
    fallback = []

    def mvo(at):
        estimate = rolling_markowitz(dataset.returns, as_of=at, lookback=252)
        if estimate.observation_count < 252:
            raise ValueError("next-open MVO requires 252 prior observations")
        if estimate.used_fallback:
            fallback.append({"decision_at": at, "reason": estimate.reason})
        return np.r_[estimate.weights.to_numpy(), 0.0]

    agents = {
        "ppo": None,
        "mvo": _monthly(mvo),
        "equal_weight": _monthly(lambda at: np.r_[np.full(assets, 1 / assets), 0.0]),
    }
    metrics, ledgers, allocations, fills, nav = [], [], [], [], []
    for name, actor in agents.items():
        path, events, complete, reason = _rollout(
            test, environment, decisions, actor, model=model if name == "ppo" else None
        )
        stats = calculate_metrics(path.set_index("return_end")["return"]) if complete else {}
        metrics.append(
            {
                "strategy": name,
                "complete": complete,
                "reason": reason,
                "benchmark_comparable": False,
                **stats,
            }
        )
        ledgers.append(path[["return_start", "return_end", "return"]].assign(strategy=name))
        allocations.append(path.assign(strategy=name))
        fills.extend({**event, "strategy": name} for event in events)
        initial = pd.DataFrame({"evaluation_at": [decisions[0]], "nav": [1.0]})
        curve = path[["return_end", "nav"]].rename(columns={"return_end": "evaluation_at"})
        nav.append(pd.concat([initial, curve]).assign(strategy=name))
    diagnostic = _generalization(
        checked, model, environment, allocations[0], metrics[0], validation_history
    )
    return ComparisonResult(
        {
            "schema_version": 1,
            "kind": "checkpoint_inference",
            "status": "unverified",
            "training_approved": False,
            "policy_status": "research",
            "performance_decision": "pending_protocol_and_evidence",
            "environment_version": ENVIRONMENT_VERSION,
            "policy_version": policy["version"],
            "strategy_dates_match": all(row["complete"] for row in metrics),
            "comparable": False,
            "benchmark": {"status": "not_evaluated", "reason": "matched benchmark unavailable"},
            "mvo_fallbacks": fallback,
            "safeguard": safeguard,
            "assumed_sources": list(dataset.execution.assumed_sources),
            "generalization_scope": "descriptive_single_checkpoint",
        },
        {
            "daily_returns": pd.concat(ledgers, ignore_index=True),
            "strategy_metrics": pd.DataFrame(metrics),
            "nav_history": pd.concat(nav, ignore_index=True),
            "allocation_history": pd.concat(allocations),
            "rebalance_history": pd.DataFrame(fills),
            **diagnostic,
        },
    )


def research_training_config(config_data):
    """연구 preflight의 학습 설정을 학습 때와 같은 검증 문맥으로 읽는다.

    #176의 짧은 연구 예산(10만 스텝 미만)은 학습 전 검증이 켜진 연구 preflight에서만 허용된다.
    학습과 같은 문맥을 써야 같은 설정이 비교 단계에서도 같은 판정을 받는다.
    """
    return TrainingConfig.model_validate(config_data, context={"research_preflight": True})


def load_reviewed_checkpoint(spec, root):
    """비교 스펙의 해시 고정 입력을 게이트로 다시 승인하고 선택 체크포인트를 연다."""
    manifest_bytes = pinned(root, spec["training_manifest"])
    run = object_json(manifest_bytes)
    if (
        run.get("environment_version") != ENVIRONMENT_VERSION
        or run.get("training_approved") is not False
    ):
        raise ValueError("checkpoint was not trained under the reviewed next-open contract")
    preflight_bytes = pinned(root, spec["preflight"])
    preflight_pin = sha256(preflight_bytes)
    if run.get("preflight_spec_sha256") != preflight_pin:
        raise ValueError("checkpoint training used different preflight evidence")
    preflight = object_json(preflight_bytes)
    preflight_path = root / spec["preflight"]["path"]
    config_data = yaml.safe_load(pinned(preflight_path.parent, preflight["training_config"]))
    config_data["data"]["dataset_dir"] = str(
        preflight_path.parent / config_data["data"]["dataset_dir"]
    )
    config = research_training_config(config_data)
    gate, checked = authorize_research(config, preflight_path)
    if sha256(preflight_path.read_bytes()) != preflight_pin:
        raise ValueError("preflight changed during comparison authorization")
    if (
        approval_binding(run.get("input_gate")) != approval_binding(gate)
        or checked.dataset.execution is None
    ):
        raise ValueError("checkpoint research authorization differs from the reviewed input")
    _validate_contract(checked.dataset, run, checked.config.env, checked.periods)
    checkpoint = pinned(root, spec["checkpoint"])
    digest = sha256(checkpoint)
    if digest != run.get("checkpoint_sha256", {}).get("best_model.zip") or not run.get(
        "validation", {}
    ).get("best"):
        raise ValueError("comparison requires the hash-pinned Validation-selected checkpoint")
    provenance = dict(
        run_id=run["run_id"],
        checkpoint_sha256=digest,
        preflight_spec_sha256=preflight_pin,
        training_manifest_sha256=sha256(manifest_bytes),
        data_file_sha256=checked.dataset.file_sha256,
    )
    return checked, PPO.load(io.BytesIO(checkpoint), device="cpu"), run, provenance


def run_comparison(spec, root):
    checked, model, run, provenance = load_reviewed_checkpoint(spec, root)
    result = compare_next_open(checked, model, validation_history=run["validation"]["history"])
    result.manifest.update(**provenance)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_comparison(object_json(args.spec.read_bytes()), args.root.resolve())
    print(save_comparison(result, args.output))


if __name__ == "__main__":
    main()
