"""PPO와 동일가중의 성과 차이를 현금·리밸런싱(비용)·비중 기울기 효과로 나눈다(학습 PC 전용, 학습 없음).

같은 체결·비용 조건(next-open 실행 환경)에서 선택된 체크포인트의 목표 비중을 조금씩 바꾼 가상 포트폴리오를
재생한다. 세 단계 차이를 더하면 정확히 ``PPO − 동일가중``이 된다.

- 현금 효과        = PPO(현금 제외, 매일) − PPO(실제)
- 리밸런싱·비용 효과 = PPO(현금 제외, 월간) − PPO(현금 제외, 매일)
- 비중 기울기 효과   = PPO(현금 제외, 월간) − 동일가중(월간). PPO가 균등 대비 기울여 더한 값

각 실행은 등록된 preflight로 게이트 승인을 거친 뒤 평가만 한다. 출력은 집계 지표 JSON뿐이다.

    PYTHONPATH=~/ra-w2/src python scripts/attribute_w2_gap.py \\
        --output ~/ra-runs/w2-gap-attribution.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.backtest.next_open_comparison import evaluation_environment, replay_period
from robo_advisor.rl.training import TrainingConfig
from robo_advisor.rl.training_gate import authorize_research

ROOT = Path.home() / "w2-inputs/approved-W2-derived"
MODELS = Path.home() / "ra-runs/models"
REWARDS = ("return", "sharpe", "mdd_penalty")
SEEDS = (42, 123, 2024)
PERIODS = ("validation", "test")


def softmax(logits):
    values = np.exp(logits - logits.max())
    return values / values.sum()


def preflight_for(reward, seed):
    if (reward, seed) == ("return", 42):
        return ROOT / "preflight.json"
    return ROOT / f"preflight-{reward}-s{seed}.json"


def authorize(preflight):
    spec = json.loads(preflight.read_bytes())
    data = json.loads((ROOT / spec["training_config"]["path"]).read_bytes())
    data["data"]["dataset_dir"] = str(ROOT / data["data"]["dataset_dir"])
    _, checked = authorize_research(TrainingConfig.model_validate(data), preflight)
    return checked


def monthly(policy):
    """다음 시가 체결 비교와 같은 월간 규칙: 평가 시각(서울)의 달이 바뀐 첫 결정에서만 주문한다."""
    state = {"month": None}

    def decide(observation, at, valuation):
        local = valuation.tz_convert("Asia/Seoul")
        month = (local.year, local.month)
        if month == state["month"]:
            return None
        state["month"] = month
        return policy(observation, at, valuation)

    return decide


def replay(checked, environment, period, policy):
    subset, decisions = replay_period(checked, period)
    env = subset.execution.environment(subset.returns.index, environment, subset.risk_tags)
    rows = []
    try:
        observation, info = env.reset(seed=0)
        previous = info["nav"]
        for at, valuation in zip(decisions, decisions[1:]):
            target = policy(observation, at, valuation)
            observation, _, terminated, truncated, info = env.step_target(target)
            nav = info["nav"]
            rows.append(
                {
                    "return_end": valuation,
                    "return": nav / previous - 1,
                    "turnover": info["turnover"],
                    "cost": info["cost"],
                }
            )
            previous = nav
            if terminated or truncated:
                break
    finally:
        env.close()
    frame = pd.DataFrame(rows)
    if len(frame) != len(decisions) - 1 or info["reason"] != "data_exhausted":
        raise ValueError(f"{period} replay ended early: {info['reason']}")
    metrics = calculate_metrics(frame.set_index("return_end")["return"])
    return {
        "sharpe": float(metrics["sharpe"]),
        "cumulative_return": float(metrics["cumulative_return"]),
        "volatility": float(metrics["volatility"]),
        "turnover": float(frame.turnover.sum()),
        "cost": float(frame.cost.sum()),
    }


def variants(model, assets):
    def ppo(observation, at, valuation):
        action, _ = model.predict(observation, deterministic=True)
        return softmax(np.asarray(action, dtype=float))

    def no_cash(observation, at, valuation):
        weights = ppo(observation, at, valuation)
        weights[-1] = 0.0
        return weights / weights.sum()

    equal = np.r_[np.full(assets, 1 / assets), 0.0]
    return {
        "ppo": ppo,
        "ppo_no_cash_daily": no_cash,
        "ppo_no_cash_monthly": monthly(no_cash),
        "equal_weight_monthly": monthly(lambda *_: equal.copy()),
    }


def decompose(result):
    keys = ("sharpe", "cumulative_return")
    out = {}
    for key in keys:
        ppo, daily, monthly_, equal = (
            result[name][key]
            for name in ("ppo", "ppo_no_cash_daily", "ppo_no_cash_monthly", "equal_weight_monthly")
        )
        out[key] = {
            "ppo_minus_equal_weight": ppo - equal,
            "cash_effect": ppo - daily,
            "rebalancing_cost_effect": daily - monthly_,
            "tilt_effect": monthly_ - equal,
        }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = {}
    for reward in REWARDS:
        for seed in SEEDS:
            run_id = f"w2-derived-{reward}-seed{seed}-v1"
            checked = authorize(preflight_for(reward, seed))
            environment, _ = evaluation_environment(checked)
            periods = {p.name: p for p in checked.periods}
            model = PPO.load(MODELS / run_id / "best_model.zip", device="cpu")
            assets = len(checked.dataset.returns.columns)
            runs[run_id] = {"reward": reward, "seed": seed}
            for period in PERIODS:
                result = {
                    name: replay(checked, environment, periods[period], policy)
                    for name, policy in variants(model, assets).items()
                }
                runs[run_id][period] = {"metrics": result, "decomposition": decompose(result)}
                ppo = result["ppo"]
                print(
                    f"{run_id:36} {period:10} PPO Sharpe {ppo['sharpe']:.3f} 누적 "
                    f"{ppo['cumulative_return'] * 100:5.1f}% | 동일가중 "
                    f"{result['equal_weight_monthly']['sharpe']:.3f}",
                    flush=True,
                )
    args.output.write_text(json.dumps(runs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
