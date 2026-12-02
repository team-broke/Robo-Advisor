"""학습된 PPO 위에 실행 규칙(현금·거래 문턱·신호 배율)을 얹어 Validation으로 고르고 Test로 한 번 평가한다.

학습 PC 전용, 학습 없음. 후보와 선택 규칙은 이 파일에 고정돼 있고 평가 전에 커밋한다(#173).

- 후보 30개: 현금(유지·제거) × 거래(매일·문턱 1·2·5%p·월간) × 신호 배율(1·2·4배)
  - 신호 배율 k: 정책 평균 행동(경계 [-20, 20]으로 자른 값)에 k를 곱한 뒤 softmax. 1배는 학습된 정책 그대로다.
  - 현금 제거: 현금 비중을 0으로 두고 나머지를 비례 재분배한다.
  - 거래 문턱 t: 목표 비중과 현재 보유 비중의 차이가 어느 자산에서든 t를 넘을 때만 주문한다.
  - 월간: 평가 시각(서울)의 달이 바뀐 첫 결정에서만 주문한다(기준 전략과 같은 규칙).
- 선택: Validation 2024에서 선택 보상 ``return`` seed 3개의 평균 Sharpe가 가장 높은 규칙.
  최고값과 0.005 이내인 규칙들 중에서는 거래가 적고(월간 < 5 < 2 < 1%p < 매일) 배율이 작은 규칙을 고른다.
- Test 2025: 선택된 규칙 하나만, 한 번만 평가한다(결과 파일이 있으면 거부).
- diagnose: 선택 뒤 해석용. 같은 거래 문턱을 동일가중·13칸 균등에 적용해 규칙 자체의 효과를 본다.
  PPO 결과나 선택에는 영향을 주지 않는다.

    cd ~/ra-w2 && PYTHONPATH=$PWD/src:$PWD python scripts/evaluate_w2_execution_rules.py validation
    cd ~/ra-w2 && PYTHONPATH=$PWD/src:$PWD python scripts/evaluate_w2_execution_rules.py test
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from robo_advisor.backtest.next_open_comparison import evaluation_environment
from scripts.attribute_w2_gap import (
    MODELS,
    REWARDS,
    SEEDS,
    authorize,
    monthly,
    preflight_for,
    replay,
    softmax,
)

OUT = Path.home() / "ra-runs/execution-rules"
CASH = ("keep", "drop")
TRADES = ("monthly", "band5", "band2", "band1", "daily")  # 거래가 적은 순서(동률 처리 순서)
SCALES = (1, 2, 4)
SELECTED_REWARD = "return"
TIE = 0.005


def rule_name(cash, trade, scale):
    return f"cash-{cash}_trade-{trade}_x{scale}"


def candidates():
    return [rule_name(c, t, s) for c, t, s in itertools.product(CASH, TRADES, SCALES)]


def parse(name):
    cash, trade, scale = name.split("_")
    return cash.removeprefix("cash-"), trade.removeprefix("trade-"), int(scale.removeprefix("x"))


def make_policy(model, name, lookback, assets):
    cash, trade, scale = parse(name)
    held = slice(lookback * assets, lookback * assets + assets + 1)

    def target(observation):
        action, _ = model.predict(observation, deterministic=True)
        weights = softmax(scale * np.asarray(action, dtype=float))
        if cash == "drop":
            weights[-1] = 0.0
            weights = weights / weights.sum()
        return weights

    if trade == "daily":
        return lambda observation, at, valuation: target(observation)
    if trade == "monthly":
        return monthly(lambda observation, at, valuation: target(observation))
    threshold = int(trade.removeprefix("band")) / 100

    def banded(observation, at, valuation):
        weights = target(observation)
        current = np.asarray(observation[held], dtype=float)
        return weights if np.abs(weights - current).max() > threshold else None

    return banded


def equal_weight(assets):
    weights = np.r_[np.full(assets, 1 / assets), 0.0]
    return monthly(lambda *_: weights.copy())


def evaluate(period, names):
    rows = {}
    for reward in REWARDS:
        for seed in SEEDS:
            run_id = f"w2-derived-{reward}-seed{seed}-v1"
            checked = authorize(preflight_for(reward, seed))
            environment, _ = evaluation_environment(checked)
            target_period = {p.name: p for p in checked.periods}[period]
            model = PPO.load(MODELS / run_id / "best_model.zip", device="cpu")
            assets = len(checked.dataset.returns.columns)
            lookback = checked.config.env.lookback
            result = {
                name: replay(
                    checked, environment, target_period, make_policy(model, name, lookback, assets)
                )
                for name in names
            }
            result["equal_weight_monthly"] = replay(
                checked, environment, target_period, equal_weight(assets)
            )
            rows[run_id] = {"reward": reward, "seed": seed, "metrics": result}
            print(f"{period} {run_id} done", flush=True)
    return rows


def diagnose(path):
    """같은 문턱 규칙을 균등 배분에 적용한 결과(모델 무관). 실행 규칙 자체의 효과를 분리한다."""
    checked = authorize(preflight_for("return", 42))
    environment, _ = evaluation_environment(checked)
    periods = {p.name: p for p in checked.periods}
    assets = len(checked.dataset.returns.columns)
    held = slice(
        checked.config.env.lookback * assets, (checked.config.env.lookback + 1) * assets + 1
    )
    equal = np.r_[np.full(assets, 1 / assets), 0.0]
    uniform = np.full(assets + 1, 1 / (assets + 1))

    def banded(weights, threshold):
        def decide(observation, at, valuation):
            current = np.asarray(observation[held], dtype=float)
            return weights.copy() if np.abs(weights - current).max() > threshold else None

        return decide

    cases = {
        "equal_weight_monthly": lambda: equal_weight(assets),
        "equal_weight_band5": lambda: banded(equal, 0.05),
        "uniform13_with_cash_band5": lambda: banded(uniform, 0.05),
    }
    result = {
        period: {
            name: replay(checked, environment, periods[period], make())
            for name, make in cases.items()
        }
        for period in ("validation", "test")
    }
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)


def mean(rows, name, key, reward=None):
    values = [
        row["metrics"][name][key]
        for row in rows.values()
        if reward is None or row["reward"] == reward
    ]
    return float(np.mean(values))


def select(rows, names):
    scores = {name: mean(rows, name, "sharpe", SELECTED_REWARD) for name in names}
    best = max(scores.values())
    tied = [name for name in names if scores[name] >= best - TIE]
    order = {trade: i for i, trade in enumerate(TRADES)}
    tied.sort(key=lambda name: (order[parse(name)[1]], parse(name)[2], parse(name)[0] != "keep"))
    return tied[0], scores, tied


def summary(rows, names):
    table = {}
    for name in [*names, "equal_weight_monthly"]:
        table[name] = {
            f"{key}_{group}": mean(rows, name, key, reward)
            for key in ("sharpe", "cumulative_return", "volatility", "turnover", "cost")
            for group, reward in (("return_seeds", SELECTED_REWARD), ("all9", None))
        }
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation", "test", "diagnose"))
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    validation_path, test_path = OUT / "validation.json", OUT / "test.json"
    if args.stage == "validation":
        names = candidates()
        rows = evaluate("validation", names)
        chosen, scores, tied = select(rows, names)
        validation_path.write_text(
            json.dumps(
                {
                    "candidates": names,
                    "selection_rule": (
                        "return seed 평균 Validation Sharpe 최대, "
                        "0.005 이내 동률은 거래·배율이 작은 규칙"
                    ),
                    "selected": chosen,
                    "tied_within": tied,
                    "scores": scores,
                    "summary": summary(rows, names),
                    "runs": rows,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"selected: {chosen} (validation Sharpe {scores[chosen]:.4f})")
        return
    if args.stage == "diagnose":
        diagnose(OUT / "diagnostics.json")
        return
    if test_path.exists():
        raise SystemExit("Test 2025 was already evaluated once; refusing to evaluate again")
    chosen = json.loads(validation_path.read_text(encoding="utf-8"))["selected"]
    rows = evaluate("test", [chosen, rule_name("keep", "daily", 1)])
    test_path.write_text(
        json.dumps(
            {
                "selected": chosen,
                "summary": summary(rows, [chosen, rule_name("keep", "daily", 1)]),
                "runs": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"test evaluated once for {chosen}")


if __name__ == "__main__":
    main()
