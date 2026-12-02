"""5일 반전 기울기 규칙의 성과 상한 점검(학습 PC 전용, 학습 없음, 규칙은 평가 전에 고정).

신호 점검(`signal_check_w2.py`)에서 Train에 유의하고 Validation에서도 방향이 유지된 단기 반전을 규칙으로 실행한다.
강화학습이 아니라, 이 신호로 얻을 수 있는 성과의 기준선을 보려는 것이다.

- 매월 첫 결정일(서울 기준)에만 주문한다(기준 전략과 같은 월간 규칙).
- 신호: 결정일까지의 최근 5거래일 로그수익률 합. 낮을수록(많이 내린 자산) 비중을 늘린다.
- 비중: 1/12 + 0.04 × z / max|z|, z는 신호 순위의 표준화 값(반전 방향). 현금 0, 자산별 편차 최대 ±4%p.
- 다음 정규장 시가 체결·수수료·슬리피지는 비교 백테스트와 같다.
- Validation 2024는 참고로, Test 2025는 한 번만 평가한다(결과 파일이 있으면 거부).

    cd ~/ra-w2 && PYTHONPATH=$PWD/src:$PWD python scripts/reversal_rule_w2.py validation
    cd ~/ra-w2 && PYTHONPATH=$PWD/src:$PWD python scripts/reversal_rule_w2.py test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from robo_advisor.backtest.next_open_comparison import evaluation_environment
from scripts.attribute_w2_gap import authorize, monthly, preflight_for, replay

OUT = Path.home() / "ra-runs/reversal-rule"
LOOKBACK_DAYS = 5
MAX_TILT = 0.04


def reversal_weights(returns, at):
    window = np.log1p(returns.loc[:at].iloc[-LOOKBACK_DAYS:])
    signal = -window.sum()  # 많이 내린 자산일수록 크다
    z = signal.rank()
    z = (z - z.mean()) / z.std(ddof=0)
    tilt = MAX_TILT * z / z.abs().max()
    weights = np.full(len(signal), 1 / len(signal)) + tilt.to_numpy()
    return np.r_[weights, 0.0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation", "test"))
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.stage}.json"
    if args.stage == "test" and path.exists():
        raise SystemExit("Test 2025 was already evaluated once; refusing to evaluate again")
    checked = authorize(preflight_for("return", 42))
    environment, _ = evaluation_environment(checked)
    period = {p.name: p for p in checked.periods}[args.stage]
    returns = checked.dataset.returns
    assets = len(returns.columns)
    equal = np.r_[np.full(assets, 1 / assets), 0.0]
    result = {
        "reversal_5d_monthly": replay(
            checked,
            environment,
            period,
            monthly(lambda observation, at, valuation: reversal_weights(returns, at)),
        ),
        "equal_weight_monthly": replay(
            checked, environment, period, monthly(lambda *_: equal.copy())
        ),
    }
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, metrics in result.items():
        print(
            f"{args.stage:10} {name:22} Sharpe {metrics['sharpe']:.3f} "
            f"누적 {metrics['cumulative_return'] * 100:6.2f}% "
            f"변동성 {metrics['volatility'] * 100:5.2f}% 회전율 {metrics['turnover']:.2f} "
            f"비용 {metrics['cost'] * 100:.3f}%"
        )


if __name__ == "__main__":
    main()
