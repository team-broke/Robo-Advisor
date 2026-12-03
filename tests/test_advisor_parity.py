"""web/lib/advisor.ts가 dashboard/advisor.py와 같은 결과를 내는지 공유 픽스처로 고정한다.

이 테스트는 Python 결과로 픽스처를 다시 만들어 커밋된 파일과 비교하고,
web의 vitest(advisor.test.ts)는 같은 픽스처를 TS 구현으로 검사한다.
로직을 바꿨다면 `python -m tests.test_advisor_parity`로 픽스처를 다시 쓴다.
"""

from __future__ import annotations

import json
from pathlib import Path

from dashboard import advisor

FIXTURE = Path(__file__).resolve().parents[1] / "web" / "lib" / "advisor.cases.json"

TWELVE_ASSETS = ("SPY", "IWM", "EFA", "EEM", "IEF", "TIP", "LQD", "GLD", "DBC", "VNQ")
TWELVE_ASSETS += ("KODEX_200TR", "KTB10Y")
TWELVE_CURRENT = (0.24, 0.06, 0.08, 0.07, 0.10, 0.05, 0.06, 0.08, 0.04, 0.04, 0.08, 0.06)
TWELVE_PROPOSED = (0.17, 0.05, 0.08, 0.06, 0.13, 0.06, 0.06, 0.12, 0.03, 0.03, 0.07, 0.08)

PORTFOLIOS = {
    "twelve_assets": (
        {**dict(zip(TWELVE_ASSETS, TWELVE_CURRENT)), advisor.CASH: 0.04},
        {**dict(zip(TWELVE_ASSETS, TWELVE_PROPOSED)), advisor.CASH: 0.06},
    ),
    "keep": (
        {"SPY": 0.4, "IEF": 0.4, "GLD": 0.15, advisor.CASH: 0.05},
        {"SPY": 0.41, "IEF": 0.385, "GLD": 0.155, advisor.CASH: 0.05},
    ),
    "cash_down_concentrated": (
        {"SPY": 0.3, "IEF": 0.3, "GLD": 0.2, advisor.CASH: 0.2},
        {"SPY": 0.45, "IEF": 0.3, "GLD": 0.2, advisor.CASH: 0.05},
    ),
    "cash_up_new_asset": (
        {"SPY": 0.5, "IEF": 0.45, advisor.CASH: 0.05},
        {"SPY": 0.3, "IEF": 0.35, "TIP": 0.2, advisor.CASH: 0.15},
    ),
    "tie_order": (
        {"B": 0.5, "A": 0.5, advisor.CASH: 0.0},
        {"B": 0.45, "A": 0.55, advisor.CASH: 0.0},
    ),
    # 상대 추세 모델(#223)은 KODEX_200으로 제안하고, 사용자는 KODEX_200TR로 보유한다.
    "kodex_alias": (
        {"SPY": 0.5, "KODEX_200TR": 0.3, "KTB10Y": 0.2, advisor.CASH: 0.0},
        {"SPY": 0.68, "KODEX_200": 0.32, advisor.CASH: 0.0},
    ),
}
ANSWER_SETS = [
    {},
    {"horizon": "within_1y"},
    {"horizon": "over_5y", "loss": "sell"},
    {"horizon": "1_3y", "loss": "buy", "compare": "compare"},
    {"horizon": "3_5y", "drift": "look"},
    {"horizon": "__skip__", "loss": "__free__"},
]
PROFILES = [
    None,
    {},
    {"answers": {"horizon": 0, "loss": 1}},
    {"answers": {"horizon": 3, "loss": 3, "goal": 2}},
    {"answers": {"horizon": 9}},
]
PP_VALUES = [0.0, 0.0004, -0.0004, 0.0005, 0.07, -0.07, 0.03, -0.0325, 0.00125, 0.12345]


def _question(question):
    if question is None:
        return None
    return {
        "key": question.key,
        "text": question.text,
        "hint": question.hint,
        "choices": [{"value": c.value, "label": c.label} for c in question.choices],
    }


def build() -> dict:
    cases = []
    for name, (current, proposed) in PORTFOLIOS.items():
        rows = advisor.compare(current, proposed)
        drifted = advisor.drift(rows)
        kind, largest, moved = advisor.verdict(rows)
        cases.append(
            {
                "name": name,
                "current": current,
                "proposed": proposed,
                "rows": [
                    {"asset": r.asset, "current": r.current, "proposed": r.proposed} for r in rows
                ],
                "verdict": [kind, largest, moved],
                "drift": drifted.asset if drifted else None,
                "reasons": advisor.reasons(rows),
                "tradeoffs": [advisor.tradeoffs(rows, answers) for answers in ANSWER_SETS],
                "next_question": [
                    _question(advisor.next_question(a, has_proposal=True, drifted=drifted))
                    for a in ANSWER_SETS
                ],
            }
        )
    return {
        "answer_sets": ANSWER_SETS,
        "cases": cases,
        "next_question_without_proposal": [
            _question(advisor.next_question(a, has_proposal=False, drifted=None))
            for a in ANSWER_SETS
        ],
        "profiles": [[p, advisor.from_profile(p)] for p in PROFILES],
        "pp": [[v, advisor.pp(v)] for v in PP_VALUES],
        "labels": [
            [key, value, advisor.answer_label(key, value)]
            for key, value in [
                ("horizon", "1_3y"),
                ("loss", "hold"),
                ("compare", "keep"),
                ("drift", "look"),
                ("drift", "later"),
                ("horizon", "unknown"),
            ]
        ],
        "names": {asset: advisor.display_name(asset) for asset in (*TWELVE_ASSETS, "현금", "XYZ")},
    }


def render() -> str:
    return json.dumps(build(), ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def test_fixture_matches_python_advisor():
    assert FIXTURE.read_text(encoding="utf-8") == render(), (
        "dashboard/advisor.py가 바뀌었어요. `python -m tests.test_advisor_parity`로 "
        "픽스처를 다시 만들고 web/lib/advisor.ts도 맞춰 주세요."
    )


if __name__ == "__main__":
    FIXTURE.write_text(render(), encoding="utf-8")
    print(f"wrote {FIXTURE}")
