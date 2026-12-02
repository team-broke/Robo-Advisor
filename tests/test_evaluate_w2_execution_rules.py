"""실행 규칙 후보와 선택 규칙(동률 처리)을 고정한다."""

from scripts.evaluate_w2_execution_rules import candidates, parse, rule_name, select


def rows(scores):
    """보상 return의 seed 하나짜리 결과로 선택 함수를 검사한다."""
    return {
        "run": {
            "reward": "return",
            "seed": 42,
            "metrics": {k: {"sharpe": v} for k, v in scores.items()},
        }
    }


def test_thirty_candidates_cover_the_grid():
    names = candidates()
    assert len(names) == len(set(names)) == 30
    assert rule_name("keep", "daily", 1) in names and parse("cash-drop_trade-band5_x4") == (
        "drop",
        "band5",
        4,
    )


def test_ties_prefer_fewer_trades_then_smaller_scale_then_keeping_cash():
    names = [
        rule_name("drop", "daily", 4),
        rule_name("drop", "monthly", 2),
        rule_name("keep", "monthly", 2),
    ]
    chosen, _, tied = select(rows(dict(zip(names, [1.300, 1.297, 1.296]))), names)
    assert set(tied) == set(names)
    assert chosen == rule_name("keep", "monthly", 2)


def test_clear_winner_is_selected():
    names = [rule_name("drop", "daily", 4), rule_name("keep", "monthly", 1)]
    chosen, _, tied = select(rows(dict(zip(names, [1.40, 1.30]))), names)
    assert chosen == names[0] and tied == [names[0]]
