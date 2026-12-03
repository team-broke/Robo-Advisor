"""조정안 비교·가이드 질문 순서와 홈 흐름(질문 → 답변 확인 → 비교 → 이유)을 검증한다."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from dashboard import advisor, ui
from dashboard.api_client import APIError
from tests.fake_engine import FakeEngineClient

ROOT = Path(__file__).resolve().parents[1]
HOME = str(ROOT / "dashboard/views/0_home.py")


def rows(current, proposed):
    return advisor.compare(current, proposed)


def test_compare_merges_kodex_price_and_total_return_codes():
    result = rows({"KODEX_200TR": 0.3, "SPY": 0.7}, {"KODEX_200": 0.32, "SPY": 0.68})
    assert [row.asset for row in result] == ["KODEX_200TR", "SPY"]
    assert result[0].proposed == pytest.approx(0.32)
    assert advisor.display_name("KODEX_200") == advisor.display_name("KODEX_200TR")


def test_verdict_keeps_when_every_change_is_small():
    kind, largest, moved = advisor.verdict(
        rows({"SPY": 0.5, "현금": 0.5}, {"SPY": 0.52, "현금": 0.48})
    )
    assert kind == "keep" and moved == 0 and largest == pytest.approx(0.02)


def test_verdict_adjusts_and_sorts_by_change():
    result = rows({"SPY": 0.6, "GLD": 0.3, "현금": 0.1}, {"SPY": 0.5, "GLD": 0.35, "현금": 0.15})
    assert advisor.verdict(result)[0] == "adjust"
    assert [row.asset for row in result] == ["SPY", "GLD", "현금"]
    assert advisor.drift(result).asset == "SPY"


def test_direction_is_readable_without_color():
    assert advisor.pp(0.042) == "▲ 4.2%p"
    assert advisor.pp(-0.07) == "▼ 7.0%p"
    assert advisor.pp(0.0) == "변화 없음"


def test_answers_only_explain_tradeoffs_and_never_change_weights():
    result = rows({"SPY": 0.6, "현금": 0.4}, {"SPY": 0.7, "현금": 0.3})
    plain = advisor.tradeoffs(result, {})
    with_answer = advisor.tradeoffs(result, {"horizon": "within_1y", "loss": "sell"})
    assert advisor.HORIZON_NOTE["within_1y"] in with_answer
    assert advisor.LOSS_NOTE["sell"] in with_answer
    assert all(line in with_answer for line in plain)
    assert result == rows({"SPY": 0.6, "현금": 0.4}, {"SPY": 0.7, "현금": 0.3})


def test_question_order_and_no_repeats():
    drifted = advisor.Row("SPY", 0.3, 0.2)
    assert advisor.next_question({}, has_proposal=True, drifted=drifted).key == "horizon"
    answers = {"horizon": "1_3y"}
    assert advisor.next_question(answers, has_proposal=True, drifted=drifted).key == "drift"
    assert advisor.next_question(answers, has_proposal=True, drifted=None).key == "compare"
    assert advisor.next_question(answers, has_proposal=False, drifted=None).key == "loss"
    answers.update(drift="look", loss="hold")
    assert advisor.next_question(answers, has_proposal=True, drifted=drifted) is None


def test_profile_answers_prevent_asking_again():
    known = advisor.from_profile({"answers": {"horizon": 3, "loss": 0, "goal": 1}})
    assert known == {"horizon": "over_5y", "loss": "sell"}


# ---------------------------------------------------------------- 홈 흐름


def home(**state):
    app = AppTest.from_file(HOME, default_timeout=15)
    for key, value in state.items():
        app.session_state[key] = value
    return app.run()


def text(app):
    return " ".join(str(item.value) for item in app.markdown)


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(ui, "get_client", FakeEngineClient)


def pick(app, question, value):
    group = next(item for item in app.button_group if item.key == f"guide_{question}")
    group.set_value([value] if isinstance(group.value, list) else value).run()
    return app


def test_first_question_answer_is_confirmed_and_linked_to_proposal(engine):
    app = home()
    assert not app.exception
    assert "언제쯤 쓸 계획" in text(app) and "데모" not in text(app)
    assert "비중을 조금 조정하는 걸 제안해요" in text(app)
    pick(app, "horizon", "1_3y")
    assert "‘1~3년 뒤’ 쓸 계획이라고 하셨어요" in text(app)
    assert "SPY 비중이 제안보다 7.0%p 높아요" in text(app)
    pick(app, "drift", "look")
    body = text(app)
    assert "현재 비중 → 제안 비중" in body and "▼ 7.0%p" in body
    assert advisor.HORIZON_NOTE["1_3y"] in body
    assert "비중 계산에 반영되지 않고" in body and "매매를 실행하지 않아요" in body


def test_keep_decision_and_skip(engine):
    app = home()
    next(item for item in app.button if item.label == "건너뛰기").click().run()
    assert app.session_state["guide"]["horizon"] == "__skip__"
    app.session_state["show_compare"] = True
    app.run()
    next(item for item in app.button if item.label == "비중 유지하기").click().run()
    assert "현재 비중을 유지하기로 했어요" in text(app)


def test_primary_action_is_single_and_trading_free(engine):
    app = home()
    primary = [item for item in app.button if getattr(item.proto, "type", "") == "primary"]
    assert [item.label for item in primary] == ["조정안 비교하기"]
    assert not any("매수" in item.label or "매도" in item.label for item in app.button)


class Unavailable:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def section(self, name):
        raise APIError("service_unavailable", "x", "r", 503)

    def optimize(self, as_of=None):
        raise APIError("service_unavailable", "x", "r", 503)

    def health(self):
        return {"services": {}}


def test_without_data_says_preparing_without_example_data(monkeypatch):
    monkeypatch.setattr(ui, "get_client", Unavailable)
    app = home()
    assert not app.exception
    assert "데이터를 준비하고 있어요" in text(app)
    assert "언제쯤 쓸 계획" in text(app)
    assert not any("데모" in item.label for item in app.button)
