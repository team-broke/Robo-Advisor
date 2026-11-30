"""모의 HTTP 클라이언트로 모든 화면과 비동기 리서치 흐름을 검증한다."""

from copy import deepcopy
from datetime import date, time
from io import BytesIO
from pathlib import Path
import socket
import subprocess
import sys

from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.api_client import APIError, ResearchReply
from dashboard import ui

ROOT = Path(__file__).resolve().parents[1]
STAMP = "2025-01-01T00:00:00Z"
BACKTEST = {
    "strategy": "ppo",
    "window": "2024",
    "start": STAMP,
    "end": STAMP,
    "metrics": {"sharpe": 1.2, "mdd": 0.1},
}
PAGES = sorted((ROOT / "dashboard/views").glob("*.py"))
APP = ROOT / "dashboard/app.py"
USER = {
    "id": "u-1",
    "email": "user@example.com",
    "name": "홍길동",
    "created_at": STAMP,
    "profile": {
        "answers": {"goal": 1},
        "score": 9,
        "risk_type": "안정추구형",
        "updated_at": STAMP,
    },
}
QUESTIONS = [
    {"id": f"q{index}", "title": f"질문 {index}", "options": ["가", "나", "다", "라"]}
    for index in range(5)
]
POINTS = [{"timestamp": STAMP, "value": 0.1, "series": "DRL"}]
RESULT = {
    "status": "completed",
    "trace_id": "trace-1",
    "retries": 1,
    "trace": [
        {
            "step": "verify",
            "tool": "llm",
            "query": "SPY",
            "source_ids": ["doc-1"],
            "validation": ["sufficient"],
            "retries": 1,
            "elapsed_ms": 12,
        }
    ],
    "claims": [
        {
            "text": "검증된 결과",
            "citations": [
                {"doc_id": "doc-1", "url": "https://example.com/news", "published_at": STAMP}
            ],
        }
    ],
}
DATA = {
    "portfolio": {
        "weights": {"asset_weights": [{"asset": "SPY", "weight": 0.8}], "cash_weight": 0.2},
        "cumulative_returns": POINTS,
    },
    "rl_performance": {
        "learning_curve": [{"step": 1, "value": 5, "series": "reward"}],
        "metrics": [
            {"strategy": name, "metrics": {key: 0.1 for key in ui.METRICS}}
            for name in ("DRL", "MVO", "동일가중", "벤치마크")
        ],
        "comparison": [
            {**POINTS[0], "series": name} for name in ("DRL", "MVO", "동일가중", "벤치마크")
        ],
    },
    "shap": {
        "summary": [{"feature": "rsi", "mean_abs_shap": 0.2}],
        "force": [
            {"feature": "rsi", "contribution": 0.2, "value": 50},
            {"feature": "macd", "contribution": -0.1},
        ],
        "base_value": 0.1,
        "prediction": 0.2,
        "unit": "raw_policy_mean_logit",
        "output": "SPY",
    },
    "anova": {
        "results": [{"effect": "strategy", "F": 12, "p": 0.001, "eta_squared": 0.3}],
        "tukey": [{"group1": "DRL", "group2": "MVO", "meandiff": 0.1, "reject": True}],
        "diagnostics": [{"test": "shapiro", "p": 0.4, "violated": False}],
        "metric": "sharpe",
        "alpha": 0.05,
    },
    "risk_monitor": {
        "var_95": 0.03,
        "cvar_95": 0.05,
        "var_limit": 0.02,
        "cvar_limit": 0.1,
        "drawdown": POINTS,
        "safeguard_events": [{"timestamp": STAMP, "reason": "한도 초과", "trace_id": "trace-1"}],
        "tags": [
            {
                "asset": "SPY",
                "event_type": "sharp_move",
                "severity": 0.8,
                "confidence": 0.9,
                "published_at": STAMP,
                "available_at": STAMP,
                "trace_id": "trace-1",
                "source_url": "https://example.com/news",
            }
        ],
    },
}


def values(elements):
    return " ".join(str(item.value) for item in elements)


class FakeClient:
    def __init__(self, *, error=None, empty=False, plots=False):
        self.error, self.empty, self.plots = error, empty, plots
        self.submissions = 0
        self.polls = 0
        self.user = deepcopy(USER)
        self.signups = []
        self.logged_out = False
        self.states = ["queued", "running", "completed"]
        self.result = deepcopy(RESULT)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def check(self):
        if self.error:
            raise self.error

    def health(self):
        self.check()
        return {
            "status": "ok",
            "services": (
                {} if self.empty else {"dashboard": True, "research": False, "accounts": True}
            ),
        }

    def section(self, name):
        self.check()
        plots = []
        if self.plots and name in {"shap", "anova"}:
            plots = [{"id": role, "title": role, "role": role} for role in ("summary", "force")]
        return {
            "section": name,
            "as_of": STAMP,
            "artifact_version": "b" * 64,
            "model_id": "a" * 64,
            "data": {} if self.empty else deepcopy(DATA[name]),
            "plots": plots,
        }

    def plot(self, name, plot_id):
        image = BytesIO()
        Image.new("RGB", (2, 2), "white").save(image, format="PNG")
        return image.getvalue()

    def research(self, question, as_of):
        self.check()
        assert question == "SPY 위험" and as_of == "2025-01-01T09:00:00+09:00"
        self.submissions += 1
        return ResearchReply(202, {"job_id": "job-1", "status": "queued"}, "request-1")

    # ------------------------------------------------------------ 계정·폼
    def me(self):
        self.check()
        return deepcopy(self.user)

    def login(self, email, password):
        self.check()
        if password != "secret123":
            raise APIError("invalid_credentials", "private", "request-1", 401)
        return {"token": "token-1", "user": deepcopy(self.user)}

    def signup(self, email, password, name, accepted_terms):
        self.check()
        self.signups.append((email, name, accepted_terms))
        return {"token": "token-1", "user": {**deepcopy(self.user), "profile": None}}

    def logout(self):
        self.logged_out = True

    def profile_questions(self):
        return deepcopy(QUESTIONS)

    def save_profile(self, answers):
        self.saved_profile = answers
        return deepcopy(self.user)

    def update_name(self, name):
        return {**deepcopy(self.user), "name": name}

    def change_password(self, current, new):
        if current != "secret123":
            raise APIError("wrong_password", "private", "request-1", 403)

    def delete_account(self, password):
        self.deleted = password

    def optimize(self, as_of=None):
        self.check()
        self.optimized = as_of
        stamp = as_of or "2025-01-01T00:00:00Z"
        return {"model_id": "m" * 64, "as_of": stamp, "weights": DATA["portfolio"]["weights"]}

    def explain(self, asset, as_of, top_k):
        self.check()
        return {
            "model_id": "m",
            "output": asset,
            "timestamp": as_of,
            "unit": "raw_policy_mean_logit",
            "base_value": 0.1,
            "prediction": 0.3,
            "contributions": [{"feature": "rsi", "contribution": 0.2, "value": 50}],
            "group_contributions": {"rsi": 0.2},
        }

    def backtest(self, strategy, window):
        self.check()
        if strategy == "benchmark":
            raise APIError("not_found", "private", "request-1", 404)
        return {**BACKTEST, "strategy": strategy, "window": window}

    def research_job(self, job_id):
        self.check()
        assert job_id == "job-1"
        status = self.states[min(self.polls, len(self.states) - 1)]
        self.polls += 1
        return {
            "job_id": job_id,
            "status": status,
            "result": self.result if status == "completed" else None,
            "failure_reason": "secret should never appear",
        }


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("network forbidden")

    monkeypatch.setattr(socket.socket, "connect", denied)


@pytest.fixture
def client(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(ui, "get_client", lambda: client)
    return client


@pytest.mark.parametrize("path", PAGES, ids=lambda path: path.stem)
def test_pages_render_http_values_without_exception(path, client):
    app = AppTest.from_file(str(path), default_timeout=15).run()
    assert not app.exception
    assert app.title or path.stem == "0_home"
    if path.stem == "0_home":
        assert "비중" in values(app.markdown)
    if path.stem == "2_rl_performance":
        assert app.dataframe[0].value.shape == (12, 4)
    if path.stem == "6_risk_monitor":
        assert len(app.metric) == 2 and len(app.get("progress")) == 2
        assert len(app.get("link_button")) == 1


@pytest.mark.parametrize("path", PAGES, ids=lambda path: path.stem)
@pytest.mark.parametrize("state", ["empty", "connection_error", "service_unavailable"])
def test_unavailable_and_empty_states_are_safe(path, state, client):
    if state == "empty":
        client.empty = True
    else:
        client.error = APIError(state, "sensitive traceback should never appear", "request-1", 503)
    app = AppTest.from_file(str(path), default_timeout=15).run()
    if path.stem == "4_research" and state != "empty":
        app.text_area[0].set_value("SPY 위험")
        app.button[0].click().run()
    assert not app.exception
    assert app.info or app.warning or path.stem in {"4_research", "7_account"}
    assert "sensitive traceback" not in str(app)


@pytest.mark.parametrize("filename", ["3_shap.py", "5_anova.py"])
def test_saved_png_rendering(filename, client):
    client.plots = True
    app = AppTest.from_file(str(ROOT / "dashboard/views" / filename), default_timeout=15).run()
    assert not app.exception
    assert len(app.get("image")) == 2


def submit_research():
    app = AppTest.from_file(str(ROOT / "dashboard/views/4_research.py"), default_timeout=15).run()
    app.text_area[0].set_value("SPY 위험")
    app.date_input[0].set_value(date(2025, 1, 1))
    app.time_input[0].set_value(time(9, 0))
    app.button[0].click().run()
    return app


def test_research_polling_trace_citations_and_no_resubmit(client):
    app = submit_research()
    assert not app.exception and "대기 중" in [item.value for item in app.info]
    app.run()
    assert "리서치 실행 중" in [item.value for item in app.info]
    app.run()
    assert not app.exception and client.submissions == 1 and client.polls == 3
    assert len(app.dataframe) == 1 and app.dataframe[0].value.iloc[0]["step"] == "verify"
    assert len(app.get("link_button")) == 1
    assert any(item.value == "검증된 결과" for item in app.markdown)
    app.run()
    assert client.submissions == 1 and client.polls == 3


def test_research_job_failure_does_not_leak_reason(client):
    client.states = ["failed"]
    app = submit_research()
    assert not app.exception and app.warning
    assert "secret should never appear" not in str(app)


def test_research_reconnect_keeps_job_without_resubmit(client):
    app = submit_research()
    client.error = APIError("connection_error", "private", "request-1")
    app.run()
    assert not app.exception and app.warning
    client.error = None
    app.run()
    app.run()
    assert not app.exception and client.submissions == 1
    assert app.dataframe


def test_research_requires_question(client):
    app = AppTest.from_file(str(ROOT / "dashboard/views/4_research.py")).run()
    app.button[0].click().run()
    assert not app.exception and app.warning and client.submissions == 0


def test_fresh_page_runtime_never_imports_model_packages():
    script = r"""
from pathlib import Path
import sys
from streamlit.testing.v1 import AppTest
from dashboard import ui
class EmptyClient:
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def health(self): return {'services': {}}
    def section(self, name):
        return {'section': name, 'as_of': '2025-01-01T00:00:00Z',
                'artifact_version': 'a'*64, 'data': {}, 'plots': []}
    def optimize(self, as_of=None):
        from dashboard.api_client import APIError
        raise APIError('service_unavailable', 'x', 'r', 503)
ui.get_client = EmptyClient
for path in [Path('dashboard/app.py'), *Path('dashboard/views').glob('*.py')]:
    app = AppTest.from_file(str(path), default_timeout=15).run()
    assert not app.exception, str(app.exception)
for name in sys.modules:
    assert name.split('.')[0] not in {'robo_advisor', 'torch', 'stable_baselines3', 'shap'}, name
"""
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT, text=True, capture_output=True, timeout=60
    )
    assert result.returncode == 0, result.stderr


def test_formatters_and_drawdown_limit_follow_stored_sign():
    from dashboard import charts

    assert ui.fmt_time("2025-01-01T00:00:00Z") == "2025-01-01 09:00 KST"
    assert ui.fmt_pct(None) == "—" and ui.fmt_metric("sharpe", 1.234) == "1.23"
    frame = charts.series_frame([{"timestamp": STAMP, "value": -0.1, "series": "DRL"}])
    figure = charts.drawdown_chart(frame, 0.15)
    assert figure.layout.shapes[0].y0 == -0.15


# ---------------------------------------------------------------- 로그인·폼


def run_app(**state):
    app = AppTest.from_file(str(APP), default_timeout=15)
    for key, value in state.items():
        app.session_state[key] = value
    return app.run()


def signed_in():
    return {"auth_token": "token-1", "auth_user": deepcopy(USER)}


def test_signed_out_users_only_see_login(client):
    app = run_app()
    assert not app.exception
    assert [item.value for item in app.subheader] == ["로그인"]
    assert "비중을 바꿔야 할지" in values(app.markdown)


def test_login_failure_then_success_enters_app(client):
    app = run_app()
    app.text_input[0].set_value("user@example.com")
    app.text_input[1].set_value("wrong")
    app.button[0].click().run()
    assert not app.exception and "올바르지 않아요" in values(app.error)
    assert "auth_token" not in app.session_state
    app.text_input[1].set_value("secret123")
    app.button[0].click().run()
    assert not app.exception and app.session_state["auth_token"] == "token-1"
    assert "비중" in values(app.markdown)


def test_signup_validates_before_calling_api_and_opens_home(client):
    app = run_app(auth_mode="회원가입")
    for index, value in enumerate(["김로보", "new@example.com", "robo1234", "robo9999"]):
        app.text_input[index].set_value(value)
    app.button[0].click().run()
    assert app.warning and not client.signups
    app.text_input[3].set_value("robo1234")
    for box in app.checkbox:
        box.check()
    app.button[0].click().run()
    assert not app.exception and client.signups == [("new@example.com", "김로보", True)]
    assert "언제쯤 쓸 계획" in values(app.markdown)


def test_guest_can_open_demo_from_login(monkeypatch):
    from dashboard.demo import DemoClient

    monkeypatch.setattr(ui, "get_client", DemoClient)
    app = run_app()
    next(item for item in app.button if item.label == "로그인 없이 데모 둘러보기").click().run()
    assert not app.exception and app.session_state["demo"]
    assert "데모" in values(app.markdown)
    assert "비중을 조금 조정하는 걸 제안해요" in values(app.markdown)


def view(name, client, **state):
    app = AppTest.from_file(str(ROOT / "dashboard/views" / name), default_timeout=15)
    for key, value in {**signed_in(), **state}.items():
        app.session_state[key] = value
    return app.run()


def submit(app, label):
    next(item for item in app.button if item.label == label).click().run()
    return app


def test_optimize_form_shows_weights_and_risk_notice(client):
    app = submit(view("1_portfolio.py", client), "자산배분 받기")
    assert not app.exception and client.optimized.endswith("+09:00")
    assert "안정추구형" in values(app.warning)
    assert len(app.dataframe) == 3  # 최신 비중표·누적 수익률 표·자산배분 결과표


def test_backtest_form_compares_strategies_and_reports_missing(client):
    app = submit(view("2_rl_performance.py", client), "조회")
    assert not app.exception
    assert app.dataframe[-1].value.shape == (12, 3)
    assert any("벤치마크" in item.value for item in app.caption)


def test_explain_form_returns_contributions(client):
    app = submit(view("3_shap.py", client), "설명 보기")
    assert not app.exception
    assert any("출력 SPY" in item.value for item in app.markdown)


def test_account_password_change_and_logout(client):
    app = view("7_account.py", client)
    assert not app.exception
    inputs = [item for item in app.text_input if item.label.endswith("비밀번호")]
    inputs[0].set_value("nope")
    next(item for item in app.text_input if item.label == "새 비밀번호").set_value("newpass123")
    next(item for item in app.text_input if item.label == "새 비밀번호 확인").set_value(
        "newpass123"
    )
    submit(app, "변경")
    assert "올바르지 않아요" in values(app.error)
    submit(app, "로그아웃")
    assert client.logged_out and "auth_token" not in app.session_state


def test_account_page_requires_login(client):
    app = AppTest.from_file(str(ROOT / "dashboard/views/7_account.py"), default_timeout=15).run()
    assert not app.exception and "로그인이 필요해요" in values(app.info)
