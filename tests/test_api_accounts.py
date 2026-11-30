"""회원가입·로그인·세션·투자 성향 API를 메모리 SQLite로 검증한다."""

from datetime import timedelta

from fastapi.testclient import TestClient
import pytest

from robo_advisor.api import accounts
from robo_advisor.api.accounts import AccountStore, score_profile
from robo_advisor.api.app import create_app
from robo_advisor.api.services import Services

PASSWORD = "secret123"
ANSWERS = {"goal": 2, "horizon": 3, "experience": 2, "loss": 2, "share": 1}


@pytest.fixture
def store():
    store = AccountStore("sqlite://")
    yield store
    store.close()


@pytest.fixture
def client(store):
    return TestClient(create_app(Services(accounts=store)))


def signup(client, email="user@example.com", **overrides):
    body = {"email": email, "password": PASSWORD, "name": "홍길동", "accepted_terms": True}
    return client.post("/auth/signup", json={**body, **overrides})


def auth(token):
    return {"Authorization": f"Bearer {token}"}


def test_signup_login_me_logout_flow(client):
    created = signup(client, email=" User@Example.com ")
    assert created.status_code == 201
    body = created.json()
    assert body["user"]["email"] == "user@example.com" and body["user"]["profile"] is None
    assert "password" not in str(body)
    login = client.post("/auth/login", json={"email": "user@example.com", "password": PASSWORD})
    token = login.json()["token"]
    assert client.get("/me", headers=auth(token)).json()["name"] == "홍길동"
    assert client.post("/auth/logout", headers=auth(token)).status_code == 204
    assert client.get("/me", headers=auth(token)).json()["code"] == "unauthorized"


@pytest.mark.parametrize(
    "overrides, code",
    [
        ({"email": "not-an-email"}, "invalid_email"),
        ({"password": "short1"}, "weak_password"),
        ({"password": "onlyletters"}, "weak_password"),
        ({"name": "   "}, "invalid_name"),
        ({"accepted_terms": False}, "terms_required"),
    ],
)
def test_signup_validation_codes(client, overrides, code):
    response = signup(client, **overrides)
    assert response.status_code == 422 and response.json()["code"] == code


def test_duplicate_email_and_generic_login_failure(client):
    signup(client)
    assert signup(client).json()["code"] == "email_taken"
    for email in ("user@example.com", "nobody@example.com"):
        response = client.post("/auth/login", json={"email": email, "password": "wrong123"})
        assert response.status_code == 401 and response.json()["code"] == "invalid_credentials"


def test_lockout_after_repeated_failures(client):
    signup(client)
    for _ in range(accounts.MAX_FAILURES):
        client.post("/auth/login", json={"email": "user@example.com", "password": "wrong123"})
    response = client.post("/auth/login", json={"email": "user@example.com", "password": PASSWORD})
    assert response.status_code == 429 and response.json()["code"] == "locked"


def test_expired_session_is_rejected(client, store, monkeypatch):
    token = signup(client).json()["token"]
    later = accounts._now() + timedelta(days=accounts.SESSION_DAYS, seconds=1)
    monkeypatch.setattr(accounts, "_now", lambda: later)
    assert client.get("/me", headers=auth(token)).status_code == 401


def test_profile_questions_scoring_and_update(client):
    token = signup(client).json()["token"]
    questions = client.get("/profile/questions").json()
    assert [item["id"] for item in questions] == list(ANSWERS)
    saved = client.put("/me/profile", json={"answers": ANSWERS}, headers=auth(token)).json()
    assert saved["profile"]["score"] == 15 and saved["profile"]["risk_type"] == "적극투자형"
    bad = client.put("/me/profile", json={"answers": {"goal": 9}}, headers=auth(token))
    assert bad.json()["code"] == "invalid_profile"


@pytest.mark.parametrize(
    "answers, label",
    [
        ((0,) * 5, "안정형"),
        ((1,) * 5, "안정추구형"),
        ((2,) * 5, "적극투자형"),
        ((3,) * 5, "공격투자형"),
    ],
)
def test_score_boundaries(answers, label):
    assert score_profile(dict(zip(ANSWERS, answers)))[1] == label


def test_name_password_change_revokes_other_sessions_and_delete(client):
    first = signup(client).json()["token"]
    second = client.post(
        "/auth/login", json={"email": "user@example.com", "password": PASSWORD}
    ).json()["token"]
    renamed = client.patch("/me", json={"name": " 김  철수 "}, headers=auth(first)).json()
    assert renamed["name"] == "김 철수"
    wrong = client.put(
        "/me/password",
        json={"current_password": "nope1234", "new_password": "newpass123"},
        headers=auth(first),
    )
    assert wrong.status_code == 403
    changed = client.put(
        "/me/password",
        json={"current_password": PASSWORD, "new_password": "newpass123"},
        headers=auth(first),
    )
    assert changed.status_code == 204
    assert client.get("/me", headers=auth(first)).status_code == 200
    assert client.get("/me", headers=auth(second)).status_code == 401
    deleted = client.request("DELETE", "/me", json={"password": "newpass123"}, headers=auth(first))
    assert deleted.status_code == 204
    assert client.get("/me", headers=auth(first)).status_code == 401
    assert signup(client).status_code == 201


def test_accounts_unconfigured_returns_503():
    client = TestClient(create_app(Services()))
    response = client.post("/auth/login", json={"email": "a@b.co", "password": PASSWORD})
    assert response.status_code == 503 and response.json()["code"] == "service_unavailable"


def test_postgres_url_uses_psycopg_driver():
    assert accounts.database_url("postgres://u:p@h:5432/db") == "postgresql+psycopg://u:p@h:5432/db"
    assert accounts.database_url("sqlite:///x.db") == "sqlite:///x.db"


def test_passwords_are_hashed_and_verified():
    stored = accounts.hash_password(PASSWORD)
    assert PASSWORD not in stored and accounts.verify_password(PASSWORD, stored)
    assert not accounts.verify_password("other123", stored)


def test_sqlite_file_store_creates_missing_parent_directory(tmp_path):
    path = tmp_path / "nested" / "state" / "accounts.db"
    store = AccountStore(f"sqlite:///{path}")
    try:
        client = TestClient(create_app(Services(accounts=store)))
        assert signup(client).status_code == 201
    finally:
        store.close()
    assert path.is_file()


def test_env_example_enables_account_store_by_default():
    from pathlib import Path

    lines = (Path(__file__).resolve().parents[1] / ".env.example").read_text().splitlines()
    values = [line.split("=", 1)[1] for line in lines if line.startswith("API_DATABASE_URL=")]
    assert values == ["sqlite:///state/accounts.db"]


# ---------------------------------------------------------------- 보유 자산


def test_portfolio_assets_match_engine_universe():
    from robo_advisor.features.dataset import TEAM12_ASSETS

    assert accounts.PORTFOLIO_ASSETS == TEAM12_ASSETS


def test_portfolio_round_trip_weights_and_isolation(client):
    first = auth(signup(client).json()["token"])
    other = auth(signup(client, email="other@example.com").json()["token"])
    assert client.get("/me/portfolio", headers=first).json() is None

    body = {
        "positions": [{"asset": "SPY", "amount": 6_000_000}, {"asset": "IEF", "amount": 3_000_000}],
        "cash": 1_000_000,
    }
    saved = client.put("/me/portfolio", json=body, headers=first)
    assert saved.status_code == 200
    data = saved.json()
    assert data["total"] == 10_000_000
    assert [(p["asset"], p["weight"]) for p in data["positions"]] == [("SPY", 0.6), ("IEF", 0.3)]
    assert data["cash_weight"] == 0.1
    assert client.get("/me/portfolio", headers=first).json()["positions"] == data["positions"]
    assert client.get("/me/portfolio", headers=other).json() is None

    replaced = client.put(
        "/me/portfolio",
        json={"positions": [{"asset": "GLD", "amount": 1}], "cash": 0},
        headers=first,
    ).json()
    assert [p["asset"] for p in replaced["positions"]] == ["GLD"]
    assert client.delete("/me/portfolio", headers=first).status_code == 204
    assert client.get("/me/portfolio", headers=first).json() is None


@pytest.mark.parametrize(
    "body",
    [
        {"positions": [{"asset": "TSLA", "amount": 1}], "cash": 0},
        {"positions": [{"asset": "SPY", "amount": -1}], "cash": 0},
        {"positions": [], "cash": 0},
        {"positions": [{"asset": "SPY", "amount": 0}], "cash": 0},
        {"positions": [{"asset": "SPY", "amount": 1}, {"asset": "SPY", "amount": 2}], "cash": 0},
        {"positions": [{"asset": "SPY", "amount": 1e14}], "cash": 0},
        {"positions": [{"asset": "SPY", "amount": 1}], "cash": 0, "extra": True},
    ],
)
def test_portfolio_rejects_invalid_holdings(client, body):
    headers = auth(signup(client).json()["token"])
    response = client.put("/me/portfolio", json=body, headers=headers)
    assert response.status_code == 422
    assert client.get("/me/portfolio", headers=headers).json() is None


def test_portfolio_requires_login_and_is_removed_with_account(client, store):
    assert client.get("/me/portfolio").status_code == 401
    token = signup(client).json()["token"]
    user_id = client.get("/me", headers=auth(token)).json()["id"]
    body = {"positions": [{"asset": "SPY", "amount": 1}], "cash": 0}
    client.put("/me/portfolio", json=body, headers=auth(token))
    response = client.request("DELETE", "/me", json={"password": PASSWORD}, headers=auth(token))
    assert response.status_code == 204
    assert store.get_holdings(user_id) is None
