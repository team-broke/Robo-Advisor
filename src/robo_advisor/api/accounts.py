"""대시보드 사용자 계정·세션·투자 성향 저장소.

비밀번호는 표준 라이브러리 scrypt로 해시하고, 세션 토큰은 SHA-256 해시만 저장한다.
SQLAlchemy Core로 SQLite(로컬·테스트)와 PostgreSQL(배포)을 같은 코드로 다룬다.
투자 성향은 적합성 안내용이며 모델 추론 결과를 바꾸지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import math
from pathlib import Path
import re
import secrets
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    delete,
    insert,
    select,
    update,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import StaticPool

SESSION_DAYS = 7
MAX_FAILURES = 5
LOCK_MINUTES = 15
_EMAIL = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_SCRYPT = {"n": 2**14, "r": 8, "p": 1, "dklen": 64}

metadata = MetaData()
users = Table(
    "users",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("email", String(254), nullable=False, unique=True),
    Column("name", String(50), nullable=False),
    Column("password_hash", String(300), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("terms_accepted_at", DateTime(timezone=True), nullable=False),
    Column("failed_attempts", Integer, nullable=False, default=0),
    Column("locked_until", DateTime(timezone=True), nullable=True),
)
sessions = Table(
    "sessions",
    metadata,
    Column("token_hash", String(64), primary_key=True),
    Column("user_id", String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("expires_at", DateTime(timezone=True), nullable=False),
)
profiles = Table(
    "risk_profiles",
    metadata,
    Column("user_id", String(36), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
    Column("answers", JSON, nullable=False),
    Column("score", Integer, nullable=False),
    Column("risk_type", String(20), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)
# 사용자가 직접 입력한 보유 자산(원화 평가금액). 비중 계산과 화면 표시에만 쓰고 매매하지 않는다.
holdings = Table(
    "holdings",
    metadata,
    Column("user_id", String(36), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
    Column("positions", JSON, nullable=False),
    Column("cash", Float, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

# 엔진이 다루는 팀용 12자산(features.dataset.TEAM12_ASSETS와 같아야 한다).
PORTFOLIO_ASSETS = (
    "SPY",
    "IWM",
    "EFA",
    "EEM",
    "IEF",
    "TIP",
    "LQD",
    "GLD",
    "DBC",
    "VNQ",
    "KODEX_200TR",
    "KTB10Y",
)
MAX_AMOUNT = 1e13  # 자산 하나당 10조 원을 넘는 입력은 오타로 본다.

# 금융투자협회 표준 투자자 정보 확인서를 단순화한 5문항. 선택지 점수는 1~4점이다.
QUESTIONS = (
    {
        "id": "goal",
        "title": "투자의 가장 중요한 목적은 무엇인가요?",
        "options": (
            "원금 보존",
            "예금보다 조금 높은 수익",
            "시장 평균 수준의 수익",
            "높은 수익 추구",
        ),
    },
    {
        "id": "horizon",
        "title": "투자한 자금을 얼마나 유지할 수 있나요?",
        "options": ("1년 미만", "1~3년", "3~5년", "5년 이상"),
    },
    {
        "id": "experience",
        "title": "투자해 본 상품을 모두 떠올렸을 때 가장 가까운 것은?",
        "options": ("예금·적금만", "채권·펀드", "주식·ETF", "파생상품·레버리지 상품"),
    },
    {
        "id": "loss",
        "title": "투자 원금에 손실이 생긴다면 어디까지 감내할 수 있나요?",
        "options": ("손실은 원하지 않음", "-5%까지", "-15%까지", "-15%를 넘어도 감수"),
    },
    {
        "id": "share",
        "title": "전체 금융자산 중 이 투자에 쓸 비중은 어느 정도인가요?",
        "options": ("10% 미만", "10~30%", "30~50%", "50% 이상"),
    },
)
RISK_TYPES = (
    (7, "안정형"),
    (10, "안정추구형"),
    (13, "위험중립형"),
    (16, "적극투자형"),
    (20, "공격투자형"),
)


class AccountError(ValueError):
    """사용자에게 보여 줄 수 있는 계정 오류. code는 HTTP 상태와 대응한다."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Session:
    token: str
    expires_at: datetime
    user: dict


def _now():
    return datetime.now(timezone.utc)


def _aware(value):
    """SQLite는 시간대를 버리므로 UTC로 복원한다."""
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return f"scrypt${_SCRYPT['n']}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, n, salt, digest = stored.split("$")
        candidate = hashlib.scrypt(
            password.encode(), salt=bytes.fromhex(salt), **{**_SCRYPT, "n": int(n)}
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(candidate.hex(), digest)


# 존재하지 않는 이메일로 로그인할 때도 같은 비용의 검증을 하기 위한 고정 해시.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def normalize_email(email: str) -> str:
    email = email.strip().lower()
    if len(email) > 254 or not _EMAIL.fullmatch(email):
        raise AccountError("invalid_email")
    return email


def check_password(password: str) -> None:
    if (
        not 8 <= len(password) <= 128
        or not re.search(r"[A-Za-z]", password)
        or not re.search(r"\d", password)
    ):
        raise AccountError("weak_password")


def check_name(name: str) -> str:
    name = " ".join(name.split())
    if not 1 <= len(name) <= 50:
        raise AccountError("invalid_name")
    return name


def score_profile(answers: dict) -> tuple[int, str]:
    """질문 ID→선택지 번호(0부터)를 받아 점수와 성향을 돌려준다."""
    if set(answers) != {question["id"] for question in QUESTIONS}:
        raise AccountError("invalid_profile")
    score = 0
    for question in QUESTIONS:
        choice = answers[question["id"]]
        if type(choice) is not int or not 0 <= choice < len(question["options"]):
            raise AccountError("invalid_profile")
        score += choice + 1
    risk_type = next(label for limit, label in RISK_TYPES if score <= limit)
    return score, risk_type


def database_url(raw: str) -> str:
    """Railway의 postgres:// 형식을 psycopg 드라이버 URL로 바꾼다."""
    for prefix in ("postgres://", "postgresql://"):
        if raw.startswith(prefix):
            return "postgresql+psycopg://" + raw[len(prefix) :]
    return raw


def _ensure_sqlite_parent(engine) -> None:
    """SQLite 파일 DB의 상위 디렉터리가 없으면 만든다. 메모리 DB는 건너뛴다."""
    if engine.dialect.name != "sqlite":
        return
    path = engine.url.database
    if path and path != ":memory:" and not path.startswith("file:"):
        Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)


class AccountStore:
    def __init__(self, url: str):
        url = database_url(url)
        options = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            options = {"connect_args": {"check_same_thread": False}}
            if ":memory:" in url or url.rstrip("/").endswith("sqlite:"):
                options["poolclass"] = StaticPool
        self.engine = create_engine(url, **options)
        _ensure_sqlite_parent(self.engine)
        metadata.create_all(self.engine)

    def close(self):
        self.engine.dispose()

    # ------------------------------------------------------------ 조회

    def _user(self, connection, user_id):
        row = connection.execute(select(users).where(users.c.id == user_id)).mappings().first()
        if row is None:
            raise AccountError("unauthorized")
        profile = (
            connection.execute(select(profiles).where(profiles.c.user_id == user_id))
            .mappings()
            .first()
        )
        return {
            "id": row["id"],
            "email": row["email"],
            "name": row["name"],
            "created_at": _aware(row["created_at"]),
            "profile": (
                None
                if profile is None
                else {
                    "answers": profile["answers"],
                    "score": profile["score"],
                    "risk_type": profile["risk_type"],
                    "updated_at": _aware(profile["updated_at"]),
                }
            ),
        }

    def _issue(self, connection, user_id):
        token = secrets.token_urlsafe(32)
        now = _now()
        expires = now + timedelta(days=SESSION_DAYS)
        connection.execute(
            insert(sessions).values(
                token_hash=_token_hash(token), user_id=user_id, created_at=now, expires_at=expires
            )
        )
        return Session(token, expires, self._user(connection, user_id))

    def authenticate(self, token: str | None) -> dict:
        if not token:
            raise AccountError("unauthorized")
        with self.engine.begin() as connection:
            row = (
                connection.execute(
                    select(sessions).where(sessions.c.token_hash == _token_hash(token))
                )
                .mappings()
                .first()
            )
            if row is not None and _aware(row["expires_at"]) > _now():
                return self._user(connection, row["user_id"])
            if row is not None:
                connection.execute(
                    delete(sessions).where(sessions.c.token_hash == row["token_hash"])
                )
        raise AccountError("unauthorized")

    # ------------------------------------------------------------ 가입·로그인

    def signup(self, email: str, password: str, name: str, *, accepted_terms: bool) -> Session:
        if not accepted_terms:
            raise AccountError("terms_required")
        email, name = normalize_email(email), check_name(name)
        check_password(password)
        now = _now()
        user_id = str(uuid4())
        try:
            with self.engine.begin() as connection:
                connection.execute(
                    insert(users).values(
                        id=user_id,
                        email=email,
                        name=name,
                        password_hash=hash_password(password),
                        created_at=now,
                        terms_accepted_at=now,
                        failed_attempts=0,
                    )
                )
                return self._issue(connection, user_id)
        except IntegrityError:
            raise AccountError("email_taken") from None

    def login(self, email: str, password: str) -> Session:
        try:
            email = normalize_email(email)
        except AccountError:
            raise AccountError("invalid_credentials") from None
        with self.engine.begin() as connection:
            row = connection.execute(select(users).where(users.c.email == email)).mappings().first()
            if row is None:
                # 가입 여부를 응답 시간으로 드러내지 않도록 같은 비용의 해시를 계산한다.
                verify_password(password, _DUMMY_HASH)
                raise AccountError("invalid_credentials")
            locked = _aware(row["locked_until"])
            if locked is not None and locked > _now():
                raise AccountError("locked")
            valid = verify_password(password, row["password_hash"])
            if not valid:
                failures = row["failed_attempts"] + 1
                values = {"failed_attempts": failures}
                if failures >= MAX_FAILURES:
                    values = {
                        "failed_attempts": 0,
                        "locked_until": _now() + timedelta(minutes=LOCK_MINUTES),
                    }
                # 실패 기록은 오류를 던지기 전에 커밋해야 잠금이 유지된다.
                connection.execute(update(users).where(users.c.id == row["id"]).values(**values))
        if not valid:
            raise AccountError("invalid_credentials")
        with self.engine.begin() as connection:
            connection.execute(
                update(users)
                .where(users.c.id == row["id"])
                .values(failed_attempts=0, locked_until=None)
            )
            return self._issue(connection, row["id"])

    def logout(self, token: str) -> None:
        with self.engine.begin() as connection:
            connection.execute(delete(sessions).where(sessions.c.token_hash == _token_hash(token)))

    # ------------------------------------------------------------ 내 정보

    def update_name(self, user_id: str, name: str) -> dict:
        name = check_name(name)
        with self.engine.begin() as connection:
            connection.execute(update(users).where(users.c.id == user_id).values(name=name))
            return self._user(connection, user_id)

    def change_password(self, user_id: str, token: str, current: str, new: str) -> None:
        check_password(new)
        with self.engine.begin() as connection:
            row = connection.execute(select(users).where(users.c.id == user_id)).mappings().first()
            if row is None or not verify_password(current, row["password_hash"]):
                raise AccountError("wrong_password")
            connection.execute(
                update(users).where(users.c.id == user_id).values(password_hash=hash_password(new))
            )
            # 다른 기기의 세션은 끊고 현재 세션만 유지한다.
            connection.execute(
                delete(sessions).where(
                    sessions.c.user_id == user_id, sessions.c.token_hash != _token_hash(token)
                )
            )

    def delete_account(self, user_id: str, password: str) -> None:
        with self.engine.begin() as connection:
            row = connection.execute(select(users).where(users.c.id == user_id)).mappings().first()
            if row is None or not verify_password(password, row["password_hash"]):
                raise AccountError("wrong_password")
            for table, column in (
                (sessions, sessions.c.user_id),
                (profiles, profiles.c.user_id),
                (holdings, holdings.c.user_id),
                (users, users.c.id),
            ):
                connection.execute(delete(table).where(column == user_id))

    def save_profile(self, user_id: str, answers: dict) -> dict:
        score, risk_type = score_profile(answers)
        values = {"answers": answers, "score": score, "risk_type": risk_type, "updated_at": _now()}
        with self.engine.begin() as connection:
            changed = connection.execute(
                update(profiles).where(profiles.c.user_id == user_id).values(**values)
            ).rowcount
            if not changed:
                connection.execute(insert(profiles).values(user_id=user_id, **values))
            return self._user(connection, user_id)

    # ------------------------------------------------------------ 보유 자산

    def get_holdings(self, user_id: str) -> dict | None:
        with self.engine.connect() as connection:
            row = (
                connection.execute(select(holdings).where(holdings.c.user_id == user_id))
                .mappings()
                .first()
            )
        return None if row is None else _portfolio(row["positions"], row["cash"], row["updated_at"])

    def save_holdings(self, user_id: str, positions: dict, cash: float) -> dict:
        positions, cash = check_holdings(positions, cash)
        values = {"positions": positions, "cash": cash, "updated_at": _now()}
        with self.engine.begin() as connection:
            changed = connection.execute(
                update(holdings).where(holdings.c.user_id == user_id).values(**values)
            ).rowcount
            if not changed:
                connection.execute(insert(holdings).values(user_id=user_id, **values))
        return _portfolio(positions, cash, values["updated_at"])

    def delete_holdings(self, user_id: str) -> None:
        with self.engine.begin() as connection:
            connection.execute(delete(holdings).where(holdings.c.user_id == user_id))


def _amount(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AccountError("invalid_portfolio")
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= MAX_AMOUNT:
        raise AccountError("invalid_portfolio")
    return value


def check_holdings(positions: dict, cash) -> tuple[dict, float]:
    """12자산 밖의 자산, 음수·무한대·과대 금액, 합계 0을 거부한다. 0원 자산은 뺀다."""
    if not isinstance(positions, dict) or any(a not in PORTFOLIO_ASSETS for a in positions):
        raise AccountError("invalid_portfolio")
    cleaned = {a: _amount(positions[a]) for a in PORTFOLIO_ASSETS if a in positions}
    cleaned = {a: v for a, v in cleaned.items() if v > 0}
    cash = _amount(cash)
    if sum(cleaned.values()) + cash <= 0:
        raise AccountError("invalid_portfolio")
    return cleaned, cash


def _portfolio(positions: dict, cash: float, updated_at) -> dict:
    total = sum(positions.values()) + cash
    return {
        "positions": [
            {"asset": a, "amount": positions[a], "weight": positions[a] / total}
            for a in PORTFOLIO_ASSETS
            if a in positions
        ],
        "cash": cash,
        "cash_weight": cash / total,
        "total": total,
        "updated_at": _aware(updated_at),
    }
