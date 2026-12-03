"""회원가입·로그인·내 정보·투자 성향 엔드포인트.

Bearer 토큰으로 사용자를 식별한다. 계정 저장소가 설정되지 않으면 503을 반환한다.
오류 응답은 다른 엔드포인트와 같은 ErrorResponse 형식이며 code로 원인을 구분한다.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from robo_advisor.api.accounts import PORTFOLIO_ASSETS, QUESTIONS, AccountError, AccountStore
from robo_advisor.api.schemas import ErrorResponse

STATUS = {
    "unauthorized": 401,
    "invalid_credentials": 401,
    "wrong_password": 403,
    "email_taken": 409,
    "locked": 429,
    "invalid_portfolio": 422,
}
MESSAGES = {
    "unauthorized": "Authentication is required",
    "invalid_credentials": "Email or password is incorrect",
    "wrong_password": "Current password is incorrect",
    "email_taken": "Email is already registered",
    "locked": "Too many failed attempts; try again later",
    "invalid_portfolio": "Holdings must use the 12 supported assets with non-negative amounts",
}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SignupRequest(Strict):
    email: str = Field(max_length=254)
    password: str = Field(max_length=128)
    name: str = Field(max_length=50)
    accepted_terms: bool


class LoginRequest(Strict):
    email: str = Field(max_length=254)
    password: str = Field(max_length=128)


class Profile(Strict):
    answers: dict[str, int]
    score: int
    risk_type: str
    updated_at: datetime


class User(Strict):
    id: str
    email: str
    name: str
    created_at: datetime
    profile: Profile | None = None


class AuthResponse(Strict):
    token: str
    token_type: Literal["bearer"] = "bearer"
    expires_at: datetime
    user: User


class NameUpdate(Strict):
    name: str = Field(max_length=50)


class PasswordChange(Strict):
    current_password: str = Field(max_length=128)
    new_password: str = Field(max_length=128)


class AccountDeletion(Strict):
    password: str = Field(max_length=128)


class ProfileAnswers(Strict):
    answers: dict[str, int]


Asset = Literal[PORTFOLIO_ASSETS]  # type: ignore[valid-type]


class Position(Strict):
    asset: Asset
    amount: float = Field(ge=0, allow_inf_nan=False, description="원화 평가금액")


class HoldingsUpdate(Strict):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "positions": [
                        {"asset": "SPY", "amount": 3000000},
                        {"asset": "IEF", "amount": 2000000},
                    ],
                    "cash": 500000,
                }
            ]
        },
    )
    positions: list[Position] = Field(max_length=len(PORTFOLIO_ASSETS))
    cash: float = Field(default=0, ge=0, allow_inf_nan=False)


class PositionOut(Strict):
    asset: str
    amount: float
    weight: float


class Holdings(Strict):
    positions: list[PositionOut]
    cash: float
    cash_weight: float
    total: float
    updated_at: datetime


class Question(Strict):
    id: str
    title: str
    options: list[str]


def account_error_handler(request: Request, error: AccountError):
    return JSONResponse(
        ErrorResponse(
            code=error.code,
            message=MESSAGES.get(error.code, "Account request is invalid"),
            correlation_id=request.state.correlation_id,
        ).model_dump(),
        status_code=STATUS.get(error.code, 422),
    )


def get_store(request: Request) -> AccountStore:
    store = request.app.state.services.accounts
    if store is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "accounts is not loaded")
    return store


StoreDep = Annotated[AccountStore, Depends(get_store)]


def bearer(authorization: Annotated[str | None, Header()] = None) -> str:
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise AccountError("unauthorized")
    return token


TokenDep = Annotated[str, Depends(bearer)]


def current_user(store: StoreDep, token: TokenDep) -> dict:
    return store.authenticate(token)


UserDep = Annotated[dict, Depends(current_user)]
router = APIRouter(tags=["account"])


def _session(session) -> AuthResponse:
    return AuthResponse(token=session.token, expires_at=session.expires_at, user=session.user)


@router.post("/auth/signup", status_code=status.HTTP_201_CREATED)
def signup(body: SignupRequest, store: StoreDep) -> AuthResponse:
    return _session(
        store.signup(body.email, body.password, body.name, accepted_terms=body.accepted_terms)
    )


@router.post("/auth/login")
def login(body: LoginRequest, store: StoreDep) -> AuthResponse:
    return _session(store.login(body.email, body.password))


@router.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(store: StoreDep, token: TokenDep) -> Response:
    store.logout(token)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/me")
def me(user: UserDep) -> User:
    return User(**user)


@router.patch("/me")
def update_me(body: NameUpdate, store: StoreDep, user: UserDep) -> User:
    return User(**store.update_name(user["id"], body.name))


@router.put("/me/password", status_code=status.HTTP_204_NO_CONTENT)
def change_password(
    body: PasswordChange, store: StoreDep, token: TokenDep, user: UserDep
) -> Response:
    store.change_password(user["id"], token, body.current_password, body.new_password)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
def delete_me(body: AccountDeletion, store: StoreDep, user: UserDep) -> Response:
    store.delete_account(user["id"], body.password)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/profile/questions")
def questions() -> list[Question]:
    return [Question(**{**item, "options": list(item["options"])}) for item in QUESTIONS]


@router.put("/me/profile")
def save_profile(body: ProfileAnswers, store: StoreDep, user: UserDep) -> User:
    return User(**store.save_profile(user["id"], body.answers))


@router.get("/me/portfolio")
def get_portfolio(store: StoreDep, user: UserDep) -> Holdings | None:
    """직접 입력한 보유 자산과 비중. 아직 입력하지 않았으면 null."""
    found = store.get_holdings(user["id"])
    return None if found is None else Holdings(**found)


@router.put("/me/portfolio")
def save_portfolio(body: HoldingsUpdate, store: StoreDep, user: UserDep) -> Holdings:
    """보유 자산을 통째로 바꾼다. 같은 자산을 두 번 넣으면 422."""
    assets = [p.asset for p in body.positions]
    if len(set(assets)) != len(assets):
        raise AccountError("invalid_portfolio")
    positions = {p.asset: p.amount for p in body.positions}
    return Holdings(**store.save_holdings(user["id"], positions, body.cash))


@router.delete("/me/portfolio", status_code=status.HTTP_204_NO_CONTENT)
def delete_portfolio(store: StoreDep, user: UserDep) -> Response:
    store.delete_holdings(user["id"])
    return Response(status_code=status.HTTP_204_NO_CONTENT)
