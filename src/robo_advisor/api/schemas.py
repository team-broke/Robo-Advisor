"""API 요청·응답 스키마와 Swagger 예제."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from robo_advisor.schemas.common import NonEmptyString, PortfolioWeights, UTCDateTime
from robo_advisor.research.contracts import ResearchResult

AS_OF_EXAMPLE = "2024-03-04T06:30:00Z"
STRATEGIES = ("ppo", "mvo", "equal_weight", "benchmark")
Strategy = Literal["ppo", "mvo", "equal_weight", "benchmark"]


def _examples(*examples: dict) -> ConfigDict:
    return ConfigDict(extra="forbid", json_schema_extra={"examples": list(examples)})


class HealthResponse(BaseModel):
    model_config = _examples(
        {
            "status": "ok",
            "services": {
                "optimizer": True,
                "explainer": True,
                "research": False,
                "backtests": True,
            },
        }
    )

    status: Literal["ok"]
    services: dict[str, bool]
    reasons: dict[str, str] = Field(default_factory=dict)


class OptimizeRequest(BaseModel):
    model_config = _examples({"as_of": AS_OF_EXAMPLE})

    as_of: UTCDateTime | None = Field(
        default=None,
        description=(
            "이 시각의 저장 관측으로 계산한다. 시간대 필수, 정확히 일치해야 한다. "
            "생략하거나 null이면 요청 시각 이하의 가장 최근 관측을 쓰고, 응답 as_of로 알려준다."
        ),
    )


class OptimizeResponse(BaseModel):
    model_config = _examples(
        {
            "model_id": "alfred-v2-best",
            "as_of": AS_OF_EXAMPLE,
            "weights": {
                "asset_weights": [
                    {"asset": "SPY", "weight": 0.35},
                    {"asset": "IEF", "weight": 0.25},
                    {"asset": "GLD", "weight": 0.2},
                ],
                "cash_weight": 0.2,
            },
        }
    )

    model_id: str
    as_of: UTCDateTime
    weights: PortfolioWeights
    decision_kind: Literal["historical_research"] | None = None


class ExplainRequest(BaseModel):
    model_config = _examples({"asset": "SPY", "as_of": AS_OF_EXAMPLE, "top_k": 10})

    asset: NonEmptyString = Field(description="설명할 출력 이름. 자산 티커 또는 CASH.")
    as_of: UTCDateTime
    top_k: int = Field(default=10, ge=1, le=289, description="절댓값 기준 상위 기여 피처 수")


class FeatureContribution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature: str
    contribution: float
    value: float | None = None


class ExplainResponse(BaseModel):
    model_config = _examples(
        {
            "model_id": "alfred-v2-best",
            "output": "SPY",
            "timestamp": AS_OF_EXAMPLE,
            "unit": "raw_policy_mean_logit",
            "base_value": 0.1,
            "prediction": -0.05,
            "contributions": [
                {"feature": "weight__CASH", "contribution": -0.5, "value": 0.2},
                {"feature": "simple_return_lag_0__SPY", "contribution": 0.3, "value": 0.012},
            ],
            "group_contributions": {"simple_return": 0.3, "weight": -0.5, "rsi": 0.05},
        }
    )

    model_id: str
    output: str
    timestamp: UTCDateTime
    unit: Literal["raw_policy_mean_logit", "target_weight"] = Field(
        default="raw_policy_mean_logit",
        description="정책 평균 로짓 또는 목표 비중(0–1).",
    )
    base_value: float
    prediction: float
    contributions: list[FeatureContribution]
    group_contributions: dict[str, float]


class ResearchQuery(BaseModel):
    model_config = _examples({"question": "SPY 단기 위험 요인", "as_of": AS_OF_EXAMPLE})

    question: NonEmptyString = Field(max_length=1000)
    as_of: UTCDateTime = Field(description="이 시각까지 사용 가능했던 문서만 근거로 쓴다.")
    detailed: bool = Field(
        default=False, description="출처 검증과 재검색을 포함하는 상세 리포트를 요청한다."
    )


LibrarySource = Literal["dart", "rss", "naver_news"]


class LibraryDocument(BaseModel):
    """에이전트가 근거로 쓰는 수집 문서 한 건. 원문 본문은 담지 않는다."""

    doc_id: str
    source: LibrarySource
    source_name: str
    title: str
    summary: str = Field(description="300자 이내 요약")
    url: str = Field(description="원문 링크")
    published_at: UTCDateTime
    published_precision: Literal["date", "datetime"]
    available_at: UTCDateTime = Field(description="에이전트가 이 문서를 쓸 수 있게 된 시각")
    related_assets: list[str] = Field(default_factory=list)


class LibraryPage(BaseModel):
    model_config = _examples(
        {
            "total": 1,
            "offset": 0,
            "limit": 30,
            "counts": {"dart": 1},
            "items": [
                {
                    "doc_id": "dart-20241203000123",
                    "source": "dart",
                    "source_name": "DART",
                    "title": "삼성전자 주요사항보고서",
                    "summary": "자기주식 취득 결정",
                    "url": "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20241203000123",
                    "published_at": "2024-12-03T00:00:00Z",
                    "published_precision": "date",
                    "available_at": "2024-12-03T09:00:00Z",
                    "related_assets": ["KOSPI200"],
                }
            ],
        }
    )

    total: int
    offset: int
    limit: int
    counts: dict[str, int] = Field(description="출처 유형별 전체 문서 수(필터 전)")
    items: list[LibraryDocument]


class ResearchJob(BaseModel):
    model_config = _examples({"job_id": "3f2c9a", "status": "queued"})

    job_id: str
    status: Literal["queued"]


class BacktestResponse(BaseModel):
    model_config = _examples(
        {
            "strategy": "mvo",
            "window": "2024",
            "start": "2023-12-31T15:00:00Z",
            "end": "2024-12-31T15:00:00Z",
            "metrics": {"cumulative_return": 0.071, "sharpe": 1.12, "mdd": 0.048, "beta": None},
        }
    )

    strategy: Strategy
    window: str
    start: UTCDateTime
    end: UTCDateTime
    metrics: dict[str, float | None] = Field(description="정의 불가능한 지표(NaN)는 null")


class ResearchJobStatus(BaseModel):
    """보존 중인 비동기 리서치 job의 상태와 완료 결과."""

    model_config = _examples(
        {"job_id": "3f2c9a", "status": "running", "result": None, "failure_reason": None},
        {
            "job_id": "3f2c9a",
            "status": "failed",
            "result": None,
            "failure_reason": "insufficient_evidence",
        },
    )

    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    result: ResearchResult | None = None
    failure_reason: str | None = None
    stage: Literal["searching", "refining"] | None = Field(
        default=None,
        description="실행 중 단계: searching(빠른 답변) · refining(실패해 정밀 경로로 다시 실행)",
    )
    correlation_id: str | None = Field(default=None, description="최초 제출 요청의 correlation ID")


class ErrorResponse(BaseModel):
    model_config = _examples(
        {
            "code": "service_unavailable",
            "message": "Service is unavailable",
            "correlation_id": "request-123",
        }
    )

    code: str
    message: str
    correlation_id: str


DashboardSection = Literal["portfolio", "rl_performance", "shap", "anova", "risk_monitor"]


class DashboardPlot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
    title: str
    role: str


class DashboardResponse(BaseModel):
    """사전 계산 산출물의 시점·버전과 화면 표시용 값."""

    model_config = _examples(
        {
            "section": "portfolio",
            "as_of": AS_OF_EXAMPLE,
            "model_id": None,
            "artifact_version": "a" * 64,
            "data": {"weights": None, "cumulative_returns": []},
            "plots": [],
        }
    )
    section: DashboardSection
    as_of: UTCDateTime
    model_id: str | None = None
    artifact_version: str = Field(pattern=r"^[a-f0-9]{64}$")
    data: dict[str, JsonValue]
    plots: list[DashboardPlot] = Field(default_factory=list)
