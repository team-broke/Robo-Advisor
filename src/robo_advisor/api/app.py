"""FastAPI 앱: /health, /optimize, /explain, /research, /backtest.

요청 경로에서는 학습이나 전체 SHAP 계산을 하지 않는다. 각 엔드포인트는 주입된
서비스(``Services``)에 위임하고, 로드되지 않은 서비스는 503으로 응답한다.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse, Response

from robo_advisor.api.schemas import (
    BacktestResponse,
    ExplainRequest,
    ExplainResponse,
    ErrorResponse,
    DashboardResponse,
    DashboardSection,
    FeatureContribution,
    HealthResponse,
    LibraryPage,
    LibrarySource,
    OptimizeRequest,
    OptimizeResponse,
    ResearchJob,
    ResearchJobStatus,
    ResearchQuery,
    Strategy,
)
from robo_advisor.api.services import NotFoundError, Services
from robo_advisor.api.observability import (
    install_observability,
    log_event,
    log_policy_decision,
    log_research_result,
)
from robo_advisor.research.contracts import ResearchResult


def get_services(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(get_services)]


def _require(service: Any, name: str) -> Any:
    if service is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"{name} is not loaded")
    return service


def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def create_app(services: Services | None = None, *, preload_settings=None, loaders=None) -> FastAPI:
    from robo_advisor.api.lifecycle import make_lifespan

    app = FastAPI(
        title="Robo-Advisor API",
        description="PPO 자산배분·SHAP 설명·리서치 근거·백테스트 결과 조회",
        version="0.1.0",
        lifespan=make_lifespan(services, settings=preload_settings, loaders=loaders),
        responses={code: {"model": ErrorResponse} for code in (404, 422, 503, 500)},
    )
    app.state.services = services or Services()
    app.state.service_reasons = {}

    @app.get("/health", tags=["system"], response_model_exclude_defaults=True)
    def health(request: Request, services: ServicesDep) -> HealthResponse:
        return HealthResponse(
            status="ok", services=services.loaded(), reasons=request.app.state.service_reasons
        )

    @app.get("/ready", include_in_schema=False)
    def ready(request: Request, services: ServicesDep):
        errors = []
        if getattr(request.app.state, "require_research", False) and services.research is None:
            errors.append("research_unavailable")
        if getattr(request.app.state, "require_frozen_serving", False):
            optimizer, explainer = services.optimizer, services.explainer
            dashboard, backtests = services.dashboard, services.backtests
            if any(item is None for item in (optimizer, explainer, dashboard, backtests)):
                errors.append("frozen_bundle_unavailable")
            elif getattr(optimizer, "decision_kind", None) != "historical_research":
                errors.append("frozen_policy_required")
            else:
                model_id = optimizer.model_id
                if (
                    explainer.model_id != model_id
                    or getattr(backtests, "model_id", None) != model_id
                ):
                    errors.append("frozen_model_mismatch")
                try:
                    for name in ("portfolio", "rl_performance", "shap", "risk_monitor"):
                        if dashboard.get(name).get("model_id") != model_id:
                            errors.append(f"frozen_{name}_mismatch")
                except NotFoundError:
                    errors.append("frozen_dashboard_incomplete")
        return JSONResponse(
            status_code=503 if errors else 200,
            content={"status": "unavailable" if errors else "ready", "reasons": errors},
        )

    @app.post("/optimize", tags=["allocation"], response_model_exclude_none=True)
    def optimize(body: OptimizeRequest, services: ServicesDep) -> OptimizeResponse:
        optimizer = _require(services.optimizer, "optimizer")
        as_of = body.as_of or optimizer.latest_as_of(datetime.now(timezone.utc))
        weights = optimizer.optimize(as_of)
        response = OptimizeResponse(
            model_id=optimizer.model_id,
            as_of=as_of,
            weights=weights,
            decision_kind=getattr(optimizer, "decision_kind", None),
        )
        log_policy_decision(optimizer, as_of)
        return response

    @app.post("/explain", tags=["explanation"])
    def explain(body: ExplainRequest, services: ServicesDep) -> ExplainResponse:
        explainer = _require(services.explainer, "explainer")
        result = explainer.explain(body.asset, body.as_of)
        contributions = result["contributions"]
        observation = result.get("observation")
        top = contributions.abs().sort_values(ascending=False, kind="stable").index[: body.top_k]
        return ExplainResponse(
            model_id=explainer.model_id,
            output=result["output"],
            timestamp=result["timestamp"],
            unit=result.get("unit", "raw_policy_mean_logit"),
            base_value=result["base_value"],
            prediction=result["prediction"],
            contributions=[
                FeatureContribution(
                    feature=str(name),
                    contribution=float(contributions[name]),
                    value=None if observation is None else _finite_or_none(observation[name]),
                )
                for name in top
            ],
            group_contributions={
                str(name): float(value) for name, value in result["group_contributions"].items()
            },
        )

    @app.post(
        "/research",
        tags=["research"],
        response_model=ResearchResult,
        responses={
            status.HTTP_202_ACCEPTED: {
                "model": ResearchJob,
                "description": "캐시에 없어 비동기 job으로 등록됨",
            }
        },
    )
    def research(body: ResearchQuery, services: ServicesDep) -> Any:
        service = _require(services.research, "research")
        options = {"detailed": True} if body.detailed else {}
        cached = service.cached(body.question, body.as_of, **options)
        if cached is not None:
            log_research_result(cached, model_id=getattr(service, "model_id", None))
            return cached
        job = ResearchJob(
            job_id=service.submit(body.question, body.as_of, **options), status="queued"
        )
        return JSONResponse(job.model_dump(), status_code=status.HTTP_202_ACCEPTED)

    @app.get("/research/documents", tags=["research"])
    def research_documents(
        services: ServicesDep,
        source: Annotated[LibrarySource | None, Query(description="출처 유형")] = None,
        q: Annotated[str | None, Query(max_length=100, description="제목·요약 검색어")] = None,
        asset: Annotated[str | None, Query(max_length=32, description="관련 자산")] = None,
        doc_id: Annotated[str | None, Query(max_length=256, description="인용 문서 ID")] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 30,
        offset: Annotated[int, Query(ge=0, le=100_000)] = 0,
    ) -> LibraryPage:
        from robo_advisor.api.library import library_page

        service = _require(services.research, "research")
        documents = _require(getattr(service, "documents", None), "research documents")
        return LibraryPage.model_validate(
            library_page(
                documents,
                now=datetime.now(timezone.utc),
                source=source,
                query=(q or "").strip() or None,
                asset=asset,
                doc_id=doc_id,
                limit=limit,
                offset=offset,
            )
        )

    @app.get("/research/jobs/{job_id}", tags=["research"])
    def research_job(job_id: str, services: ServicesDep) -> ResearchJobStatus:
        service = _require(services.research, "research")
        lookup = _require(getattr(service, "job", None), "research job lookup")
        result = lookup(job_id)
        log_event(
            "research_job_observed",
            job_id=result.job_id,
            origin_correlation_id=result.correlation_id,
            status=result.status,
        )
        return result

    @app.get("/backtest", tags=["backtest"])
    def backtest(
        strategy: Annotated[Strategy, Query(description="전략 이름")],
        window: Annotated[str, Query(min_length=1, max_length=32, examples=["2024"])],
        services: ServicesDep,
    ) -> BacktestResponse:
        store = _require(services.backtests, "backtests")
        summary = store.get(strategy, window)
        metrics = {name: _finite_or_none(value) for name, value in summary["metrics"].items()}
        return BacktestResponse(**{**summary, "metrics": metrics})

    @app.get("/dashboard/{section}", tags=["dashboard"])
    def dashboard_section(section: DashboardSection, services: ServicesDep) -> DashboardResponse:
        store = _require(services.dashboard, "dashboard")
        return store.get(section)

    @app.get(
        "/dashboard/{section}/plots/{plot_id}",
        tags=["dashboard"],
        responses={200: {"content": {"image/png": {}}, "description": "사전 계산 PNG"}},
    )
    def dashboard_plot(section: DashboardSection, plot_id: str, services: ServicesDep):
        store = _require(services.dashboard, "dashboard")
        content, digest = store.plot(section, plot_id)
        return Response(content, media_type="image/png", headers={"ETag": digest})

    from robo_advisor.api.accounts import AccountError
    from robo_advisor.api.auth import account_error_handler, router as account_router

    from robo_advisor.api.chat import RateLimiter, router as chat_router

    app.include_router(account_router)
    app.include_router(chat_router)
    app.state.chat_limiter = RateLimiter()
    install_observability(app)
    app.add_exception_handler(AccountError, account_error_handler)
    return app


# `uvicorn robo_advisor.api.app:app` 진입점. 산출물 로드는 lifespan에서 수행한다.
app = create_app()
