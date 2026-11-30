"""HTTP 화면 자료만 사용하는 공통 렌더러와 오류·빈 상태·job 상태 표시."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import wraps
from io import BytesIO
from urllib.parse import urlsplit
from uuid import uuid4
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard.api_client import APIClient, APIError

SEOUL = ZoneInfo("Asia/Seoul")
METRICS = (
    "cumulative_return",
    "cagr",
    "volatility",
    "var_95",
    "cvar_95",
    "mdd",
    "sharpe",
    "sortino",
    "calmar",
    "alpha",
    "beta",
    "information_ratio",
)
METRIC_LABELS = {
    "cumulative_return": "누적 수익률",
    "cagr": "연환산 수익률 (CAGR)",
    "volatility": "변동성",
    "var_95": "VaR 95%",
    "cvar_95": "CVaR 95%",
    "mdd": "최대 낙폭 (MDD)",
    "sharpe": "샤프 비율",
    "sortino": "소르티노 비율",
    "calmar": "칼마 비율",
    "alpha": "알파",
    "beta": "베타",
    "information_ratio": "정보 비율",
}
PERCENT_METRICS = {"cumulative_return", "cagr", "volatility", "var_95", "cvar_95", "mdd", "alpha"}

# 홈 화면 서비스 카드. pages는 해당 서비스 자료를 쓰는 화면이다.
SERVICES = {
    "dashboard": ("화면 자료", "포트폴리오·성과·SHAP·ANOVA·리스크 화면의 사전 계산 자료"),
    "research": ("출처 기반 리서치", "질문에 대해 출처가 검증된 리서치를 비동기로 생성"),
    "optimizer": ("자산배분 추론", "평가 시각 기준 PPO 정책의 포트폴리오 비중 (/optimize)"),
    "explainer": ("의사결정 설명", "개별 출력의 SHAP 기여도 계산 결과 (/explain)"),
    "backtests": ("백테스트 결과", "전략·윈도우별 성과 지표 조회 (/backtest)"),
}
PAGES = (
    ("views/1_portfolio.py", "포트폴리오", ":material/donut_large:", "최신 비중과 누적 수익률"),
    ("views/2_rl_performance.py", "RL 성과", ":material/monitoring:", "12개 지표와 전략 비교"),
    ("views/3_shap.py", "SHAP 설명", ":material/insights:", "피처 중요도와 기여도"),
    ("views/4_research.py", "리서치", ":material/travel_explore:", "출처가 있는 리서치 요청"),
    ("views/5_anova.py", "ANOVA 검정", ":material/functions:", "전략·보상 간 통계 검정"),
    ("views/6_risk_monitor.py", "리스크 모니터링", ":material/shield:", "VaR·낙폭·Safe-Guard"),
)
EVENT_LABELS = {
    "earnings_shock": "실적 충격",
    "regulation_change": "규제 변화",
    "sharp_move": "급격한 가격 변동",
    "geopolitical": "지정학 리스크",
}
EXAMPLE_QUESTIONS = ("SPY 단기 위험 요인", "미국 장기채 금리 리스크", "금 가격 변동 요인")


# ---------------------------------------------------------------- 형식


def fmt_time(value):
    """ISO 시각을 서울 시간 문자열로 바꾼다. 해석할 수 없으면 원문을 둔다."""
    try:
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("UTC")
        return stamp.tz_convert(SEOUL).strftime("%Y-%m-%d %H:%M KST")
    except (ValueError, TypeError):
        return str(value)


def fmt_pct(value, digits=2):
    return "—" if value is None or pd.isna(value) else f"{value:.{digits}%}"


def fmt_num(value, digits=2):
    return "—" if value is None or pd.isna(value) else f"{value:,.{digits}f}"


def fmt_metric(name, value):
    return fmt_pct(value) if name in PERCENT_METRICS else fmt_num(value)


def short(value, length=12):
    text = str(value)
    return text if len(text) <= length else text[:length] + "…"


# ---------------------------------------------------------------- 공통 틀


def get_client():
    """세션과 비동기 작업의 요청에 같은 상관 ID를 전달한다."""
    if "correlation_id" not in st.session_state:
        st.session_state.correlation_id = str(uuid4())
    return APIClient(correlation_id=st.session_state.correlation_id)


ERROR_HINTS = {
    "connection_error": (
        ":material/cloud_off:",
        "API 서버가 실행 중인지, API_BASE_URL이 맞는지 확인하세요.",
    ),
    "timeout": (":material/hourglass_bottom:", "잠시 후 페이지를 새로고침하세요."),
    "service_unavailable": (
        ":material/inventory_2:",
        "홈 화면의 서비스 상태에서 어떤 산출물이 필요한지 확인할 수 있습니다.",
    ),
    "not_found": (":material/search_off:", "산출물에 해당 항목이 포함됐는지 확인하세요."),
}


def show_error(error):
    icon, hint = ERROR_HINTS.get(error.code, (":material/error:", None))
    with st.container(border=True):
        st.warning(error.user_message, icon=icon)
        if hint:
            st.caption(hint)
        # 원문 오류 메시지에는 서버 경로나 비밀값이 들어 있을 수 있다.
        st.caption(f"추적 ID: `{error.correlation_id}`")


def empty_state(message, hint=None, icon=":material/inbox:"):
    st.info(message, icon=icon)
    if hint:
        st.caption(hint)


STYLE = """
<style>
.block-container { padding-top: 2.5rem; padding-bottom: 3rem; }
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
</style>
"""


def unavailable(error, preview):
    """산출물이 아직 없을 때 이 화면이 무엇을 보여줄지 안내한다."""
    with st.container(border=True):
        st.info("아직 이 화면에 표시할 자료가 없어요.", icon=":material/hourglass_empty:")
        if preview:
            st.markdown("API에 산출물이 연결되면 여기에 다음 내용이 표시됩니다.")
            st.markdown("\n".join(f"- {item}" for item in preview))
        st.caption(
            "홈 화면의 서비스 상태에서 연결 여부를 확인할 수 있어요. "
            f"추적 ID: `{error.correlation_id}`"
        )


def page(title, description=None, icon=None, preview=()):
    def decorate(render):
        @wraps(render)
        def wrapped():
            st.set_page_config(
                page_title=f"{title} · Robo-Advisor",
                page_icon=icon or ":material/finance:",
                layout="wide",
            )
            st.html(STYLE)
            st.title(title, anchor=False)
            if description:
                st.caption(description)
            try:
                with get_client() as client:
                    render(client)
            except APIError as error:
                if error.code == "service_unavailable":
                    unavailable(error, preview)
                else:
                    show_error(error)
            except (ValueError, TypeError, KeyError, AttributeError):
                st.warning(
                    "화면 자료 형식 또는 API 주소 설정을 확인하세요.", icon=":material/rule:"
                )

        return wrapped

    return decorate


def section(client, name):
    """화면 자료를 받아 평가 시각·산출물·모델 배지를 표시한다."""
    response = client.section(name)
    badges = [
        f":gray-badge[:material/schedule: 평가 시각 {fmt_time(response['as_of'])}]",
        f":gray-badge[:material/inventory_2: 산출물 {response['artifact_version'][:12]}]",
    ]
    if response.get("model_id"):
        badges.append(f":gray-badge[:material/memory: 모델 {short(response['model_id'])}]")
    st.markdown(" ".join(badges))
    return response


def chart(figure):
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False})


def series_chart(points, *, title, index="timestamp", percent=True, empty, **options):
    st.subheader(title, anchor=False)
    if not points:
        empty_state(empty)
        return None
    frame = charts.series_frame(points, index)
    chart(charts.line_chart(frame, percent=percent, **options))
    with st.expander("표로 보기"):
        st.dataframe(
            frame.style.format("{:.2%}" if percent else "{:,.4g}", na_rep="—"),
            width="stretch",
        )
    return frame


def saved_plots(client, response, *, role=None):
    plots = [item for item in response.get("plots", []) if role is None or item["role"] == role]
    for plot in plots:
        st.image(BytesIO(client.plot(response["section"], plot["id"])), caption=plot["title"])
    return bool(plots)


def source_link(label, url):
    parts = urlsplit(str(url))
    if parts.scheme in {"http", "https"} and parts.hostname and not parts.username:
        st.link_button(label, str(url), icon=":material/open_in_new:")
    else:
        st.caption("출처 URL 형식을 확인할 수 없습니다.")


# ---------------------------------------------------------------- 홈


def service_state(name, ready, reasons):
    """(배지 색, 아이콘, 상태 문구, 설명)."""
    if ready:
        return "green", ":material/check_circle:", "준비됨", None
    reason = reasons.get(name, "not_configured")
    if reason == "not_configured":
        return (
            "gray",
            ":material/radio_button_unchecked:",
            "산출물 미설정",
            ("API_* 환경변수로 산출물 경로와 신뢰 해시를 지정하면 활성화됩니다."),
        )
    if reason == "invalid_preload_configuration":
        return "orange", ":material/warning:", "설정 오류", "API_* 환경변수 형식을 확인하세요."
    return (
        "red",
        ":material/error:",
        "로드 실패",
        "산출물 경로·해시가 맞는지 API 로그를 확인하세요.",
    )


@page(
    "Robo-Advisor",
    "PPO 기반 자산배분 결과와 성과·설명·리스크, 출처가 있는 리서치를 한곳에서 확인합니다.",
    ":material/finance:",
)
def render_home(client):
    status = client.health()
    services = status.get("services", {})
    reasons = status.get("reasons", {})
    ready = sum(bool(value) for value in services.values())

    top = st.columns([1, 1, 2])
    top[0].metric("API 연결", "정상", border=True)
    top[1].metric("준비된 서비스", f"{ready} / {len(services)}", border=True)
    with top[2].container(border=True, height="stretch"):
        st.markdown("**처음이신가요?**")
        st.caption(
            "왼쪽 메뉴에서 화면을 고르세요. 산출물이 준비되지 않은 화면은 "
            "무엇이 필요한지 안내합니다. 수익률은 모두 소수가 아닌 %로 표시됩니다."
        )

    st.subheader("서비스 상태", anchor=False)
    if not services:
        empty_state("API에 등록된 서비스가 없습니다.")
    elif not ready:
        st.info(
            "아직 연결된 산출물이 없어 각 화면에는 안내 문구만 표시됩니다. "
            "API 서버에 API_* 환경변수로 산출물 경로와 신뢰 해시를 지정하면 화면이 채워집니다.",
            icon=":material/info:",
        )
    order = [name for name in SERVICES if name in services]
    order += [name for name in services if name not in SERVICES]
    for start in range(0, len(order), 3):
        for column, name in zip(st.columns(3), order[start : start + 3]):
            color, icon, label, detail = service_state(name, services[name], reasons)
            title, description = SERVICES.get(name, (name, ""))
            with column.container(border=True, height="stretch"):
                st.markdown(f"**{title}**  \n:{color}-badge[{icon} {label}]")
                if description:
                    st.caption(description)
                if detail and label != "산출물 미설정":
                    st.caption(detail)

    st.subheader("바로 가기", anchor=False)
    for start in range(0, len(PAGES), 3):
        for column, (path, label, icon, description) in zip(
            st.columns(3), PAGES[start : start + 3]
        ):
            with column.container(border=True, height="stretch"):
                try:
                    st.page_link(path, label=label, icon=icon)
                except (
                    Exception
                ):  # noqa: BLE001 - 내비게이션 밖 단독 실행(테스트)에서는 링크가 없다.
                    st.markdown(f"**{label}**")
                st.caption(description)


# ---------------------------------------------------------------- 포트폴리오


@page(
    "포트폴리오",
    "가장 최근 평가 시각의 자산 비중과 누적 수익률입니다.",
    ":material/donut_large:",
    preview=("자산별 최신 비중과 현금 비중", "누적 수익률 추이", "편입 자산 수와 최대 비중 자산"),
)
def render_portfolio(client):
    data = section(client, "portfolio")["data"]
    weights = data.get("weights")
    returns = data.get("cumulative_returns", [])

    frame = None
    if weights is not None:
        rows = weights["asset_weights"] + [{"asset": "현금", "weight": weights["cash_weight"]}]
        frame = pd.DataFrame(rows).set_index("asset")
    latest = None
    if returns:
        series = charts.series_frame(returns)
        column = "portfolio" if "portfolio" in series else series.columns[0]
        latest = series[column].dropna().iloc[-1] if series[column].notna().any() else None

    kpis = st.columns(4)
    kpis[0].metric("누적 수익률", fmt_pct(latest), border=True)
    if frame is not None:
        risky = frame.drop(index="현금")
        kpis[1].metric("현금 비중", fmt_pct(weights["cash_weight"], 1), border=True)
        kpis[2].metric("편입 자산", f"{int((risky['weight'] > 0).sum())}개", border=True)
        top_asset = risky["weight"].idxmax() if not risky.empty else "—"
        top_weight = fmt_pct(risky["weight"].max(), 1) if not risky.empty else ""
        kpis[3].metric("최대 비중", f"{top_asset} {top_weight}".strip(), border=True)
    else:
        for column, label in zip(kpis[1:], ("현금 비중", "편입 자산", "최대 비중")):
            column.metric(label, "—", border=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        series_chart(
            returns,
            title="누적 수익률",
            empty="저장된 누적 수익률 시계열이 없습니다.",
            y_title="누적 수익률",
        )
    with right:
        st.subheader("최신 비중", anchor=False)
        if frame is None:
            empty_state("저장된 포트폴리오 비중이 없습니다.")
        else:
            chart(charts.weights_chart(frame))
            st.dataframe(
                frame.reset_index(),
                hide_index=True,
                width="stretch",
                column_config={
                    "asset": st.column_config.TextColumn("자산"),
                    "weight": st.column_config.ProgressColumn(
                        "비중", format="percent", min_value=0.0, max_value=1.0
                    ),
                },
            )


# ---------------------------------------------------------------- RL 성과


@page(
    "RL 성과",
    "같은 테스트 기간·비용 조건에서 PPO와 비교 전략의 성과를 봅니다.",
    ":material/monitoring:",
    preview=(
        "PPO·MVO·동일가중·벤치마크의 12개 성과 지표",
        "전략별 누적 수익률 비교",
        "보상 함수별 학습 곡선",
    ),
)
def render_performance(client):
    data = section(client, "rl_performance")["data"]
    metrics = data.get("metrics", [])

    tabs = st.tabs(["성과 지표", "누적 수익률 비교", "학습 곡선"])
    with tabs[0]:
        if not metrics:
            empty_state("저장된 성과 지표가 없습니다.")
        else:
            table = pd.DataFrame({item["strategy"]: item["metrics"] for item in metrics}).reindex(
                METRICS
            )
            strategies = list(table.columns)
            focus = (
                st.segmented_control(
                    "기준 전략", strategies, default=strategies[0], key="focus_strategy"
                )
                or strategies[0]
            )
            kpis = st.columns(4)
            for column, name in zip(kpis, ("cumulative_return", "sharpe", "mdd", "volatility")):
                column.metric(
                    METRIC_LABELS[name], fmt_metric(name, table.at[name, focus]), border=True
                )
            styler = table.rename(index=METRIC_LABELS).style
            percent_rows = [METRIC_LABELS[name] for name in METRICS if name in PERCENT_METRICS]
            ratio_rows = [METRIC_LABELS[name] for name in METRICS if name not in PERCENT_METRICS]
            styler = styler.format("{:.2%}", subset=pd.IndexSlice[percent_rows, :], na_rep="—")
            styler = styler.format("{:.3f}", subset=pd.IndexSlice[ratio_rows, :], na_rep="—")
            st.dataframe(styler, width="stretch")
            if table.isna().any().any():
                st.caption("— 는 API에 저장된 값이 없거나 정의할 수 없는 지표입니다.")
            st.caption("MDD·VaR·CVaR·변동성은 낮을수록, 나머지 수익·비율 지표는 높을수록 좋습니다.")
    with tabs[1]:
        compare = series_chart(
            data.get("comparison", []),
            title="DRL · 벤치마크 · 동일가중 · MVO",
            empty="저장된 비교 시계열이 없습니다.",
            y_title="누적 수익률",
        )
        if compare is not None:
            st.caption("비교선은 API가 제공하는 전략만 표시합니다.")
    with tabs[2]:
        series_chart(
            data.get("learning_curve", []),
            title="에피소드 보상",
            index="step",
            percent=False,
            empty="저장된 학습 곡선이 없습니다.",
            x_title="학습 스텝",
        )


# ---------------------------------------------------------------- SHAP


@page(
    "SHAP 의사결정 설명",
    "정책이 어떤 피처를 근거로 비중을 정했는지 보여줍니다.",
    ":material/insights:",
    preview=("피처 중요도(SHAP Summary)", "개별 결정의 피처 기여도(Force)"),
)
def render_shap(client):
    response = section(client, "shap")
    data = response["data"]
    st.markdown(
        f":blue-badge[출력 {data.get('output') or '미지정'}] "
        f":gray-badge[단위 {data.get('unit', '미지정')}]"
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Summary · 피처 중요도", anchor=False)
        if not saved_plots(client, response, role="summary"):
            if data.get("summary"):
                chart(charts.importance_chart(pd.DataFrame(data["summary"])))
            else:
                empty_state("저장된 Summary 자료가 없습니다.")
    with right:
        st.subheader("Force · 개별 결정 기여도", anchor=False)
        if not saved_plots(client, response, role="force"):
            if data.get("force") and data.get("base_value") is not None:
                chart(
                    charts.force_chart(
                        data["force"],
                        data["base_value"],
                        data.get("prediction"),
                        data.get("unit"),
                    )
                )
                st.caption(":red[■] 출력을 높인 피처 · :blue[■] 출력을 낮춘 피처")
            else:
                empty_state("저장된 Force 자료가 없습니다.")
    st.caption("기여도는 API가 저장한 모델 출력 단위이며, 포트폴리오 비중 변화량이 아닙니다.")


# ---------------------------------------------------------------- 리서치


def research_result(result):
    if result.get("status") != "completed":
        st.warning(
            "근거 검증을 통과하지 못했습니다. 검증된 리서치 결과가 없습니다.",
            icon=":material/gpp_bad:",
        )
    else:
        st.subheader("리서치 결과", anchor=False)
        claims = [claim for claim in result.get("claims", []) if claim.get("citations")]
        if not claims:
            empty_state("인용이 있는 결과가 없습니다.")
        for claim in claims:
            with st.container(border=True):
                st.markdown(claim["text"])
                for citation in claim["citations"]:
                    source_link(
                        f"{citation['doc_id']} · 공개 {fmt_time(citation['published_at'])}",
                        citation["url"],
                    )
    trace = result.get("trace", [])
    with st.expander(
        f"공개 실행 로그 · {len(trace)}단계 · 재시도 {result.get('retries', 0)}회",
        expanded=result.get("status") != "completed",
    ):
        st.caption(f"Trace ID: `{result.get('trace_id', '미제공')}`")
        if trace:
            keys = ("step", "tool", "query", "source_ids", "validation", "retries", "elapsed_ms")
            st.dataframe(
                pd.DataFrame([{key: row.get(key) for key in keys} for row in trace]),
                hide_index=True,
                width="stretch",
                column_config={
                    "step": "단계",
                    "tool": "도구",
                    "query": "질의",
                    "source_ids": "출처",
                    "validation": "검증",
                    "retries": "재시도",
                    "elapsed_ms": st.column_config.NumberColumn("소요(ms)", format="%d"),
                },
            )
        else:
            st.caption("공개 실행 로그가 없습니다.")


@st.fragment(run_every="2s")
def research_progress():
    """한 번씩 상태를 조회한다. rerun·네트워크 오류가 작업을 재제출하지 않는다."""
    job_id = st.session_state.get("research_job")
    if job_id:
        with st.container(border=True):
            try:
                with get_client() as client:
                    job = client.research_job(job_id)
                status = job["status"]
                if status in {"queued", "running"}:
                    st.progress(0.25 if status == "queued" else 0.65)
                    st.info(
                        "대기 중" if status == "queued" else "리서치 실행 중",
                        icon=":material/hourglass_top:",
                    )
                    st.caption(
                        f"Job `{job_id}` · 2초마다 상태를 확인합니다. "
                        "페이지를 떠났다 와도 같은 작업을 이어서 봅니다."
                    )
                    st.button("지금 확인", key="refresh_job", icon=":material/refresh:")
                elif status == "completed":
                    st.session_state.research_result = job["result"]
                    del st.session_state.research_job
                    st.rerun()
                elif status == "failed":
                    st.session_state.research_job_failed = True
                    del st.session_state.research_job
                    st.rerun()
            except APIError as error:
                show_error(error)
            except (ValueError, TypeError, KeyError):
                st.warning("작업 상태 응답 형식을 확인하세요.")
    if st.session_state.get("research_job_failed"):
        st.warning(
            "리서치 작업이 실패했습니다. 질문을 바꾸거나 잠시 후 다시 요청하세요.",
            icon=":material/error:",
        )
    if st.session_state.get("research_result"):
        try:
            research_result(st.session_state.research_result)
        except (ValueError, TypeError, KeyError, AttributeError):
            st.warning("리서치 결과 응답 형식을 확인하세요.")
    elif not job_id and not st.session_state.get("research_job_failed"):
        empty_state(
            "질문을 제출하면 진행 상태와 인용이 있는 결과가 여기에 표시됩니다.",
            icon=":material/forum:",
        )


def _use_example():
    choice = st.session_state.get("research_example")
    if choice:
        st.session_state.research_question = choice


def _now_seoul():
    return datetime.now(timezone.utc).astimezone(SEOUL).replace(microsecond=0).isoformat()


@page(
    "출처 기반 리서치",
    "평가 시각 이전에 공개된 문서만 근거로, 출처가 검증된 리서치를 만듭니다.",
    ":material/travel_explore:",
    preview=("출처 링크가 붙은 리서치 결과", "검색·검증·재검색 실행 로그"),
)
def render_research(client):
    if "research_as_of" not in st.session_state:
        st.session_state.research_as_of = _now_seoul()
    busy = bool(st.session_state.get("research_job"))
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.pills(
            "예시 질문",
            EXAMPLE_QUESTIONS,
            key="research_example",
            on_change=_use_example,
            disabled=busy,
        )
        with st.form("research_query", border=True):
            question = st.text_area(
                "질문 또는 티커",
                key="research_question",
                placeholder="예: SPY 단기 위험 요인",
                max_chars=1000,
            )
            as_of = st.text_input(
                "평가 시각 (시간대 포함)",
                key="research_as_of",
                help="이 시각까지 공개된 문서만 근거로 씁니다. 예: 2024-03-04T15:30:00+09:00",
            )
            submitted = st.form_submit_button(
                "리서치 요청",
                type="primary",
                icon=":material/send:",
                disabled=busy,
                width="stretch",
            )
    with right, st.container(border=True):
        st.markdown("**이렇게 동작해요**")
        st.markdown(
            "1. 질문을 제출하면 작업이 접수됩니다.\n"
            "2. 문서 검색 → 근거 검증 → 필요하면 재검색을 거칩니다.\n"
            "3. 근거가 확인된 주장만 출처 링크와 함께 보여줍니다."
        )
        st.caption("같은 질문·평가 시각은 캐시된 결과를 바로 보여줍니다.")
    if submitted:
        try:
            stamp = datetime.fromisoformat(as_of.strip().replace("Z", "+00:00"))
            if stamp.tzinfo is None or stamp.utcoffset() is None or not question.strip():
                raise ValueError
        except ValueError:
            st.warning(
                "질문과 시간대가 포함된 평가 시각을 입력하세요. 예: 2024-03-04T15:30:00+09:00",
                icon=":material/edit_note:",
            )
        else:
            response = client.research(question.strip(), stamp.isoformat())
            st.session_state.pop("research_result", None)
            st.session_state.pop("research_job_failed", None)
            st.session_state.research_last_job = response.data.get("job_id")
            if response.status_code == 202:
                st.session_state.research_job = response.data["job_id"]
                st.rerun()
            else:
                st.session_state.research_result = response.data
    research_progress()
    meta = []
    if st.session_state.get("research_last_job"):
        meta.append(f"최근 Job ID `{st.session_state.research_last_job}`")
    if st.session_state.get("correlation_id"):
        meta.append(f"추적 ID `{st.session_state.correlation_id}`")
    if meta:
        st.caption(" · ".join(meta))


# ---------------------------------------------------------------- ANOVA

P_COLUMNS = ("p", "p_value", "pvalue", "PR(>F)", "p-unc")
ANOVA_COLUMNS = {
    "effect": "효과",
    "eta_squared": "η²",
    "partial_eta_squared": "부분 η²",
    "test": "검정",
    "violated": "가정 위반",
    "group1": "그룹 1",
    "group2": "그룹 2",
    "meandiff": "평균 차이",
    "p_adj": "보정 p",
    "reject": "차이 있음",
}


def _p_column(frame):
    return next((name for name in P_COLUMNS if name in frame.columns), None)


@page(
    "ANOVA 검정",
    "보상 함수·전략·시장 국면에 따라 성과 차이가 통계적으로 유의한지 봅니다.",
    ":material/functions:",
    preview=("효과별 F·p·η²와 유의 여부", "정규성·등분산 가정 진단", "Tukey HSD 사후검정"),
)
def render_anova(client):
    response = section(client, "anova")
    data = response["data"]
    alpha = data.get("alpha", 0.05)
    results = pd.DataFrame(data.get("results", []))
    p_name = _p_column(results) if not results.empty else None

    kpis = st.columns(3)
    metric = data.get("metric")
    kpis[0].metric("주 지표", METRIC_LABELS.get(metric, metric) or "미지정", border=True)
    kpis[1].metric("유의수준 α", f"{alpha:g}", border=True)
    if p_name:
        significant = int((pd.to_numeric(results[p_name], errors="coerce") < alpha).sum())
        kpis[2].metric("유의한 효과", f"{significant} / {len(results)}", border=True)
    else:
        kpis[2].metric("유의한 효과", "—", border=True)

    tabs = st.tabs(["효과별 F · p · η²", "가정 진단", "Tukey HSD"])
    for tab, key in zip(tabs, ("results", "diagnostics", "tukey")):
        with tab:
            rows = data.get(key)
            if not rows:
                empty_state(
                    "사후검정이 수행되지 않았거나 저장된 자료가 없습니다."
                    if key == "tukey"
                    else "저장된 검정 자료가 없습니다."
                )
                continue
            frame = pd.DataFrame(rows)
            name = _p_column(frame)
            if key == "results" and name:
                values = pd.to_numeric(frame[name], errors="coerce")
                frame.insert(
                    0,
                    "판정",
                    values.map(
                        lambda p: "—" if pd.isna(p) else ("유의" if p < alpha else "비유의")
                    ),
                )
            st.dataframe(
                frame,
                hide_index=True,
                width="stretch",
                column_config={k: v for k, v in ANOVA_COLUMNS.items() if k in frame.columns},
            )
            if key == "results" and name:
                st.caption(f"p < {alpha:g} 이면 '유의'로 표시합니다. 효과 크기(η²)도 함께 보세요.")
    saved_plots(client, response)


# ---------------------------------------------------------------- 리스크


def _gauge(title, value, limit):
    st.metric(title, "미제공" if value is None else fmt_pct(value), border=True)
    if value is not None and limit is not None:
        ratio = value / limit
        st.progress(min(1.0, max(0.0, ratio)), text=f"한도 {limit:.2%} 대비 {ratio:.0%}")
        if value > limit:
            st.error("설정 한도 초과", icon=":material/warning:")
    else:
        empty_state("저장된 위험값과 한도가 있어야 게이지를 표시합니다.")


@page(
    "리스크 모니터링",
    "꼬리 위험(VaR·CVaR)과 낙폭, Safe-Guard 발동과 리스크 태그를 모니터링합니다.",
    ":material/shield:",
    preview=(
        "VaR·CVaR 95%와 한도 대비 게이지",
        "낙폭 추이와 MDD 15% 한도선",
        "Safe-Guard 발동 기록과 출처가 있는 리스크 태그",
    ),
)
def render_risk(client):
    data = section(client, "risk_monitor")["data"]
    columns = st.columns(2)
    for column, key, title in zip(columns, ("var", "cvar"), ("VaR 95%", "CVaR 95%")):
        with column:
            _gauge(title, data.get(f"{key}_95"), data.get(f"{key}_limit"))

    _drawdown(data)

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Safe-Guard 알림", anchor=False)
        events = data.get("safeguard_events", [])
        for event in events:
            with st.container(border=True):
                st.markdown(f":red-badge[:material/gpp_maybe: 발동] **{event['reason']}**")
                st.caption(f"{fmt_time(event['timestamp'])} · Trace `{event['trace_id']}`")
        if not events:
            empty_state("Safe-Guard가 발동한 기록이 없습니다.", icon=":material/verified_user:")
    with right:
        st.subheader("리스크 태그", anchor=False)
        tags = data.get("tags", [])
        for tag in tags:
            color = (
                "red" if tag["severity"] >= 0.7 else "orange" if tag["severity"] >= 0.4 else "gray"
            )
            with st.container(border=True):
                kind = EVENT_LABELS.get(tag["event_type"], tag["event_type"])
                st.markdown(
                    f"**{tag['asset']}** · {kind}  \n"
                    f":{color}-badge[심각도 {tag['severity']:.2f}] "
                    f":gray-badge[신뢰도 {tag['confidence']:.2f}]"
                )
                st.caption(
                    f"공개 {fmt_time(tag['published_at'])} · 가용 {fmt_time(tag['available_at'])}"
                    f" · Trace `{tag['trace_id']}`"
                )
                source_link(f"{tag['asset']} 출처", tag["source_url"])
        if not tags:
            empty_state("저장된 리스크 태그가 없습니다.")


def _drawdown(data):
    st.subheader("낙폭 추이 (MDD 모니터링)", anchor=False)
    points = data.get("drawdown", [])
    if not points:
        empty_state("저장된 낙폭 시계열이 없습니다.")
        return
    limit = data.get("mdd_limit")
    frame = charts.series_frame(points)
    chart(charts.drawdown_chart(frame, limit))
    if limit is not None:
        st.caption(f"점선은 Safe-Guard MDD 한도 {limit:.1%}입니다.")
    with st.expander("표로 보기"):
        st.dataframe(frame.style.format("{:.2%}", na_rep="—"), width="stretch")


# ---------------------------------------------------------------- 사이드바


def sidebar():
    """내비게이션 아래에 API 연결 상태와 면책 문구를 둔다."""
    with st.sidebar:
        try:
            with get_client() as client:
                services = client.health().get("services", {})
            ready = sum(bool(value) for value in services.values())
            color = "green" if services and ready == len(services) else "orange"
            st.markdown(
                f":{color}-badge[:material/cloud_done: API 연결됨 · 서비스 {ready}/{len(services)}]"
            )
        except (APIError, ValueError, TypeError, AttributeError):
            st.markdown(":red-badge[:material/cloud_off: API 연결 안 됨]")
        st.caption(
            "본 화면은 연구·교육 목적의 결과이며 투자 권유가 아닙니다. "
            "과거 성과는 미래 수익을 보장하지 않습니다."
        )
