"""HTTP 화면 자료만 사용하는 공통 컴포넌트와 데이터 화면(포트폴리오·성과·설명·통계·리스크·리서치)."""

from __future__ import annotations

from datetime import date, datetime, time, timezone
from functools import wraps
from io import BytesIO
from urllib.parse import urlsplit
from uuid import uuid4
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from dashboard import charts, session, theme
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
STRATEGIES = {"ppo": "PPO", "mvo": "MVO", "equal_weight": "동일가중", "benchmark": "벤치마크"}

# 홈 화면 시스템 상태. 서비스 이름 → (표시 이름, 설명)
SERVICES = {
    "accounts": ("계정", "회원가입·로그인과 투자 성향 저장"),
    "dashboard": ("화면 자료", "포트폴리오·성과·SHAP·ANOVA·리스크 화면의 사전 계산 자료"),
    "optimizer": ("자산배분 추론", "평가 시각을 지정한 PPO 포트폴리오 비중"),
    "explainer": ("의사결정 설명", "자산별 SHAP 기여도 조회"),
    "backtests": ("백테스트", "전략·윈도우별 성과 지표 조회"),
    "research": ("출처 기반 리서치", "근거가 검증된 리서치 생성"),
}
# 홈 바로 가기: (경로, 이름, 아이콘, 설명)
ACTIONS = (
    (
        "views/1_portfolio.py",
        "자산배분 받기",
        ":material/donut_large:",
        "평가 시각을 정해 PPO 비중을 받아요",
    ),
    (
        "views/3_shap.py",
        "결정 이유 보기",
        ":material/insights:",
        "어떤 피처가 비중을 움직였는지 확인해요",
    ),
    (
        "views/2_rl_performance.py",
        "백테스트 조회",
        ":material/monitoring:",
        "전략별 12개 성과 지표를 비교해요",
    ),
    (
        "views/4_research.py",
        "리서치 요청",
        ":material/travel_explore:",
        "출처가 검증된 리서치를 받아요",
    ),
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


def now_seoul():
    return datetime.now(timezone.utc).astimezone(SEOUL).replace(second=0, microsecond=0)


# ---------------------------------------------------------------- 공통 틀


def get_client():
    """세션 토큰과 상관 ID를 모든 요청에 붙인다."""
    if "correlation_id" not in st.session_state:
        st.session_state.correlation_id = str(uuid4())
    return APIClient(correlation_id=st.session_state.correlation_id, token=session.token())


ERROR_HINTS = {
    "connection_error": (
        ":material/cloud_off:",
        "잠시 후 다시 시도해 주세요. 계속되면 관리자에게 알려 주세요.",
    ),
    "timeout": (":material/hourglass_bottom:", "잠시 후 페이지를 새로고침해 주세요."),
    "not_found": (":material/search_off:", "입력한 값에 해당하는 결과가 산출물에 없어요."),
    "validation_error": (":material/edit_note:", "입력값을 다시 확인해 주세요."),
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


def unavailable(error, preview):
    """산출물이 아직 없을 때 이 화면이 무엇을 보여줄지 안내한다."""
    with st.container(border=True):
        st.info("아직 이 화면에 표시할 자료가 없어요.", icon=":material/hourglass_empty:")
        if preview:
            st.markdown("모델 산출물이 연결되면 여기에서 다음 내용을 볼 수 있어요.")
            st.markdown("\n".join(f"- {item}" for item in preview))
        st.caption(f"추적 ID: `{error.correlation_id}`")


def inject_style():
    st.html(theme.CSS)


def header(title, description=None, eyebrow=None):
    if eyebrow:
        st.markdown(f'<div class="ra-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title, anchor=False)
    if description:
        st.markdown(f'<p class="ra-sub">{description}</p>', unsafe_allow_html=True)


def page(title, description=None, icon=None, preview=(), eyebrow=None, show_title=True):
    def decorate(render):
        @wraps(render)
        def wrapped():
            st.set_page_config(
                page_title=f"{title} · Robo-Advisor",
                page_icon=icon or ":material/finance:",
                layout="wide",
            )
            inject_style()
            if show_title:
                header(title, description, eyebrow)
            try:
                with get_client() as client:
                    render(client)
            except APIError as error:
                if error.code == "service_unavailable":
                    unavailable(error, preview)
                else:
                    show_error(error)
            except (ValueError, TypeError, KeyError, AttributeError):
                st.warning("화면 자료 형식을 확인할 수 없어요.", icon=":material/rule:")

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


def try_section(client, name):
    """홈 요약처럼 일부 자료만 있어도 되는 곳에서 쓴다."""
    try:
        return client.section(name)
    except APIError:
        return None


def chart(figure, key=None):
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False}, key=key)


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


def as_of_inputs(key, *, label="평가 시각", default=None):
    """서울 시간 날짜·시각 입력을 시간대가 있는 ISO 문자열로 바꾼다."""
    default = default or now_seoul()
    columns = st.columns(2)
    day = columns[0].date_input(
        f"{label} (날짜)",
        value=default.date(),
        min_value=date(2015, 1, 1),
        max_value=default.date(),
        key=f"{key}_date",
        format="YYYY-MM-DD",
    )
    clock = columns[1].time_input(
        f"{label} (시각, KST)", value=default.time(), key=f"{key}_time", step=900
    )
    return datetime.combine(day, clock or time(15, 30), tzinfo=SEOUL).isoformat()


def weights_table(frame):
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


def weights_frame(weights):
    rows = weights["asset_weights"] + [{"asset": "현금", "weight": weights["cash_weight"]}]
    return pd.DataFrame(rows).set_index("asset")


def risk_notice(user):
    """투자 성향과 서비스 위험 수준(MDD 15% 한도)을 비교해 안내한다. 투자 권유가 아니다."""
    profile = (user or {}).get("profile")
    if not profile:
        return
    if profile["risk_type"] in {"안정형", "안정추구형"}:
        st.warning(
            f"회원님의 투자 성향은 **{profile['risk_type']}**이에요. 이 포트폴리오는 최대 15%까지의 "
            "낙폭을 허용하므로 성향보다 위험이 높을 수 있어요. 참고용으로만 확인해 주세요.",
            icon=":material/shield_person:",
        )
    else:
        st.caption(
            f":material/shield_person: 투자 성향 {profile['risk_type']} · "
            "이 포트폴리오는 Safe-Guard로 최대 낙폭 15%를 관리해요."
        )


# ---------------------------------------------------------------- 홈


def service_state(name, ready, reasons):
    """(배지 색, 아이콘, 상태 문구)."""
    if ready:
        return "green", ":material/check_circle:", "정상"
    reason = reasons.get(name, "not_configured")
    if reason == "not_configured":
        return "gray", ":material/radio_button_unchecked:", "준비 중"
    if reason == "invalid_preload_configuration":
        return "orange", ":material/warning:", "설정 오류"
    return "red", ":material/error:", "점검 필요"


def greeting(user):
    hour = now_seoul().hour
    word = (
        "안녕하세요"
        if hour < 5
        else "좋은 아침이에요" if hour < 12 else "좋은 오후예요" if hour < 18 else "좋은 저녁이에요"
    )
    name = (user or {}).get("name")
    return f"{name}님, {word}" if name else word


@page("홈", icon=":material/home:", show_title=False)
def render_home(client):
    user = st.session_state.get("auth_user")
    profile = (user or {}).get("profile")
    header(greeting(user), "오늘의 포트폴리오와 위험 지표를 한눈에 확인하세요.", eyebrow="홈")
    if profile:
        st.markdown(
            f":blue-badge[:material/shield_person: {profile['risk_type']}] "
            f":gray-badge[진단 {fmt_time(profile['updated_at'])[:10]}]"
        )
    elif user is not None:
        with st.container(border=True):
            left, right = st.columns([4, 1], vertical_alignment="center")
            left.markdown("**투자 성향 진단을 아직 하지 않았어요**")
            left.caption("5개 질문으로 성향을 확인하면 화면마다 위험 수준을 함께 안내해 드려요.")
            if right.button("진단하기", type="primary", width="stretch"):
                st.session_state.pop("skip_onboarding", None)
                st.rerun()

    portfolio = try_section(client, "portfolio")
    risk = try_section(client, "risk_monitor")
    data = (portfolio or {}).get("data", {})
    risk_data = (risk or {}).get("data", {})
    latest = None
    if data.get("cumulative_returns"):
        series = charts.series_frame(data["cumulative_returns"])
        column = "portfolio" if "portfolio" in series else series.columns[0]
        values = series[column].dropna()
        latest = values.iloc[-1] if not values.empty else None
    weights = data.get("weights")
    kpis = st.columns(4)
    kpis[0].metric("누적 수익률", fmt_pct(latest), border=True)
    kpis[1].metric("현금 비중", fmt_pct(weights["cash_weight"], 1) if weights else "—", border=True)
    kpis[2].metric("VaR 95%", fmt_pct(risk_data.get("var_95")), border=True)
    kpis[3].metric(
        "Safe-Guard 발동",
        f"{len(risk_data.get('safeguard_events', []))}회" if risk else "—",
        border=True,
    )
    if portfolio is None:
        st.caption("모델 산출물이 연결되면 요약 지표가 채워져요.")
    else:
        st.caption(f"기준 시각 {fmt_time(portfolio['as_of'])}")

    st.subheader("무엇을 할까요?", anchor=False)
    for start in range(0, len(ACTIONS), 2):
        for column, (path, label, icon, description) in zip(
            st.columns(2), ACTIONS[start : start + 2]
        ):
            with column.container(border=True, height="stretch"):
                try:
                    st.page_link(path, label=label, icon=icon)
                except Exception:  # noqa: BLE001 - 내비게이션 밖 단독 실행(테스트)
                    st.markdown(f"**{label}**")
                st.caption(description)

    status = client.health()
    services = status.get("services", {})
    reasons = status.get("reasons", {})
    ready = sum(bool(value) for value in services.values())
    with st.expander(f"시스템 상태 · {ready}/{len(services)} 정상", icon=":material/dns:"):
        if not services:
            empty_state("API에 등록된 서비스가 없습니다.")
        order = [name for name in SERVICES if name in services]
        order += [name for name in services if name not in SERVICES]
        for name in order:
            color, icon, label = service_state(name, services[name], reasons)
            title, description = SERVICES.get(name, (name, ""))
            left, right = st.columns([3, 1])
            left.markdown(f"**{title}**  \n:gray[{description}]")
            right.markdown(f":{color}-badge[{icon} {label}]")


# ---------------------------------------------------------------- 포트폴리오


def optimize_form(client):
    with st.form("optimize_form", border=True):
        st.markdown("**평가 시각을 정해 PPO 정책의 목표 비중을 받아요**")
        st.caption("지정한 시각까지 공개된 관측만 사용해요. 미래 정보는 쓰지 않아요.")
        as_of = as_of_inputs("optimize")
        submitted = st.form_submit_button(
            "자산배분 받기", type="primary", icon=":material/play_arrow:"
        )
    if submitted:
        with st.spinner("포트폴리오를 계산하고 있어요…"):
            st.session_state.optimize_result = client.optimize(as_of)
    result = st.session_state.get("optimize_result")
    if result:
        frame = weights_frame(result["weights"])
        st.markdown(
            f":green-badge[:material/check: 완료] "
            f":gray-badge[평가 시각 {fmt_time(result['as_of'])}] "
            f":gray-badge[모델 {short(result['model_id'])}]"
        )
        left, right = st.columns([3, 2], gap="large")
        with left:
            chart(charts.weights_chart(frame), key="optimize_weights")
        with right:
            weights_table(frame)


@page(
    "포트폴리오",
    "가장 최근 평가 시각의 자산 비중과 누적 수익률, 원하는 시각의 자산배분을 확인해요.",
    ":material/donut_large:",
    preview=("자산별 최신 비중과 현금 비중", "누적 수익률 추이", "원하는 평가 시각의 자산배분"),
    eyebrow="투자",
)
def render_portfolio(client):
    risk_notice(st.session_state.get("auth_user"))
    latest_tab, simulate_tab = st.tabs(["최신 포트폴리오", "자산배분 받기"])
    with simulate_tab:
        try:
            optimize_form(client)
        except APIError as error:
            if error.code == "service_unavailable":
                empty_state(
                    "자산배분 모델이 아직 연결되지 않았어요.",
                    "모델 체크포인트가 연결되면 바로 사용할 수 있어요.",
                    icon=":material/hourglass_empty:",
                )
            else:
                show_error(error)
    with latest_tab:
        data = section(client, "portfolio")["data"]
        weights = data.get("weights")
        returns = data.get("cumulative_returns", [])
        frame = weights_frame(weights) if weights is not None else None
        latest = None
        if returns:
            series = charts.series_frame(returns)
            column = "portfolio" if "portfolio" in series else series.columns[0]
            values = series[column].dropna()
            latest = values.iloc[-1] if not values.empty else None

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
                weights_table(frame)


# ---------------------------------------------------------------- 성과


def backtest_form(client):
    with st.form("backtest_form", border=True):
        st.markdown("**전략과 테스트 윈도우를 골라 성과 지표를 비교해요**")
        left, right = st.columns([3, 1])
        chosen = left.multiselect(
            "전략",
            list(STRATEGIES),
            default=list(STRATEGIES),
            format_func=STRATEGIES.get,
        )
        window = right.text_input("테스트 윈도우", value="2024", help="예: 2024, W1, W2")
        submitted = st.form_submit_button("조회", type="primary", icon=":material/search:")
    if submitted:
        if not chosen or not window.strip():
            st.warning("전략과 윈도우를 하나 이상 입력해 주세요.", icon=":material/edit_note:")
        else:
            results, missing = {}, []
            with st.spinner("백테스트 결과를 불러오고 있어요…"):
                for strategy in chosen:
                    try:
                        results[strategy] = client.backtest(strategy, window.strip())
                    except APIError as error:
                        if error.code != "not_found":
                            raise
                        missing.append(STRATEGIES[strategy])
            st.session_state.backtest_result = (window.strip(), results, missing)
    stored = st.session_state.get("backtest_result")
    if stored:
        window, results, missing = stored
        if missing:
            st.caption(f"윈도우 {window}에 결과가 없는 전략: {', '.join(missing)}")
        if results:
            table = pd.DataFrame(
                {STRATEGIES[key]: value["metrics"] for key, value in results.items()}
            ).reindex(METRICS)
            first = next(iter(results.values()))
            st.markdown(
                f":gray-badge[기간 {fmt_time(first['start'])[:10]} ~ {fmt_time(first['end'])[:10]}]"
            )
            metrics_table(table)
        elif not missing:
            empty_state("조회 결과가 없어요.")


def metrics_table(table):
    styler = table.rename(index=METRIC_LABELS).style
    percent_rows = [METRIC_LABELS[name] for name in METRICS if name in PERCENT_METRICS]
    ratio_rows = [METRIC_LABELS[name] for name in METRICS if name not in PERCENT_METRICS]
    styler = styler.format("{:.2%}", subset=pd.IndexSlice[percent_rows, :], na_rep="—")
    styler = styler.format("{:.3f}", subset=pd.IndexSlice[ratio_rows, :], na_rep="—")
    st.dataframe(styler, width="stretch")
    if table.isna().any().any():
        st.caption("— 는 저장된 값이 없거나 정의할 수 없는 지표예요.")


@page(
    "성과 분석",
    "같은 테스트 기간·비용 조건에서 PPO와 비교 전략의 성과를 비교해요.",
    ":material/monitoring:",
    preview=(
        "PPO·MVO·동일가중·벤치마크의 12개 성과 지표",
        "전략별 누적 수익률 비교",
        "보상 함수별 학습 곡선",
    ),
    eyebrow="투자",
)
def render_performance(client):
    data = section(client, "rl_performance")["data"]
    metrics = data.get("metrics", [])
    tabs = st.tabs(["성과 지표", "누적 수익률 비교", "학습 곡선", "백테스트 조회"])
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
            metrics_table(table)
            st.caption("MDD·VaR·CVaR·변동성은 낮을수록, 나머지 지표는 높을수록 좋아요.")
    with tabs[1]:
        compare = series_chart(
            data.get("comparison", []),
            title="DRL · 벤치마크 · 동일가중 · MVO",
            empty="저장된 비교 시계열이 없습니다.",
            y_title="누적 수익률",
        )
        if compare is not None:
            st.caption("비교선은 API가 제공하는 전략만 표시해요.")
    with tabs[2]:
        series_chart(
            data.get("learning_curve", []),
            title="에피소드 보상",
            index="step",
            percent=False,
            empty="저장된 학습 곡선이 없습니다.",
            x_title="학습 스텝",
        )
    with tabs[3]:
        try:
            backtest_form(client)
        except APIError as error:
            if error.code == "service_unavailable":
                empty_state(
                    "백테스트 결과가 아직 연결되지 않았어요.",
                    icon=":material/hourglass_empty:",
                )
            else:
                show_error(error)


# ---------------------------------------------------------------- SHAP


def explain_form(client, assets):
    with st.form("explain_form", border=True):
        st.markdown("**자산과 평가 시각을 정해 비중 결정의 이유를 확인해요**")
        left, right = st.columns([1, 1])
        options = [*assets, "CASH"] if assets else ["SPY", "CASH"]
        asset = left.selectbox("설명할 자산", options, help="CASH는 현금 비중 결정이에요.")
        top_k = right.slider("표시할 피처 수", 5, 30, 10)
        as_of = as_of_inputs("explain")
        submitted = st.form_submit_button("설명 보기", type="primary", icon=":material/insights:")
    if submitted:
        with st.spinner("기여도를 불러오고 있어요…"):
            st.session_state.explain_result = client.explain(asset, as_of, top_k)
    result = st.session_state.get("explain_result")
    if result:
        st.markdown(
            f":blue-badge[출력 {result['output']}] "
            f":gray-badge[시각 {fmt_time(result['timestamp'])}] "
            f":gray-badge[단위 {result['unit']}]"
        )
        left, right = st.columns([3, 2], gap="large")
        with left:
            chart(
                charts.force_chart(
                    result["contributions"],
                    result["base_value"],
                    result["prediction"],
                    result["unit"],
                ),
                key="explain_force",
            )
            st.caption(":red[■] 출력을 높인 피처 · :blue[■] 출력을 낮춘 피처")
        with right:
            groups = pd.DataFrame(
                sorted(result["group_contributions"].items(), key=lambda item: -abs(item[1])),
                columns=["group", "contribution"],
            )
            st.markdown("**피처 그룹별 기여**")
            st.dataframe(
                groups,
                hide_index=True,
                width="stretch",
                column_config={
                    "group": "그룹",
                    "contribution": st.column_config.NumberColumn("기여도", format="%.4f"),
                },
            )


@page(
    "의사결정 설명",
    "정책이 어떤 피처를 근거로 비중을 정했는지 SHAP으로 설명해요.",
    ":material/insights:",
    preview=("피처 중요도(SHAP Summary)", "개별 결정의 피처 기여도(Force)"),
    eyebrow="분석",
)
def render_shap(client):
    saved_tab, ask_tab = st.tabs(["저장된 설명", "결정 설명 요청"])
    with ask_tab:
        portfolio = try_section(client, "portfolio")
        weights = ((portfolio or {}).get("data") or {}).get("weights")
        assets = [item["asset"] for item in weights["asset_weights"]] if weights else []
        try:
            explain_form(client, assets)
        except APIError as error:
            if error.code == "service_unavailable":
                empty_state(
                    "설명 모델이 아직 연결되지 않았어요.", icon=":material/hourglass_empty:"
                )
            else:
                show_error(error)
    with saved_tab:
        response = section(client, "shap")
        data = response["data"]
        st.markdown(
            f":blue-badge[출력 {data.get('output') or '미지정'}] "
            f":gray-badge[단위 {data.get('unit', '미지정')}]"
        )
        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("피처 중요도", anchor=False)
            if not saved_plots(client, response, role="summary"):
                if data.get("summary"):
                    chart(charts.importance_chart(pd.DataFrame(data["summary"])))
                else:
                    empty_state("저장된 Summary 자료가 없습니다.")
        with right:
            st.subheader("개별 결정 기여도", anchor=False)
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
        st.caption("기여도는 모델 출력 단위이며 포트폴리오 비중 변화량이 아니에요.")


# ---------------------------------------------------------------- 리서치


def research_result(result):
    if result.get("status") != "completed":
        st.warning(
            "근거 검증을 통과하지 못했어요. 검증된 리서치 결과가 없습니다.",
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
                        f"Job `{job_id}` · 2초마다 상태를 확인해요. "
                        "다른 화면에 다녀와도 같은 작업을 이어서 볼 수 있어요."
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
            "리서치 작업이 실패했어요. 질문을 바꾸거나 잠시 후 다시 요청해 주세요.",
            icon=":material/error:",
        )
    if st.session_state.get("research_result"):
        try:
            research_result(st.session_state.research_result)
        except (ValueError, TypeError, KeyError, AttributeError):
            st.warning("리서치 결과 응답 형식을 확인하세요.")
    elif not job_id and not st.session_state.get("research_job_failed"):
        empty_state(
            "질문을 보내면 진행 상태와 출처가 붙은 결과가 여기에 표시돼요.",
            icon=":material/forum:",
        )


def _use_example():
    choice = st.session_state.get("research_example")
    if choice:
        st.session_state.research_question = choice


@page(
    "출처 기반 리서치",
    "평가 시각 이전에 공개된 문서만 근거로, 출처가 검증된 리서치를 만들어요.",
    ":material/travel_explore:",
    preview=("출처 링크가 붙은 리서치 결과", "검색·검증·재검색 실행 로그"),
    eyebrow="리스크·리서치",
)
def render_research(client):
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
            as_of = as_of_inputs("research", label="기준 시각")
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
            "1. 질문을 보내면 작업이 접수돼요.\n"
            "2. 문서 검색 → 근거 검증 → 필요하면 재검색을 거쳐요.\n"
            "3. 근거가 확인된 내용만 출처 링크와 함께 보여드려요."
        )
        st.caption("같은 질문·기준 시각은 저장된 결과를 바로 보여드려요.")
    if submitted:
        if not question.strip():
            st.warning("질문을 입력해 주세요.", icon=":material/edit_note:")
        else:
            response = client.research(question.strip(), as_of)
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
    "통계 검정",
    "보상 함수·전략·시장 국면에 따라 성과 차이가 통계적으로 유의한지 확인해요.",
    ":material/functions:",
    preview=("효과별 F·p·η²와 유의 여부", "정규성·등분산 가정 진단", "Tukey HSD 사후검정"),
    eyebrow="분석",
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
                st.caption(f"p < {alpha:g}이면 '유의'로 표시해요. 효과 크기(η²)도 함께 보세요.")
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
    "꼬리 위험(VaR·CVaR)과 낙폭, Safe-Guard 발동과 리스크 태그를 모니터링해요.",
    ":material/shield:",
    preview=(
        "VaR·CVaR 95%와 한도 대비 게이지",
        "낙폭 추이와 MDD 15% 한도선",
        "Safe-Guard 발동 기록과 출처가 있는 리스크 태그",
    ),
    eyebrow="리스크·리서치",
)
def render_risk(client):
    risk_notice(st.session_state.get("auth_user"))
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
            severity = tag["severity"]
            color = "red" if severity >= 0.7 else "orange" if severity >= 0.4 else "gray"
            kind = EVENT_LABELS.get(tag["event_type"], tag["event_type"])
            with st.container(border=True):
                st.markdown(
                    f"**{tag['asset']}** · {kind}  \n"
                    f":{color}-badge[심각도 {severity:.2f}] "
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
        st.caption(f"점선은 Safe-Guard MDD 한도 {limit:.1%}예요.")
    with st.expander("표로 보기"):
        st.dataframe(frame.style.format("{:.2%}", na_rep="—"), width="stretch")
