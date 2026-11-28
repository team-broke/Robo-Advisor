"""홈: 먼저 질문하고, 지금 비중을 바꿔야 하는지와 그 이유를 한 화면에서 보여준다.

데스크톱은 왼쪽에 포트폴리오·조정안, 오른쪽에 가이드 질문을 둔다.
모바일은 질문이 먼저 오고 그 아래 결과 카드가 이어진다(theme.CSS).
"""

from __future__ import annotations

from html import escape

import streamlit as st

from dashboard import advisor, charts, ui
from dashboard.api_client import APIError

SKIP, FREE = "__skip__", "__free__"
ENGINE = "PPO 자산배분 엔진"


# ---------------------------------------------------------------- 상태


def answers():
    """가이드 답변. 내 정보의 투자 성향 진단 답이 있으면 같은 질문을 다시 묻지 않는다."""
    if "guide" not in st.session_state:
        profile = (st.session_state.get("auth_user") or {}).get("profile")
        st.session_state.guide = advisor.from_profile(profile)
    return st.session_state.guide


def record(key, value, note=None):
    answers()[key] = value
    st.session_state.guide_last = key
    if note:
        st.session_state.setdefault("guide_notes", {})[key] = note
    if (key, value) in {("compare", "compare"), ("drift", "look")}:
        st.session_state.show_compare = True
        st.session_state.pop("decision", None)
    if (key, value) == ("compare", "keep"):
        st.session_state.decision = "keep"


def _choose(question_key):
    value = st.session_state.get(f"guide_{question_key}")
    if value:
        record(question_key, value)


def _free_text(question_key):
    text = (st.session_state.get(f"guide_free_{question_key}") or "").strip()
    if text:
        record(question_key, FREE, text[:200])


def _undo(question_key):
    answers().pop(question_key, None)
    st.session_state.pop(f"guide_{question_key}", None)
    st.session_state.pop("guide_last", None)


def load(client):
    """현재 비중(최근 리밸런싱)과 엔진 제안 비중을 읽는다. 없으면 None."""
    current = proposal = basis = None
    try:
        portfolio = client.section("portfolio")
        weights = portfolio["data"].get("weights")
        if weights:
            current, basis = advisor.weights_dict(weights), portfolio["as_of"]
    except APIError:
        pass
    try:
        result = client.optimize(ui.now_seoul().isoformat())
        proposal = advisor.weights_dict(result["weights"])
        basis = result["as_of"]
    except APIError:
        pass
    return current, proposal, basis


# ---------------------------------------------------------------- 표


def rows_html(rows, *, focus=None, current_only=False):
    head = "<tr><th>자산</th><th>현재</th>" + ("" if current_only else "<th>제안</th><th>변화</th>")
    body = []
    for row in rows:
        name = escape(advisor.display_name(row.asset))
        ticker = "" if row.asset == advisor.CASH else f'<span class="ra-ticker">{row.asset}</span>'
        cells = f"<td>{name}{ticker}</td><td>{row.current:.1%}</td>"
        if not current_only:
            change = row.change
            css = "ra-flat" if abs(change) < 0.0005 else "ra-up" if change > 0 else "ra-down"
            cells += f'<td>{row.proposed:.1%}</td><td class="{css}">{advisor.pp(change)}</td>'
        body.append(f'<tr class="{"focus" if row.asset == focus else ""}">{cells}</tr>')
    return f'<table class="ra-rows">{head}</tr>{"".join(body)}</table>'


def bullet_html(lines):
    return '<ul class="ra-list">' + "".join(f"<li>{escape(line)}</li>" for line in lines) + "</ul>"


# ---------------------------------------------------------------- 왼쪽: 판단과 조정안


def basis_line(basis):
    tags = ["데모"] if ui.demo_mode() else []
    if basis:
        tags.append(f"기준일 {ui.fmt_time(basis)[:10]}")
    tags.append(f"근거 {ENGINE}")
    st.markdown(ui.basis_html(tags), unsafe_allow_html=True)


def no_data():
    st.markdown(
        '<div class="ra-verdict">지금 비중을 판단할 데이터를 준비하고 있어요'
        "<small>자산배분 엔진의 결과가 연결되면, 바꿔야 할지와 그 이유를 여기에서 알려드려요.</small>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="ra-muted">그동안 예시 데이터로 전체 흐름을 먼저 살펴볼 수 있어요. '
        "예시 화면에는 모두 ‘데모’ 표시가 붙어요.</p>",
        unsafe_allow_html=True,
    )
    if st.button("데모로 둘러보기", type="primary"):
        st.session_state.demo = True
        st.rerun()


def current_only(current, basis):
    rows = advisor.compare(current, current)
    st.markdown(
        '<div class="ra-verdict">현재 비중을 보여드릴게요'
        "<small>조정안은 데이터 준비 중이에요. 엔진 결과가 연결되면 비교해 드릴게요.</small></div>",
        unsafe_allow_html=True,
    )
    basis_line(basis)
    ordered = sorted(rows, key=lambda row: -row.current)
    with st.container(border=True):
        st.markdown(rows_html(ordered, current_only=True), unsafe_allow_html=True)


def verdict_block(rows):
    kind, largest, moved = advisor.verdict(rows)
    if kind == "keep":
        st.markdown(
            '<div class="ra-verdict">지금 비중을 유지해도 괜찮아요'
            "<small>엔진 제안과 비교해 모든 자산이 3%p 안에서만 달라져요.</small></div>",
            unsafe_allow_html=True,
        )
    else:
        top = rows[0]
        st.markdown(
            '<div class="ra-verdict">비중을 조금 조정하는 걸 제안해요'
            f"<small>{moved}개 자산이 3%p 이상 달라지고, 가장 큰 변화는 "
            f"{escape(advisor.display_name(top.asset))} {advisor.pp(top.change)}예요.</small></div>",
            unsafe_allow_html=True,
        )
    return kind


def comparison_card(rows, focus):
    with st.container(border=True, key="compare_card"):
        st.markdown("**현재 비중 → 제안 비중**")
        ui.chart(charts.comparison_chart(rows, advisor.display_name), key="compare_chart")
        st.markdown(rows_html(rows, focus=focus), unsafe_allow_html=True)
        st.write("")
        why, cost = st.columns(2, gap="large")
        with why:
            st.markdown("**왜 바꾸나요**")
            st.markdown(bullet_html(advisor.reasons(rows)), unsafe_allow_html=True)
        with cost:
            st.markdown("**바꾸면 감수할 점**")
            st.markdown(bullet_html(advisor.tradeoffs(rows, answers())), unsafe_allow_html=True)
        st.markdown(
            '<p class="ra-basis">비중은 시장 데이터로 계산한 엔진 결과예요. 가이드 답변은 비중 계산에 '
            "반영되지 않고, 감수할 점을 설명하는 데만 쓰였어요. 이 화면은 매매를 실행하지 않아요.</p>",
            unsafe_allow_html=True,
        )
        left, right = st.columns([1, 1])
        if left.button("비중 유지하기", width="stretch"):
            st.session_state.decision = "keep"
            st.session_state.show_compare = False
            st.rerun()
        if right.button("비교 닫기", type="tertiary", width="stretch"):
            st.session_state.show_compare = False
            st.rerun()


def kept_card():
    with st.container(border=True):
        st.markdown("**현재 비중을 유지하기로 했어요**")
        st.markdown(
            '<p class="ra-muted">아무것도 바뀌지 않았어요. 생각이 바뀌면 언제든 다시 비교할 수 있어요.</p>',
            unsafe_allow_html=True,
        )
        if st.button("다시 비교하기", type="tertiary"):
            st.session_state.pop("decision", None)
            st.session_state.show_compare = True
            st.rerun()


def portfolio_panel(current, proposal, basis):
    if current is None and proposal is None:
        no_data()
        return None
    if proposal is None:
        current_only(current, basis)
        return None
    rows = advisor.compare(current or {}, proposal)
    kind = verdict_block(rows)
    basis_line(basis)
    showing = st.session_state.get("show_compare")
    decided = st.session_state.get("decision") == "keep"
    if not showing and not decided:
        label = "조정안 비교하기" if kind == "adjust" else "비중 유지하기"
        if st.button(label, type="primary"):
            if kind == "adjust":
                st.session_state.show_compare = True
            else:
                st.session_state.decision = "keep"
            st.rerun()
        with st.container(border=True):
            st.markdown("**현재 포트폴리오**")
            ordered = sorted(rows, key=lambda row: -row.current)
            st.markdown(rows_html(ordered[:6], current_only=True), unsafe_allow_html=True)
            if len(ordered) > 6:
                with st.expander(f"나머지 {len(ordered) - 6}개 자산"):
                    st.markdown(rows_html(ordered[6:], current_only=True), unsafe_allow_html=True)
    if decided:
        kept_card()
    if showing:
        focus = advisor.drift(rows).asset if answers().get("drift") == "look" else None
        comparison_card(rows, focus)
    return rows


# ---------------------------------------------------------------- 왜 이렇게 제안했나요?

WHY = (
    ("결정에 영향을 준 신호", "SHAP으로 어떤 지표가 비중을 움직였는지 봐요.", "shap_body"),
    ("과거 성과 비교", "같은 기간·비용에서 다른 전략과 비교한 12개 지표예요.", "performance_body"),
    ("위험 지표", "VaR·CVaR, 낙폭과 Safe-Guard 발동 기록이에요.", "risk_body"),
    ("통계적으로 의미 있는 차이인가요?", "전략·보상 간 차이를 ANOVA로 검정했어요.", "anova_body"),
)


def why_section(client):
    st.subheader("왜 이렇게 제안했나요?", anchor=False)
    st.markdown('<p class="ra-muted">필요할 때 하나씩 펼쳐 보세요.</p>', unsafe_allow_html=True)
    for title, description, body in WHY:
        with st.expander(title):
            st.caption(description)
            try:
                with ui.embedded():
                    getattr(ui, body)(client)
            except APIError:
                ui.empty_state("데이터 준비 중이에요.", icon=":material/hourglass_empty:")
    with st.expander("관련 뉴스·공시"):
        st.caption("평가 시점 이전에 공개된 문서만 인용하는 출처 기반 리서치예요.")
        if ui.demo_mode():
            st.markdown(
                '<p class="ra-muted">데모에서는 리서치를 요청할 수 없어요.</p>',
                unsafe_allow_html=True,
            )
        else:
            try:
                st.page_link("views/4_research.py", label="리서치 요청하러 가기 →")
            except Exception:  # noqa: BLE001 - 내비게이션 밖 단독 실행(테스트)
                st.caption("리서치 화면에서 요청할 수 있어요.")


# ---------------------------------------------------------------- 오른쪽: 가이드


def confirmation(key):
    value = answers().get(key)
    if value is None:
        return None
    if value == SKIP:
        return "괜찮아요, 이 질문은 건너뛸게요."
    if value == FREE:
        return "적어주신 내용은 메모로만 남겨둘게요. 비중이나 설명에는 반영되지 않아요."
    label = advisor.answer_label(key, value)
    if key == "horizon":
        return (
            f"‘{label}’ 쓸 계획이라고 하셨어요. 조정안의 ‘감수할 점’에 이 기간을 반영해 설명할게요."
        )
    if key == "loss":
        return f"‘{label}’라고 하셨어요. 하락 폭을 설명할 때 참고할게요."
    if (key, value) in {("compare", "compare"), ("drift", "look")}:
        return "왼쪽에 현재 비중과 제안 비중을 나란히 펼쳐 뒀어요."
    if (key, value) == ("compare", "keep"):
        return "좋아요, 지금 비중을 유지하는 것으로 정리했어요."
    return "알겠어요, 나중에 다시 볼 수 있어요."


QUESTION_SHORT = {
    "horizon": "쓸 시점",
    "loss": "15% 하락 시",
    "compare": "비교",
    "drift": "벗어난 자산",
}


def guide_panel(rows):
    drifted = advisor.drift(rows) if rows else None
    question = advisor.next_question(answers(), has_proposal=bool(rows), drifted=drifted)
    with st.container(border=True, key="guide"):
        st.markdown(
            '<span class="ra-guide-dot"></span><span class="ra-guide-label">가이드</span>',
            unsafe_allow_html=True,
        )
        last = st.session_state.get("guide_last")
        message = confirmation(last) if last else None
        if message:
            st.markdown(f'<p class="ra-muted">{escape(message)}</p>', unsafe_allow_html=True)
        if question is None:
            st.markdown(
                '<div class="ra-question">필요한 건 다 여쭤봤어요.</div>', unsafe_allow_html=True
            )
            st.markdown(
                '<p class="ra-muted">조정 이유가 궁금하면 왼쪽 아래 ‘왜 이렇게 제안했나요?’를 '
                "펼쳐 보세요.</p>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="ra-question">{escape(question.text)}</div>'
                f'<p class="ra-muted">{escape(question.hint)}</p>',
                unsafe_allow_html=True,
            )
            st.pills(
                question.text,
                [choice.value for choice in question.choices],
                format_func=lambda value, q=question: next(
                    c.label for c in q.choices if c.value == value
                ),
                key=f"guide_{question.key}",
                on_change=_choose,
                args=(question.key,),
                label_visibility="collapsed",
            )
            st.text_input(
                "직접 답하기",
                key=f"guide_free_{question.key}",
                placeholder="직접 적어도 돼요 (Enter)",
                on_change=_free_text,
                args=(question.key,),
                label_visibility="collapsed",
            )
            st.button(
                "건너뛰기",
                type="tertiary",
                key=f"guide_skip_{question.key}",
                on_click=record,
                args=(question.key, SKIP),
            )
        answered = [(key, value) for key, value in answers().items() if key in QUESTION_SHORT]
        if answered:
            with st.expander(f"내 답변 {len(answered)}개"):
                for key, value in answered:
                    shown = (
                        "건너뜀"
                        if value == SKIP
                        else "직접 입력" if value == FREE else advisor.answer_label(key, value)
                    )
                    left, right = st.columns([3, 1], vertical_alignment="center")
                    line = f"{QUESTION_SHORT[key]} · <b>{escape(shown)}</b>"
                    left.markdown(f'<div class="ra-answer">{line}</div>', unsafe_allow_html=True)
                    right.button(
                        "바꾸기",
                        key=f"guide_undo_{key}",
                        type="tertiary",
                        on_click=_undo,
                        args=(key,),
                    )


# ---------------------------------------------------------------- 화면


def demo_banner():
    left, right = st.columns([5, 1], vertical_alignment="center")
    left.markdown(
        '<span class="ra-tag demo">데모</span> <span class="ra-muted">예시 데이터로 보여드리는 '
        "화면이에요. 실제 모델 결과가 아니에요.</span>",
        unsafe_allow_html=True,
    )
    if right.button("데모 끄기", type="tertiary", width="stretch"):
        st.session_state.demo = False
        for key in ("show_compare", "decision"):
            st.session_state.pop(key, None)
        st.rerun()


def render_home():
    st.set_page_config(page_title="Robo-Advisor", page_icon=":material/finance:", layout="wide")
    ui.inject_style()
    if ui.demo_mode():
        demo_banner()
    with ui.get_client() as client:
        current, proposal, basis = load(client)
        left, right = st.columns([1.6, 1], gap="large")
        with left:
            rows = portfolio_panel(current, proposal, basis)
        with right:
            guide_panel(rows)
        with left:
            st.write("")
            why_section(client)
