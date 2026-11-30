"""Streamlit 진입점. 저장소 루트에서 streamlit run dashboard/app.py로 실행한다.

로그인하지 않으면 로그인 화면만, 투자 성향을 진단하지 않았으면 진단 화면을 먼저 보여준다.
"""

import streamlit as st

from dashboard import account, session, ui

st.set_page_config(
    page_title="Robo-Advisor",
    page_icon=":material/finance:",
    layout="wide",
    initial_sidebar_state="collapsed",
)
session.flush_cookie()
user = session.current_user(ui.get_client)


def view(name, title, icon, url, visibility="visible"):
    return st.Page(f"views/{name}.py", title=title, icon=icon, url_path=url, visibility=visibility)


if user is None:
    st.navigation(
        [st.Page(account.render_auth, title="로그인", url_path="login", default=True)],
        position="hidden",
    ).run()
elif st.session_state.get("onboarding_done") or (
    user.get("profile") is None and not st.session_state.get("skip_onboarding")
):
    st.navigation(
        [
            st.Page(
                account.render_onboarding, title="투자 성향 진단", url_path="welcome", default=True
            )
        ],
        position="hidden",
    ).run()
else:
    st.logo(account.LOGO, size="large")
    pages = {
        "": [view("0_home", "홈", ":material/home:", "home")],
        "투자": [
            view("1_portfolio", "포트폴리오", ":material/donut_large:", "portfolio"),
            view("2_rl_performance", "성과 분석", ":material/monitoring:", "performance"),
        ],
        "분석": [
            view("3_shap", "의사결정 설명", ":material/insights:", "explain"),
            view("5_anova", "통계 검정", ":material/functions:", "anova"),
        ],
        "리스크·리서치": [
            view("6_risk_monitor", "리스크 모니터링", ":material/shield:", "risk"),
            view("4_research", "출처 기반 리서치", ":material/travel_explore:", "research"),
        ],
    }
    # 내 정보는 메뉴 대신 오른쪽 위 계정 메뉴에서 들어간다.
    pages[""].append(view("7_account", "내 정보", ":material/person:", "account", "hidden"))
    navigation = st.navigation(pages, position="top")
    with st.container(horizontal=True, horizontal_alignment="right"):
        account.user_menu(user)
    navigation.run()
    st.caption(
        "본 서비스는 연구·교육 목적의 모델 결과이며 투자 권유가 아닙니다. "
        "과거 성과는 미래 수익을 보장하지 않습니다."
    )
