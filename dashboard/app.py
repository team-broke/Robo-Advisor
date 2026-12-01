"""Streamlit 진입점. 저장소 루트에서 streamlit run dashboard/app.py로 실행한다.

로그인하지 않았으면 로그인 화면을, '데모 보기'를 고르면 로그인 없이 데모 홈을 보여준다.
홈이 중심이고, 분석 화면은 홈의 '왜 이렇게 제안했나요?'에서 들어가도록 메뉴에서 숨긴다.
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


def view(name, title, url, default=False):
    return st.Page(
        f"views/{name}.py",
        title=title,
        url_path=url,
        default=default,
        visibility="visible" if default else "hidden",
    )


if user is None and not ui.demo_mode():
    st.navigation(
        [st.Page(account.render_auth, title="로그인", url_path="login", default=True)],
        position="hidden",
    ).run()
else:
    pages = [
        view("0_home", "홈", "home", default=True),
        view("1_portfolio", "포트폴리오", "portfolio"),
        view("2_rl_performance", "성과 분석", "performance"),
        view("3_shap", "의사결정 설명", "explain"),
        view("5_anova", "통계 검정", "anova"),
        view("6_risk_monitor", "리스크 모니터링", "risk"),
        view("4_research", "출처 기반 리서치", "research"),
        view("7_account", "내 정보", "account"),
    ]
    navigation = st.navigation(pages, position="hidden")
    account.top_bar(user)
    navigation.run()
    st.markdown(
        '<p class="ra-legal">연구·교육 목적의 모델 결과이며 투자 권유가 아니에요. '
        "과거 성과가 미래 수익을 보장하지 않아요.</p>",
        unsafe_allow_html=True,
    )
