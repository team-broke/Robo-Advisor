"""Streamlit 진입점. 저장소 루트에서 streamlit run dashboard/app.py로 실행한다."""

import streamlit as st

from dashboard import ui

st.set_page_config(
    page_title="Robo-Advisor",
    page_icon=":material/finance:",
    layout="wide",
    initial_sidebar_state="auto",
)


def view(name, title, icon, url):
    return st.Page(f"views/{name}.py", title=title, icon=icon, url_path=url)


pages = {
    "개요": [st.Page(ui.render_home, title="홈", icon=":material/home:", default=True)],
    "포트폴리오·성과": [
        view("1_portfolio", "포트폴리오", ":material/donut_large:", "portfolio"),
        view("2_rl_performance", "RL 성과", ":material/monitoring:", "performance"),
    ],
    "설명·통계": [
        view("3_shap", "SHAP 설명", ":material/insights:", "shap"),
        view("5_anova", "ANOVA 검정", ":material/functions:", "anova"),
    ],
    "리스크·리서치": [
        view("6_risk_monitor", "리스크 모니터링", ":material/shield:", "risk"),
        view("4_research", "출처 기반 리서치", ":material/travel_explore:", "research"),
    ],
}
navigation = st.navigation(pages)
ui.sidebar()
navigation.run()
