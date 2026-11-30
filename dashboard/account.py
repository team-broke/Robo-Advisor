"""로그인·회원가입, 투자 성향 진단, 내 정보 화면."""

from __future__ import annotations

from pathlib import Path
import re

import streamlit as st

from dashboard import session, ui
from dashboard.api_client import APIError

ASSETS = Path(__file__).resolve().parent / "assets"
LOGO, MARK = str(ASSETS / "logo.svg"), str(ASSETS / "mark.svg")
EMAIL = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
RISK_SCALE = ("안정형", "안정추구형", "위험중립형", "적극투자형", "공격투자형")
RISK_TEXT = {
    "안정형": "원금 손실을 원하지 않고 예금 수준의 안정성을 가장 중요하게 생각해요.",
    "안정추구형": "원금 손실은 최소화하되 예금보다 조금 높은 수익을 기대해요.",
    "위험중립형": "어느 정도의 손실을 감수하면서 시장 평균 수준의 수익을 기대해요.",
    "적극투자형": "높은 수익을 위해 상당한 손실 위험을 감수할 수 있어요.",
    "공격투자형": "시장 평균을 크게 넘는 수익을 위해 큰 손실도 감수할 수 있어요.",
}
FEATURES = (
    ("◎", "PPO 기반 동적 자산배분", "12개 자산을 시장 상황에 따라 매일 재조정해요."),
    ("✦", "결정마다 이유를 설명", "SHAP으로 어떤 신호가 비중을 움직였는지 보여줘요."),
    ("⛨", "최대 낙폭 15% Safe-Guard", "위험이 커지면 자동으로 위험자산을 줄여요."),
    ("❝", "출처가 있는 리서치", "근거가 확인된 뉴스·공시만 인용해요."),
)


def password_error(password, confirm):
    if len(password) < 8 or not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        return "비밀번호는 영문과 숫자를 포함해 8자 이상이어야 해요."
    if password != confirm:
        return "비밀번호가 일치하지 않아요."
    return None


def validate_signup(name, email, password, confirm, terms, privacy):
    errors = {}
    if not name.strip():
        errors["name"] = "이름을 입력해 주세요."
    if not EMAIL.fullmatch(email.strip()):
        errors["email"] = "올바른 이메일 주소를 입력해 주세요."
    if password_error(password, confirm):
        errors["password"] = password_error(password, confirm)
    if not (terms and privacy):
        errors["terms"] = "필수 약관에 모두 동의해 주세요."
    return errors


def _signed_in(response):
    session.remember(response["token"], response["user"])
    st.rerun()


def _hero():
    with st.container(key="auth_hero"):
        st.image(MARK, width=44)
        st.markdown(
            "<h1>데이터로 설계하고,<br>근거로 설명하는 자산배분</h1>", unsafe_allow_html=True
        )
        st.markdown(
            "".join(
                f'<div class="ra-feature"><div class="ra-ico">{icon}</div>'
                f"<div><b>{title}</b><span>{text}</span></div></div>"
                for icon, title, text in FEATURES
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="ra-legal">본 서비스는 연구·교육 목적의 모델 결과를 제공하며 투자 권유가 '
            "아닙니다. 과거 성과는 미래 수익을 보장하지 않습니다.</div>",
            unsafe_allow_html=True,
        )


def _login_form():
    with st.form("login_form", border=False):
        email = st.text_input("이메일", placeholder="name@example.com", autocomplete="email")
        password = st.text_input(
            "비밀번호", type="password", placeholder="비밀번호", autocomplete="current-password"
        )
        submitted = st.form_submit_button("로그인", type="primary", width="stretch")
    if submitted:
        if not email.strip() or not password:
            st.warning("이메일과 비밀번호를 입력해 주세요.", icon=":material/edit_note:")
            return
        try:
            with st.spinner("로그인하고 있어요…"), ui.get_client() as client:
                response = client.login(email.strip(), password)
        except APIError as error:
            st.error(error.user_message, icon=":material/lock:")
        else:
            _signed_in(response)


def _signup_form():
    with st.form("signup_form", border=False):
        name = st.text_input("이름", placeholder="홍길동", max_chars=50, autocomplete="name")
        email = st.text_input("이메일", placeholder="name@example.com", autocomplete="email")
        password = st.text_input(
            "비밀번호",
            type="password",
            help="영문과 숫자를 포함해 8자 이상",
            autocomplete="new-password",
        )
        confirm = st.text_input("비밀번호 확인", type="password", autocomplete="new-password")
        terms = st.checkbox("(필수) 서비스 이용약관 및 투자 권유가 아님을 확인했어요")
        privacy = st.checkbox("(필수) 이름·이메일 수집 및 이용에 동의해요")
        submitted = st.form_submit_button("가입하고 시작하기", type="primary", width="stretch")
    with st.expander("약관 요약 보기"):
        st.caption(
            "· 이 서비스는 강화학습 모델의 연구 결과를 보여주는 도구이며 특정 금융상품의 매매를 "
            "권유하지 않아요.\n\n· 수집 항목: 이름, 이메일, 비밀번호(암호화 저장), 투자 성향 응답. "
            "이용 목적: 로그인과 화면 맞춤 안내. 보관 기간: 회원 탈퇴 시까지(탈퇴 즉시 삭제)."
        )
    if submitted:
        errors = validate_signup(name, email, password, confirm, terms, privacy)
        if errors:
            for message in errors.values():
                st.warning(message, icon=":material/edit_note:")
            return
        try:
            with st.spinner("계정을 만들고 있어요…"), ui.get_client() as client:
                response = client.signup(email.strip(), password, name.strip(), True)
        except APIError as error:
            st.error(error.user_message, icon=":material/error:")
        else:
            _signed_in(response)


def render_auth():
    st.set_page_config(
        page_title="로그인 · Robo-Advisor", page_icon=":material/finance:", layout="wide"
    )
    ui.inject_style()
    left, right = st.columns([1.1, 1], gap="large", vertical_alignment="center")
    with left:
        _hero()
    with right, st.container(key="auth_card"):
        st.image(LOGO, width=168)
        mode = (
            st.segmented_control(
                "계정",
                ["로그인", "회원가입"],
                default="로그인",
                key="auth_mode",
                label_visibility="collapsed",
            )
            or "로그인"
        )
        if mode == "로그인":
            st.subheader("다시 오신 것을 환영해요", anchor=False)
            st.caption("가입한 이메일로 로그인해 주세요.")
            _login_form()
        else:
            st.subheader("1분이면 시작할 수 있어요", anchor=False)
            st.caption("가입 후 투자 성향을 진단하고 맞춤 안내를 받아보세요.")
            _signup_form()
        try:
            with ui.get_client() as client:
                accounts_ready = client.health().get("services", {}).get("accounts")
        except APIError:
            st.warning(
                "서버에 연결할 수 없어요. 잠시 후 다시 시도해 주세요.", icon=":material/cloud_off:"
            )
        else:
            if accounts_ready is False:
                st.info(
                    "계정 서비스를 준비 중이에요. 잠시 후 다시 시도해 주세요.",
                    icon=":material/build:",
                )


# ---------------------------------------------------------------- 투자 성향


def risk_card(profile):
    level = RISK_SCALE.index(profile["risk_type"]) if profile["risk_type"] in RISK_SCALE else 0
    bars = "".join(f'<div class="{"on" if i <= level else ""}"></div>' for i in range(5))
    labels = "".join(f"<span>{label}</span>" for label in RISK_SCALE)
    st.markdown(
        f'<div class="ra-risk"><div style="opacity:.75;font-size:.85rem">나의 투자 성향</div>'
        f'<div class="ra-risk-type">{profile["risk_type"]}</div>'
        f'<div>{RISK_TEXT.get(profile["risk_type"], "")}</div>'
        f'<div class="ra-scale">{bars}</div><div class="ra-scale-labels">{labels}</div>'
        f'<div style="opacity:.7;font-size:.8rem;margin-top:.5rem">점수 {profile["score"]} / 20'
        f' · 진단일 {ui.fmt_time(profile["updated_at"])[:10]}</div></div>',
        unsafe_allow_html=True,
    )


def questionnaire(questions, key, initial=None):
    """한 화면에 모든 질문을 보여주는 진단 폼. 제출되면 답(dict)을 돌려준다."""
    initial = initial or {}
    with st.form(key, border=True):
        answers = {}
        for number, question in enumerate(questions, start=1):
            answers[question["id"]] = st.radio(
                f"{number}. {question['title']}",
                range(len(question["options"])),
                index=initial.get(question["id"]),
                format_func=lambda index, q=question: q["options"][index],
                key=f"{key}_{question['id']}",
            )
        submitted = st.form_submit_button("결과 보기", type="primary", width="stretch")
    if not submitted:
        return None
    if any(value is None for value in answers.values()):
        st.warning("모든 질문에 답해 주세요.", icon=":material/edit_note:")
        return None
    return answers


def save_answers(answers):
    with ui.get_client() as client:
        user = client.save_profile(answers)
    session.set_user(user)
    return user


def render_onboarding():
    st.set_page_config(
        page_title="투자 성향 진단 · Robo-Advisor",
        page_icon=":material/finance:",
        layout="centered",
    )
    ui.inject_style()
    user = st.session_state.get("auth_user") or {}
    st.image(LOGO, width=168)
    ui.header(
        f"{user.get('name', '')}님의 투자 성향을 알려주세요",
        "5개 질문에 답하면 화면마다 회원님의 성향에 맞춰 위험 수준을 안내해 드려요. 약 1분 걸려요.",
        eyebrow="시작하기",
    )
    try:
        with ui.get_client() as client:
            questions = client.profile_questions()
    except APIError as error:
        ui.show_error(error)
        questions = []
    done = st.session_state.get("onboarding_done")
    if questions and not done:
        answers = questionnaire(questions, "onboarding_form")
        if answers is not None:
            try:
                saved = save_answers(answers)
            except APIError as error:
                st.error(error.user_message)
            else:
                st.session_state.onboarding_done = saved["profile"]
                st.rerun()
    if done:
        risk_card(done)
        if st.button(
            "대시보드로 이동", type="primary", width="stretch", icon=":material/arrow_forward:"
        ):
            st.session_state.pop("onboarding_done", None)
            st.rerun()
    elif st.button("나중에 할게요", type="tertiary"):
        st.session_state.skip_onboarding = True
        st.rerun()


# ---------------------------------------------------------------- 내 정보


def _sign_out():
    try:
        with ui.get_client() as client:
            client.logout()
    except APIError:
        pass  # 서버 세션이 이미 끝났어도 브라우저 쪽은 로그아웃한다.
    session.forget()
    st.rerun()


def user_menu(user):
    """상단 오른쪽 계정 메뉴."""
    profile = user.get("profile")
    with st.popover(user["name"], icon=":material/account_circle:"):
        st.markdown(f"**{user['name']}**")
        st.text(user["email"])
        if profile:
            st.markdown(f":blue-badge[:material/shield_person: {profile['risk_type']}]")
        try:
            st.page_link("views/7_account.py", label="내 정보", icon=":material/person:")
        except Exception:  # noqa: BLE001 - 단독 실행(테스트)
            pass
        if st.button("로그아웃", icon=":material/logout:", width="stretch", key="menu_logout"):
            _sign_out()


@ui.page(
    "내 정보", "계정 정보와 투자 성향, 보안 설정을 관리해요.", ":material/person:", eyebrow="계정"
)
def render_account(client):
    user = session.current_user(ui.get_client)
    if user is None:
        ui.empty_state("로그인이 필요해요.", icon=":material/lock:")
        return
    profile_tab, risk_tab, security_tab = st.tabs(["프로필", "투자 성향", "보안"])

    with profile_tab:
        left, right = st.columns([3, 2], gap="large")
        with left, st.form("name_form", border=True):
            st.markdown("**기본 정보**")
            name = st.text_input("이름", value=user["name"], max_chars=50)
            st.text_input(
                "이메일", value=user["email"], disabled=True, help="이메일은 바꿀 수 없어요."
            )
            if st.form_submit_button("저장", type="primary"):
                try:
                    session.set_user(client.update_name(name))
                except APIError as error:
                    st.error(error.user_message)
                else:
                    st.toast("이름을 저장했어요.", icon=":material/check:")
                    st.rerun()
        with right, st.container(border=True):
            st.markdown("**계정**")
            st.caption(f"가입일 {ui.fmt_time(user['created_at'])[:10]}")
            if st.button("로그아웃", icon=":material/logout:", width="stretch"):
                _sign_out()

    with risk_tab:
        profile = user.get("profile")
        if profile:
            risk_card(profile)
            ui.risk_notice(user)
        else:
            ui.empty_state("아직 투자 성향을 진단하지 않았어요.", icon=":material/quiz:")
        with st.expander("다시 진단하기" if profile else "지금 진단하기", expanded=not profile):
            answers = questionnaire(
                client.profile_questions(),
                "account_profile_form",
                (profile or {}).get("answers"),
            )
            if answers is not None:
                try:
                    save_answers(answers)
                except APIError as error:
                    st.error(error.user_message)
                else:
                    st.toast("투자 성향을 저장했어요.", icon=":material/check:")
                    st.rerun()

    with security_tab:
        with st.form("password_form", border=True, clear_on_submit=True):
            st.markdown("**비밀번호 변경**")
            current = st.text_input(
                "현재 비밀번호", type="password", autocomplete="current-password"
            )
            new = st.text_input(
                "새 비밀번호",
                type="password",
                help="영문과 숫자를 포함해 8자 이상",
                autocomplete="new-password",
            )
            confirm = st.text_input(
                "새 비밀번호 확인", type="password", autocomplete="new-password"
            )
            if st.form_submit_button("변경", type="primary"):
                problem = password_error(new, confirm)
                if not current:
                    st.warning("현재 비밀번호를 입력해 주세요.")
                elif problem:
                    st.warning(problem)
                else:
                    try:
                        client.change_password(current, new)
                    except APIError as error:
                        st.error(error.user_message)
                    else:
                        st.success("비밀번호를 바꿨어요. 다른 기기에서는 다시 로그인해야 해요.")
        with st.container(key="danger_zone"), st.container(border=True):
            st.markdown("**회원 탈퇴**")
            st.caption("계정과 투자 성향 정보가 즉시 삭제되며 되돌릴 수 없어요.")
            with st.form("delete_form", border=False):
                password = st.text_input("비밀번호 확인", type="password", key="delete_password")
                agree = st.checkbox("모든 정보가 삭제되는 것을 이해했어요")
                if st.form_submit_button("탈퇴하기"):
                    if not (password and agree):
                        st.warning("비밀번호를 입력하고 확인란에 체크해 주세요.")
                    else:
                        try:
                            client.delete_account(password)
                        except APIError as error:
                            st.error(error.user_message)
                        else:
                            session.forget()
                            st.rerun()
