"""로그인 세션 토큰을 세션 상태와 브라우저 쿠키에 보관한다.

Streamlit은 새로고침마다 새 세션을 만들기 때문에, 로그인 직후 다음 실행에서
작은 컴포넌트로 쿠키를 쓰고 이후 실행은 st.context.cookies로 읽는다.
토큰의 유효성은 매 세션 처음에 API /me로 다시 확인한다.
"""

from __future__ import annotations

import json

import streamlit as st
import streamlit.components.v1 as components

COOKIE = "ra_session"
MAX_AGE = 7 * 24 * 3600


def token():
    value = st.session_state.get("auth_token")
    if value is None and not st.session_state.get("auth_signed_out"):
        try:
            value = st.context.cookies.get(COOKIE)
        except Exception:  # noqa: BLE001 - 테스트 실행기 등 쿠키가 없는 환경
            value = None
    # 테스트 실행기 등은 문자열이 아닌 값을 돌려줄 수 있다.
    return value if isinstance(value, str) and value else None


def remember(new_token, user):
    st.session_state.auth_token = new_token
    st.session_state.auth_user = user
    st.session_state.pop("auth_signed_out", None)
    st.session_state.pending_cookie = (new_token, MAX_AGE)


def forget():
    for key in ("auth_token", "auth_user", "skip_onboarding"):
        st.session_state.pop(key, None)
    st.session_state.auth_signed_out = True
    st.session_state.pending_cookie = ("", 0)


def set_user(user):
    st.session_state.auth_user = user


def flush_cookie():
    """직전 실행에서 예약한 쿠키 변경을 브라우저에 반영한다."""
    pending = st.session_state.pop("pending_cookie", None)
    if pending is None:
        return
    value, max_age = pending
    script = (
        "<script>"
        f"const v={json.dumps(value)};"
        "const secure=window.parent.location.protocol==='https:'?'; Secure':'';"
        f"window.parent.document.cookie='{COOKIE}='+encodeURIComponent(v)"
        f"+'; path=/; max-age={int(max_age)}; SameSite=Lax'+secure;"
        "</script>"
    )
    components.html(script, height=0)


def current_user(client_factory):
    """세션의 사용자 정보를 돌려준다. 토큰이 없거나 만료됐으면 None."""
    value = token()
    if value is None:
        return None
    cached = st.session_state.get("auth_user")
    if cached is not None and st.session_state.get("auth_token") == value:
        return cached
    from dashboard.api_client import APIError

    try:
        with client_factory() as client:
            user = client.me()
    except APIError as error:
        if error.code == "unauthorized":
            forget()
        return None
    st.session_state.auth_token = value
    st.session_state.auth_user = user
    return user
