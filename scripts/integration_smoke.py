"""실행 중인 API·웹(·Streamlit)을 실제 서빙 묶음으로 끝까지 호출하는 통합 스모크 테스트.

``./scripts/dev.sh``로 API(8000)와 웹(3000)을 띄운 뒤 실행한다. 테스트용 계정을 하나 만들고 끝에 지운다.
외부로 나가는 호출은 ``--chat``을 줄 때 대화(LLM) 한 번뿐이다.

    python scripts/integration_smoke.py                       # API + 웹
    python scripts/integration_smoke.py --dashboard http://127.0.0.1:8501 --chat
"""

from __future__ import annotations

import argparse
import http.cookiejar
import json
import math
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import quote, urlsplit

OUTPUTS = (
    "SPY",
    "IWM",
    "EFA",
    "EEM",
    "IEF",
    "TIP",
    "LQD",
    "GLD",
    "DBC",
    "VNQ",
    "KODEX_200TR",
    "KTB10Y",
    "CASH",
)
SECTIONS = ("portfolio", "rl_performance", "risk_monitor", "shap")
WINDOWS = (("ppo", "test"), ("ppo", "validation"), ("mvo", "test"), ("equal_weight", "test"))


class Client:
    def __init__(self, base, origin=None):
        self.base = base.rstrip("/")
        self.origin = origin
        cookies = http.cookiejar.CookieJar()
        if urlsplit(self.base).hostname in {"localhost", "127.0.0.1", "::1"}:
            # Browsers allow Secure cookies on localhost, including the production Compose web.
            cookies.set_policy(
                http.cookiejar.DefaultCookiePolicy(secure_protocols=("https", "http"))
            )
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(cookies),
            _NoRedirect(),
        )

    def call(self, method, path, body=None, token=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.base + path, data=data, method=method)
        if data is not None:
            request.add_header("content-type", "application/json")
        if token:
            request.add_header("authorization", f"Bearer {token}")
        if self.origin:
            request.add_header("origin", self.origin)
        started = time.perf_counter()
        try:
            with self.opener.open(request, timeout=60) as response:
                status, raw, headers = response.status, response.read(), response.headers
        except urllib.error.HTTPError as error:
            status, raw, headers = error.code, error.read(), error.headers
        elapsed = (time.perf_counter() - started) * 1000
        kind = headers.get("content-type", "")
        payload = json.loads(raw) if raw and "json" in kind else raw.decode(errors="replace")
        return status, payload, headers, elapsed


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Report:
    def __init__(self):
        self.rows = []

    def check(self, name, ok, detail=""):
        self.rows.append((name, bool(ok), detail))
        mark = "통과" if ok else "실패"
        print(f"[{mark}] {name}{' · ' + detail if detail else ''}", flush=True)
        return ok

    def summary(self):
        failed = [row for row in self.rows if not row[1]]
        print(
            f"\n총 {len(self.rows)}개 중 {len(self.rows) - len(failed)}개 통과, {len(failed)}개 실패"
        )
        for name, _, detail in failed:
            print(f"  - {name}: {detail}")
        return not failed


def weights_ok(weights):
    values = [weights.get(name) for name in OUTPUTS]
    if any(v is None for v in values):
        return False
    return all(v >= 0 for v in values) and math.isclose(sum(values), 1, abs_tol=1e-6)


def api_checks(api, report, chat, anova=False, probe_research=True):
    status, health, _, _ = api.call("GET", "/health")
    services = health.get("services", {}) if isinstance(health, dict) else {}
    needed = ("optimizer", "explainer", "backtests", "dashboard", "accounts")
    if chat:
        needed += ("chat",)
    report.check(
        "API /health",
        status == 200 and all(services.get(name) for name in needed),
        json.dumps(services),
    )

    status, latest, _, ms = api.call("POST", "/optimize", {})
    block = latest.get("weights", {}) if isinstance(latest, dict) else {}
    weights = {row["asset"]: row["weight"] for row in block.get("asset_weights", [])}
    weights["CASH"] = block.get("cash_weight")
    report.check(
        "POST /optimize (최신)",
        status == 200 and set(weights) >= set(OUTPUTS) and weights_ok(weights),
        f"as_of {latest.get('as_of') if isinstance(latest, dict) else latest} · {ms:.0f}ms",
    )
    as_of = latest.get("as_of") if isinstance(latest, dict) else None
    model_id = latest.get("model_id") if isinstance(latest, dict) else None

    status, pinned, _, _ = api.call("POST", "/optimize", {"as_of": "2025-01-02T06:30:00Z"})
    report.check(
        "POST /optimize (as_of 지정)",
        status == 200 and pinned.get("as_of", "").startswith("2025-01-02"),
        str(pinned.get("as_of") if isinstance(pinned, dict) else pinned)[:80],
    )
    status, missing, _, _ = api.call("POST", "/optimize", {"as_of": "2025-01-02T07:00:00Z"})
    report.check("POST /optimize (없는 시각은 거부)", status in (404, 422), f"{status}")

    for asset in ("SPY", "CASH"):
        status, explained, _, ms = api.call(
            "POST", "/explain", {"asset": asset, "as_of": as_of, "top_k": 5}
        )
        contributions = explained.get("contributions", []) if isinstance(explained, dict) else []
        report.check(
            f"POST /explain ({asset})",
            status == 200 and len(contributions) == 5,
            f"{ms:.0f}ms" if status == 200 else str(explained)[:120],
        )

    for strategy, window in WINDOWS:
        status, backtest, _, _ = api.call("GET", f"/backtest?strategy={strategy}&window={window}")
        metrics = backtest.get("metrics", {}) if isinstance(backtest, dict) else {}
        report.check(
            f"GET /backtest {strategy}/{window}",
            status == 200 and "sharpe" in json.dumps(metrics),
            f"Sharpe {metrics.get('sharpe') if isinstance(metrics, dict) else '?'}",
        )
    status, _, _, _ = api.call("GET", "/backtest?strategy=ppo&window=nope")
    report.check("GET /backtest (없는 창은 404)", status == 404, str(status))

    ids = set()
    for section in (*SECTIONS, "anova") if anova else SECTIONS:
        status, board, _, _ = api.call("GET", f"/dashboard/{section}")
        if isinstance(board, dict):
            ids.add(board.get("model_id"))
        report.check(f"GET /dashboard/{section}", status == 200, str(status))
        if section == "anova":
            data = board.get("data", {}) if isinstance(board, dict) else {}
            results = {row.get("test_id") for row in data.get("results", [])}
            report.check(
                "ANOVA 검정 1·2와 검정 3 상태",
                results == {"1", "2"} and bool(data.get("note")),
            )
    report.check(
        "대시보드·결정 표가 같은 모델",
        ids == {model_id} and model_id,
        f"{model_id[:12] if model_id else None}",
    )

    if probe_research:
        status, _, _, _ = api.call(
            "POST", "/research", {"question": "금리 전망은?", "as_of": "2025-12-30T06:30:00Z"}
        )
        report.check(
            "POST /research (설정됐으면 접수·캐시, 아니면 503)",
            status in ((200, 202) if services.get("research") else (503,)),
            str(status),
        )

    accounts(api, report, chat)


def live_research_check(api, report, request):
    started = time.monotonic()
    status, payload, _, elapsed = api.call("POST", "/research", request)
    report.check(
        "실데이터 /research 접수 또는 캐시 응답",
        status in (200, 202) and elapsed <= 5000,
        f"HTTP {status} · {elapsed:.0f}ms",
    )
    if status == 202 and isinstance(payload, dict) and payload.get("job_id"):
        job_id = quote(payload["job_id"], safe="")
        while time.monotonic() - started < 60:
            status, job, _, _ = api.call("GET", f"/research/jobs/{job_id}")
            if status != 200 or not isinstance(job, dict):
                payload = {}
                break
            if job.get("status") in ("completed", "failed"):
                payload = job.get("result") or {}
                break
            time.sleep(0.25)
        else:
            payload = {}
    seconds = time.monotonic() - started
    if not isinstance(payload, dict):
        payload = {}
    completed = payload.get("status") == "completed"
    hosts = {
        urlsplit(citation["url"]).hostname
        for claim in payload.get("claims", [])
        for citation in claim.get("citations", [])
    } - {None}
    dart = {"dart.fss.or.kr", "opendart.fss.or.kr"}
    news_domains = {"naver.com", "hankyung.com"}
    has_news = any(
        host == domain or host.endswith(f".{domain}") for host in hosts for domain in news_domains
    )
    report.check("실데이터 리서치 완료", completed, f"{seconds:.2f}초")
    report.check("실데이터 리서치 결과 5초 이내", completed and seconds <= 5)
    report.check(
        "한 응답에 공시와 금융 뉴스 인용",
        bool(hosts & dart) and has_news,
        ", ".join(sorted(hosts)),
    )


def accounts(api, report, chat):
    email = f"smoke-{uuid.uuid4().hex[:10]}@example.com"
    password, new_password = "Smoke-test-1234!", "Smoke-test-5678!"
    status, auth, _, _ = api.call(
        "POST",
        "/auth/signup",
        {"email": email, "password": password, "name": "통합테스트", "accepted_terms": True},
    )
    token = auth.get("token") if isinstance(auth, dict) else None
    report.check("POST /auth/signup", status in (200, 201) and token, str(status))
    if not token:
        return
    status, me, _, _ = api.call("GET", "/me", token=token)
    report.check("GET /me", status == 200 and me.get("email") == email, str(status))
    status, _, _, _ = api.call("PATCH", "/me", {"name": "통합테스트2"}, token=token)
    report.check("PATCH /me (이름)", status == 200, str(status))

    status, questions, _, _ = api.call("GET", "/profile/questions")
    answers = {q["id"]: 1 for q in questions} if isinstance(questions, list) else {}
    status, profile, _, _ = api.call("PUT", "/me/profile", {"answers": answers}, token=token)
    report.check(
        "PUT /me/profile (투자 성향)", status == 200, str(profile)[:100] if status != 200 else ""
    )

    holdings = {
        "positions": [{"asset": "SPY", "amount": 600000}, {"asset": "KTB10Y", "amount": 300000}],
        "cash": 100000,
    }
    status, saved, _, _ = api.call("PUT", "/me/portfolio", holdings, token=token)
    report.check(
        "PUT /me/portfolio",
        status == 200 and math.isclose(saved.get("total", 0), 1_000_000),
        str(saved.get("cash_weight") if isinstance(saved, dict) else saved)[:80],
    )
    status, _, _, _ = api.call("GET", "/me/portfolio", token=token)
    report.check("GET /me/portfolio", status == 200, str(status))

    if chat:
        status, reply, _, ms = api.call(
            "POST",
            "/chat",
            {"messages": [{"role": "user", "content": "내 포트폴리오를 한 문장으로 요약해줘"}]},
            token=token,
        )
        report.check(
            "POST /chat (LLM)",
            status == 200,
            f"{ms:.0f}ms" if status == 200 else str(reply)[:120],
        )

    status, _, _, _ = api.call("DELETE", "/me/portfolio", token=token)
    report.check("DELETE /me/portfolio", status in (200, 204), str(status))
    status, _, _, _ = api.call(
        "PUT",
        "/me/password",
        {"current_password": password, "new_password": new_password},
        token=token,
    )
    report.check("PUT /me/password", status in (200, 204), str(status))
    status, _, _, _ = api.call("POST", "/auth/logout", token=token)
    report.check("POST /auth/logout", status in (200, 204), str(status))
    status, _, _, _ = api.call("GET", "/me", token=token)
    report.check("로그아웃 뒤 /me는 401", status == 401, str(status))
    status, _, _, _ = api.call("POST", "/auth/login", {"email": email, "password": password})
    report.check("이전 비밀번호 로그인 거부", status == 401, str(status))
    status, auth, _, _ = api.call("POST", "/auth/login", {"email": email, "password": new_password})
    token = auth.get("token") if isinstance(auth, dict) else None
    report.check("새 비밀번호 로그인", status == 200 and token, str(status))
    status, _, _, _ = api.call("DELETE", "/me", {"password": new_password}, token=token)
    report.check("DELETE /me (테스트 계정 삭제)", status in (200, 204), str(status))


def web_checks(web, report):
    for path in ("/", "/login", "/signup", "/healthz"):
        status, _, _, ms = web.call("GET", path)
        report.check(f"웹 GET {path}", status == 200, f"{ms:.0f}ms")
    status, _, headers, _ = web.call("GET", "/app")
    report.check(
        "웹 /app 비로그인은 로그인으로 이동",
        status in (302, 303, 307, 308) and "login" in (headers.get("location") or ""),
        f"{status} → {headers.get('location')}",
    )
    status, health, _, _ = web.call("GET", "/api/health")
    report.check("웹 BFF /api/health", status == 200 and isinstance(health, dict), str(status))
    status, _, _, _ = web.call("GET", "/api/auth/../../etc/passwd")
    report.check("웹 BFF 허용 목록 밖 경로 거부", status in (400, 404), str(status))

    email = f"smoke-web-{uuid.uuid4().hex[:10]}@example.com"
    password = "Smoke-test-1234!"
    status, body, _, _ = web.call(
        "POST",
        "/api/auth/signup",
        {"email": email, "password": password, "name": "웹테스트", "accepted_terms": True},
    )
    report.check(
        "웹 BFF 가입(토큰은 쿠키로만)",
        status in (200, 201) and isinstance(body, dict) and "token" not in body,
        str(status),
    )
    for path in ("/app", "/app/portfolio", "/app/account"):
        status, _, _, ms = web.call("GET", path)
        report.check(f"웹 로그인 후 {path}", status == 200, f"{ms:.0f}ms")
    status, _, _, _ = web.call("GET", "/api/me")
    report.check("웹 BFF /api/me (쿠키 세션)", status == 200, str(status))
    status, _, _, _ = web.call("POST", "/api/optimize", {})
    report.check("웹 BFF /api/optimize", status == 200, str(status))
    blocked = Client(web.base, origin="https://evil.example")
    status, _, _, _ = blocked.call("POST", "/api/optimize", {})
    report.check("웹 BFF 다른 출처 POST 거부", status == 403, str(status))
    status, _, _, _ = web.call("DELETE", "/api/me", {"password": password})
    report.check("웹 테스트 계정 삭제", status in (200, 204), str(status))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--web", default="http://localhost:3000")
    parser.add_argument("--dashboard", help="Streamlit 주소(예: http://127.0.0.1:8501)")
    parser.add_argument("--chat", action="store_true", help="대화(LLM) 호출까지 확인")
    parser.add_argument("--anova", action="store_true", help="실제 ANOVA 집계와 검정 3 상태 확인")
    parser.add_argument("--research-request", type=Path, help="실데이터 질문과 as_of를 담은 JSON")
    args = parser.parse_args(argv)
    report = Report()
    api = Client(args.api)
    api_checks(api, report, args.chat, args.anova, probe_research=args.research_request is None)
    web_checks(Client(args.web, origin=args.web), report)
    if args.dashboard:
        status, _, _, _ = Client(args.dashboard).call("GET", "/_stcore/health")
        report.check("Streamlit /_stcore/health", status == 200, str(status))
    if args.research_request:
        live_research_check(api, report, json.loads(args.research_request.read_bytes()))
    sys.exit(0 if report.summary() else 1)


if __name__ == "__main__":
    main()
