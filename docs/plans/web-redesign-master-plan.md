# 웹 UI 개편 + API 전체 연동 + 테스트 — 전체 계획 v3

> 디자인·모션 세부(토큰, 화면별 모션, 구조)는 `docs/plans/web-motion-ui.md`(v1)를 따른다. 단 8장의 v1 수정 사항을 우선한다.
> v3는 Codex 검토(2026-11-30, 결론 "수정 후 진행")를 반영했다. 반영 내역은 9장.

---

## 0. 한 줄 결론

코드 계약은 대체로 맞지만 **API의 모든 서비스가 "설정 안 됨"으로 꺼져 있고**, 홈은 **저장된 관측과 정확히 같은 시각이 아니면 404가 나는 방식으로 `/optimize`를 부르며**, `/backtest`는 지표가 null이면 **500**이 난다.
순서: (1) 통합 기준점 정리 → (2) API가 실제로 켜지게(계정 → 기준일 계약 → 산출물, #61 재사용) → (3) 모든 필수 서비스를 한 번에 띄우는 스모크 → (4) `web/` 프런트 → (5) 임시 주소 검증 후 도메인 전환.

---

## 1. 문제 진단 (2026-11-30, `feature/advisor-home`, Claude 재현 + Codex 재검증)

재현: `.env` 없이, `API_*` 환경변수를 지운 채 `uvicorn robo_advisor.api.app:app` **직접 기동**. `/health` 200, 서비스 6개 모두 `false / not_configured`.

| # | 증상 | 원인 | 근거 |
|---|---|---|---|
| P1 | 직접 기동 시 `/auth/signup`·`/auth/login`·`/me` 503 | `.env.example`의 `API_DATABASE_URL=` 빈 값 → accounts `not_configured`. 예시 `sqlite:///data/accounts.db`는 `data/`가 없어 `load_failed:OperationalError`. **Compose는 빈 값일 때 `/app/state/accounts.db`를 기본 적용하고 이미지가 디렉터리를 준비하므로 Compose 경로는 별개로 검증해야 한다.** 메모리 SQLite로는 가입·로그인·`/me`·프로필 저장이 201·200·200·200 | `.env.example:31-33`, `accounts.py:211`, `lifecycle.py:332-343,375`, `docker-compose.yml:22`, `Dockerfile.api:17` |
| P2 | `/optimize`·`/explain`·`/backtest`·`/dashboard/*` 503 | 먼저 걸리는 것은 **산출물 경로 설정 부재**. 경로를 주면 신뢰 SHA-256과 내용까지 검증한다. 현재 브랜치에는 두 manifest(대시보드, 정책 관측)를 만드는 진입점이 없다. **단, 팀원 브랜치 `origin/feat/61-end-to-end-integration`(4c0d9b6)에 `src/robo_advisor/integration/artifact_export.py`와 `scripts/run_integration_smoke.py`가 이미 있다**(합성 입력 기준) | `lifecycle.py:45,66,158-408`, `dashboard_artifacts.py` |
| P3 | 홈 제안 비중이 비고 오류가 조용히 삼켜짐 | 홈이 초를 버린 서울 현재 시각으로 `/optimize` 호출. `PolicyOptimizer.optimize`는 정확 일치만 허용 → **해당 분에 저장 관측이 없으면 404**(같은 시각 200, 1분 차이 404 확인). 서비스 미로드면 503이 먼저 | `dashboard/home.py:61-75`, `ui.py:91`, `lifecycle.py:143-146` |
| P4 | 의존성 정의 불일치 | `psycopg`·`sqlalchemy`가 `pyproject.toml` 직접 의존성에 없음(`requirements.in/.txt`엔 있음). Docker·CI는 pip-tools 고정 파일을 쓰므로 **이것만으로 Railway 장애라고 볼 수는 없다.** 로컬 venv(uv.lock)와 Docker(requirements.txt)의 FastAPI·Streamlit 버전 차이 | `pyproject.toml:10`, `requirements.in:38`, `requirements.txt:348`, `Dockerfile.api:11` |
| P5 | `/research` 503 | 체크포인트·LLM 설정 + 문서 manifest·신뢰 해시·문서 payload 필요 | `lifecycle.py:293-319`, `llm.py:35` |
| P6 | 브라우저에서 직접 호출 불가 | CORS 없음(`OPTIONS /health` 405, `Access-Control-Allow-Origin` 없음). 같은 출처 BFF 방향과 맞음 | `app.py:59,171` |
| **P7** | `/backtest` **500 internal_error** | 스키마·저장소는 null 지표를 허용하지만 `_finite_or_none`이 `float(None)` 호출. 기존 테스트는 NaN→null만 검사. #61 브랜치에 수정 있음 | `app.py:54-56,145-155`, `schemas.py:137`, `test_api.py:206` |

**테스트가 통과한 이유**: 1943개 통과. 기존 테스트에도 실제 PPO·SHAP·대시보드 로더를 거치는 HTTP 검증은 있다(`test_api_preload.py:309`, `test_dashboard_api.py:70`). 빠진 것은 **한 구성에서 필수 서비스를 동시에 띄우는 검증**과 **실제 배포 설정(Compose·Railway)을 거친 검증**이다. Docker 헬스체크도 `/health`의 HTTP 성공만 본다(`Dockerfile.api:24`).

---

## 2. 결정 사항

1. **프런트**: `web/`에 Next.js 15(App Router) + TS + Tailwind v4 + Motion. 랜딩·로그인·홈·내 정보를 옮기고 Streamlit은 분석 화면용 내부 도구로 남긴다.
2. **BFF**: 브라우저 → 같은 출처 `web/app/api/[...path]` → `API_BASE_URL`. API에 CORS를 열지 않는다. 세부 계약은 3장 B1.
3. **기준일 계약**:
   - `/optimize`에서 `as_of`를 생략(키 없음 또는 `null`, 둘 다 허용)하면 **요청 시각 이하의 가장 최근 관측**을 쓴다. 선택한 실제 관측 시각을 응답 `as_of`와 정책 로그에 쓴다.
   - 명시한 `as_of`는 지금처럼 정확 일치(재현성 유지).
   - **`/explain`은 "최신" 규칙을 두지 않는다.** 홈은 `/optimize`가 돌려준 `as_of`를 그대로 `/explain`에 넘긴다(두 호출이 서로 다른 시점을 고르는 것 방지). 해당 시각 SHAP이 없으면 "설명 준비 중"만 표시. `/explain` 응답 필드명은 기존 `timestamp` 유지.
4. **산출물**: 새로 만들지 않고 **#61의 exporter·스모크를 먼저 검토해 재사용 범위를 정한다.** 실데이터 산출물은 별도 승인 경로(#138, #149) 이후.
5. **실데이터 표시 조건**: 서비스가 `true`라는 것만으로 "실데이터"라고 표시하지 않는다(합성 자료도 true가 됨). 승인 상태·출처·기준일을 확인해 표시를 정하고, 오래된 자료와 "현재 비중만 있음"도 별도 상태로 둔다. `/dashboard/portfolio`의 현재 비중은 **서버 산출물이지 계정별 보유 내역이 아니다** → 화면 문구에 반영.
6. **의존성 정본**: Docker·CI가 쓰는 `requirements.in/.txt`(pip-tools) 유지. `pyproject.toml`에 `sqlalchemy`, `psycopg[binary]`를 맞춰 넣는다. `uv.lock`은 커밋하지 않는다(uv 전환은 별도 이슈).
7. **레퍼런스에서 가져오지 않는 것**: "Meridial" 이름·로고·문구, "Trusted by …" 로고 줄, 지어낸 수치. 톤과 모션 문법만.

---

## 3. 단계별 작업 (각 단계 = 이슈 1개 + PR 1개)

### Phase 0 — 통합 기준점 정리 (작업 전 필수)
- #144 → #146 → #147은 조상 관계가 이어져 있다. **#143(railway)은 #144와 갈라져 있고 둘 다 Dockerfile·README를 건드린다.**
- 할 일: 원격 PR 상태 확인 → #143–#147 머지 순서·충돌 정리 → 그 결과(가능하면 머지된 `develop`)를 이후 작업의 기준점으로 삼는다.
- #61 브랜치(`feat/61-end-to-end-integration`) 작성자와 A3 재사용 범위를 합의한다.

### Phase A — API가 실제로 켜지게

**A1. 계정 서비스 기본 동작** `fix(api)` — 기준: #146 이후(f0a82e4에서 계정 API·Compose DB가 들어옴)
- `.env.example`: 직접 기동용 `API_DATABASE_URL=sqlite:///state/accounts.db`, Railway 주석 유지.
- `accounts.py`: SQLite 파일 상위 디렉터리를 없으면 만든다.
- `pyproject.toml`에 `sqlalchemy`, `psycopg[binary]` 추가.
- README "빠른 시작"에 `/health` 서비스 상태 확인 단계 추가.
- 완료 조건: **직접 기동**과 **Compose** 각각에서 signup(201) → login → `/me` → `PUT /me/profile` 200.

**A2. 기준일 계약 + `/backtest` null** `feat(api)` — API 변경과 홈 변경을 **분리**
- A2-api(`develop`/#146 기준, 먼저): 결정 3의 `/optimize` 규칙, 정책 로그에 실제 관측 시각 기록, `_finite_or_none(None)` → `None`(P7, #61 수정과 중복이면 그쪽 채택).
- A2-home(#147 위 스택): `home.py`가 `as_of` 없이 `/optimize` 호출, 받은 `as_of`로 `/explain` 호출. `APIClient.optimize`(`api_client.py:192`)와 `DemoClient`(`demo.py:211`)의 시각 인자를 선택으로. 포트폴리오 기준일과 제안 기준일을 **합치지 않고 각각** 표시(현재는 `basis` 하나로 덮어씀, `home.py:61`).
- 테스트: 생략(키 없음/null) 시 최신 선택, 미래 관측 제외, 명시 시 정확 일치, 관측 없음 404, null 지표 200.

**A3. 서빙 산출물** `feat(integration)` — #61과 중복 정리 후
- #61의 `artifact_export.py`·`run_integration_smoke.py`를 재사용(또는 #61 머지)해 로컬·E2E용 합성 산출물 세트를 만든다. 화면은 "데모" 표시.
- 실데이터 입력 계약(문서화만, 생성은 승인 후): 승인된 실행·체크포인트·평가 윈도우, 자산 순서와 lookback, 당시 비중·피처·시점 검증된 위험 태그, 파일별 해시와 출처. ANOVA 실행 수가 부족한 경우 처리.
- 완료 조건: 합성 산출물로 기동 시 필수 서비스 5개(optimizer·explainer·backtests·dashboard·accounts) `true`, research는 `false/not_configured`.

**A4. 리서치**: 이번 범위 제외. 화면은 "준비 중".

### Phase B — `web/` 프런트

| 단계 | 내용 | 연동 API |
|---|---|---|
| B1 기반 + BFF 계약 | 스캐폴드, 토큰·폰트(Pretendard)·그레인, `Dockerfile.web`, CI(lint·typecheck·vitest). **BFF 계약 고정**(아래) | `GET /health` |
| B2 모션 프리미티브 | **랜딩·홈에서 실제 쓰는 것만**: BlurIn·Stagger·CountUp·DrawLine·Marquee·GrainPanel·ExpandPanel, reduced-motion. 계정 작업과 병행 가능 | — |
| B3 랜딩 + 인증 | 히어로 블러 등장 → 그레인 패널 카드 조립 → 스크롤 시 패널 확장 + 벤토 미리보기, 로그인·회원가입, 데모 진입 | `POST /auth/signup`·`/auth/login`·`/auth/logout`, `GET /me` |
| B4 홈 흐름 | `advisor.py`·`demo.py` TS 이식, 가이드 질문, 현재/제안 비교, "왜 이렇게 제안했나요?". 상태: 실데이터 / 데모 / 준비 중 / 오래된 자료 / 현재 비중만 | `GET /dashboard/{section}`(portfolio 등), `GET /dashboard/{section}/plots/{plot_id}`, `POST /optimize`, `POST /explain`(받은 as_of), `GET /backtest?strategy&window`, `GET /profile/questions` |
| B5 내 정보 | 프로필·투자 성향·보안 | `PATCH /me`, `PUT /me/password`, `DELETE /me`(JSON 본문), `PUT /me/profile`, `GET /profile/questions` |
| B6a 임시 배포 | Railway `web` 서비스를 **임시 주소**로 배포, B3–B5를 실제 API·Postgres로 검증 | 전체 |
| B6b 전환 | 공개 도메인 이동 → Streamlit 홈·로그인 제거. **제거 전**에 Streamlit 분석 화면의 접근 제어와 기본 진입 화면을 만든다(현재 분석 페이지 등록이 로그인/데모 분기 안에 있음, `dashboard/app.py:21`) | — |

**B1 BFF 계약**
- 토큰: 가입(201)·로그인(200) 응답의 토큰을 **httpOnly·Secure·SameSite=Lax 쿠키로만** 저장, 만료는 API `expires_at`에 맞춤.
- 로그아웃은 API에서 토큰 폐기(204) 후 쿠키 삭제. 탈퇴·세션 만료(401)에도 쿠키 삭제. 비밀번호 변경 시 현재 세션 유지.
- 인증 응답 `Cache-Control: no-store`. 상태 변경 요청(POST/PUT/PATCH/DELETE)은 `Origin` 검증.
- **경로·메서드 허용 목록**만 프록시(리서치 제외). 모델·대시보드 API는 현재 내부망 전제로 토큰을 요구하지 않음 → 공개 BFF 뒤에서 로그인 필요 여부를 정한다(데모는 공개, 실데이터는 로그인 등).
- 전달 보존: `X-Correlation-ID`, 오류 본문 `{code, message, correlation_id}`, 본문 없는 204, PNG 본문·`Content-Type`·`ETag`.
- 화면에 보존할 필드: 포트폴리오·제안 **각각의** 기준일, `model_id`·`artifact_version`, SHAP `unit`, 데모/실데이터 출처.

엔드포인트: OpenAPI 기준 17개. 리서치 2개 제외 15개 — `/health`는 B1, 나머지 14개는 B3–B5. PR마다 연결 체크리스트를 남긴다.

---

## 4. 테스트 계획

| ID | 대상 | 방법 | 언제 |
|---|---|---|---|
| T0 | 계정 스모크 | 직접 기동 + Compose 각각 signup→login→/me→profile | A1 |
| T1 | **전체 서비스 동시 기동** | 합성 산출물 + `sqlite://`로 실제 `create_app()` 기동 → 15개 엔드포인트, 필수 5개 `true`·research `false/not_configured` 확인 | A3 이후 CI 상시 |
| T1c | Compose 스모크 | 이미지·환경변수·볼륨을 거쳐 같은 검사. 헬스체크가 서비스 상태까지 보도록 스크립트화 | A3 |
| T2 | API 단위 | A2 기준일 규칙(키 없음·null·미래 제외·정확 일치·404), P7 null 지표 200, A1 디렉터리 생성 | A1, A2 |
| T3 | 회귀 | `pytest` 전체, `black --check`, `flake8` | 모든 PR |
| T4 | web 단위 | vitest. **Python↔TS 동일 입력 비교**: 3%p 판단, 5%p 드리프트, 프로필 응답 재사용, 질문 순서(공유 JSON 픽스처). BFF: 쿠키↔Bearer, 401 시 쿠키 삭제, Origin 거부, 허용 목록 밖 404, 204·PNG·ETag 전달 | B1, B4 |
| T5 | E2E | Playwright + Compose(api + web, 합성 산출물): 랜딩 → 가입 → 홈 → 첫 답 → 비교 → 이유 → 내 정보 → 로그아웃. 데모·데이터 없음·오래된 자료 경로 | B3–B5 |
| T6 | 시각·모션 | 1440/390px 캡처, reduced-motion 캡처 + **키보드로 marquee 일시정지, reduced-motion에서 애니메이션 미실행 확인** | B2–B4 |
| T7 | 품질 | Lighthouse 성능·접근성 90+, 본문 대비 4.5:1 | B6a |
| T8 | 배포 | 임시 주소에서 Railway Postgres 연결, BFF 경유 가입·로그인·홈 | B6a, 전환 전 |

---

## 5. GitHub 작업 방식 (기존 이슈·PR 컨벤션)

- **통합 브랜치** `develop`. 스택일 때만 앞 PR 브랜치를 base로, 요약에 머지 순서 명시(#147 형식).
- **이슈**: 제목 `feat: …`/`fix: …`(한국어), 라벨 `api`·`dashboard`·`infra`, 본문 `## 요약 / ## 작업 항목 / ## 완료 조건 / ## 사전 합의 필요 / ## 관련 작업`(#138 형식). 상위 추적 이슈 1개 + 단계별 이슈. #61·#138·#149와 연결.
- **브랜치** `feature/#<이슈>-<설명>`, `fix/#<이슈>-<설명>`.
- **커밋** `feat(api): …`, `fix(api): …`, `feat(web): …`, `chore(infra): …` 한국어.
- **PR** `.github/pull_request_template.md`(`## 요약 / ## 변경사항 / ## 검증 / Closes #N`), 검증에 실행 명령과 결과 숫자.
- **작성자 표기 금지**: 커밋·PR·이슈 어디에도 `Co-Authored-By`, "Generated with Claude Code", Codex 등 AI 작업자 표기를 넣지 않는다.

---

## 6. 진행 순서 요약

```
Phase 0 (기준점·#61 합의)
  → A1 (#146 이후)  → A2-api ─┬→ A3 (#61 재사용) → T1/T1c
                              └→ A2-home (#147 위)
  → B1 ─ B2(병행) → B3 → B4(#147 머지 후) → B5 → B6a(임시 배포) → B6b(전환)
```

---

## 7. 위험과 열린 질문

- **실데이터 시점**: #138·#149 이전에는 운영 화면이 데모 상태. 출시 일정과 맞는지.
- **스택 PR 적체**: #143–#147 미머지, #143은 갈라져 있음 → Phase 0에서 먼저 정리.
- **#61과 중복**: 팀원 브랜치와 산출물 코드가 겹침 → 소유자와 합의 필요.
- **공개 BFF 뒤 모델 API 인증 정책**: 현재 무인증 내부 API → 데모/실데이터 접근 범위 결정 필요.
- **Node 서비스 추가**와 **로직 이중화**(Python·TS) → B6b에서 Streamlit 홈 제거로 해소, 장기적으로 질문 순서를 API로.
- **블러·그레인 성능**: 모바일은 헤드라인 블러만, 그레인은 정적 PNG 타일 검토.

---

## 8. v1(`web-motion-ui.md`) 수정 사항

- 랜딩 문구 "15% 하락 한도" → 실제 구현에 맞게 "학습·백테스트에서 낙폭 15% 초과 시 에피소드 종료 기준" 수준으로 정확히 표현(`safeguard.py:51`). 투자 보장처럼 읽히지 않게.
- §5 접근성: reduced-motion·marquee 일시정지는 캡처 외에 **키보드·동작 검증**을 완료 조건으로(T6).
- §7 단계: 6단계 → 3장 B1–B6b로 대체(BFF 계약 B1 고정, B2 범위 축소, 배포 2단계).
- 홈 상태: 3상태 → 5상태(실데이터/데모/준비 중/오래된 자료/현재 비중만), "현재 비중"은 계정 보유가 아님을 명시.

---

## 9. Codex 검토 반영 내역 (2026-11-30, 결론: 수정 후 진행)

| Codex 지적 | 반영 위치 |
|---|---|
| P1 직접 기동과 Compose 구분 | 1장 P1, A1 완료 조건, T0 |
| P2 원인은 경로 설정 부재, #61에 exporter·스모크 존재 | 1장 P2, 결정 4, A3, Phase 0 (Claude가 4c0d9b6 확인) |
| P3 "항상 404" → "해당 분에 관측 없으면 404" | 1장 P3 |
| P4 Railway 장애 단정 불가 | 1장 P4 |
| P5 리서치 추가 의존 조건 | 1장 P5 |
| 누락: `/backtest` null 지표 500 | 1장 P7, A2-api, T2 (Claude가 `app.py:54-56` 확인) |
| #2 null 허용 명시, 로그 기록, `/explain`은 받은 as_of 사용, 클라이언트·데모 인자 | 결정 3, A2 |
| #3 실데이터 입력 계약 | A3 |
| #4 쿠키·로그아웃·no-store·Origin·허용 목록·모델 API 인증 | B1 BFF 계약, 7장 |
| #5 엔드포인트 집계·PNG·204·필드 보존·기준일 분리 | B 표, B1, A2-home |
| #6 기존 실로더 테스트 존재, 동시 기동·Compose·Railway 검증 필요 | 1장 "테스트가 통과한 이유", T1·T1c·T8 |
| #7 A1은 #146 이후, A2 분리, #143 갈라짐 | Phase 0, A1, A2, 6장 |
| 실데이터 표시 조건·현재 비중 의미 | 결정 5, B4, 8장 |
| 임시 주소 검증 후 전환, Streamlit 분석 화면 접근 제어 | B6a·B6b |
| B2는 실제 쓰는 모션부터 | B2 |
| v1 문구·모션 완료 조건, Python↔TS 동일 입력 비교 | 8장, T4, T6 |

Codex 검토 범위: 로컬 Uvicorn·인메모리 ASGI. Compose·Railway·전체 pytest는 미포함. 원격 PR 상태는 조회하지 않음(로컬 Git 이력 기준).

---

## 10. 단일 PR + 로컬 화면 반복 진행안 (Codex 상의 2026-11-30, 3·5장 일부를 대체)

**브랜치·PR**
- `feature/advisor-home`(#147, 분기점 `b5421b7` 기록)에서 새 브랜치. 조기 리뷰가 필요하면 base를 #147로 둔 Draft PR, 최종 base는 `develop`.
- #147이 머지된 뒤: 원래 커밋이 `develop`에 조상으로 들어갔으면 base만 변경. squash/rebase로 SHA가 바뀌었으면 `b5421b7` 이후의 이 PR 커밋만 최신 `develop` 위로 옮긴 뒤 base 변경.
- 완료 조건: 리뷰 diff에 선행 스택 없이 웹 개편 + 합의한 #61 변경만 보인다.
- #143(Railway)과 B6a 배포 실행·B6b 도메인 전환·Streamlit 홈 제거는 PR 밖 후속 작업. `Dockerfile.web`, 프로덕션 빌드, Compose 로컬·CI 스모크는 PR에 포함.

**#61 (4c0d9b6) 가져오기**
- `git apply --check` 결과 `dashboard/ui.py`(`section()` 배지 영역)에서 충돌. app.py·lifecycle.py·schemas.py·dashboard_artifacts.py와 새 파일은 텍스트 충돌 없음.
- exporter·스모크 두 파일만으로는 동작하지 않음(`ArtifactProvenance`, 출처 필드를 응답에서 검증) → 로더·스키마·응답·테스트까지 함께 가져온다. 범위는 4c0d9b6 한 커밋(브랜치 끝의 리서치 커밋 2개 제외).
- `/backtest` null 수정은 이 커밋에서 한 번만. `ui.py`는 #147 배지에 #61 출처 표시를 합친다.
- 작성자 합의 필요(또는 작성자가 통합 부분을 먼저 분리해 머지).

**커밋 순서**
1. `feat(integration)`: #61 통합 + null 회귀
2. `fix(api)`/`feat(api)`: 계정 DB 기본값·의존성, `/optimize` as_of 생략, Streamlit 호환(`api_client.py`, `demo.py`, `home.py`)
3. `chore(dev)`: `scripts/dev.sh`, BFF
4. `feat(web)`: 랜딩·인증 → 홈·모션 → 내 정보
5. `ci`/`docs`
화면 확인은 이 순서를 기다리지 않는다. `dev.sh demo`로 랜딩·홈을 먼저 보고, 가입 → 첫 질문 → 비교 → 이유 펼치기를 실제 API로 한 번 연결한 뒤 모션을 다듬는다.

**`scripts/dev.sh`**
```
./scripts/dev.sh demo      # next dev만, TS 합성 데이터
./scripts/dev.sh api       # uvicorn + next dev, SQLite + 합성 산출물
./scripts/dev.sh fixtures  # 합성 산출물만 새로 생성
```
- 산출물: `artifacts/dev/runs/<id>/api`(번들)에 생성, 성공 시에만 사용할 실행 전환. `artifacts/`는 이미 Git 제외(`.gitignore:28`).
- 환경변수(번들의 `acceptance.json` environment에서 읽어 자식 프로세스에 전달): `API_CHECKPOINT_PATH/_SHA256`, `API_POLICY_MANIFEST/_SHA256`, `API_SHAP_DIR`·`API_SHAP_MANIFEST_SHA256`, `API_BACKTEST_DIR`·`API_BACKTEST_MANIFEST_SHA256`, `API_DASHBOARD_MANIFEST/_SHA256`, `API_DATABASE_URL=sqlite:////<절대경로>/artifacts/dev/accounts.db`(실행 ID 밖이라 계정 유지). Next 서버 `API_BASE_URL=http://127.0.0.1:8000`.
- uvicorn `127.0.0.1:8000 --reload --reload-dir src`, next `localhost:3000`. 시작 전 포트 점유 확인, `/health`에서 필수 서비스 5개 확인 후 주소 출력. Ctrl-C·TERM·자식 실패 시 두 프로세스 그룹 종료 후 `wait`.
- api 모드는 `https://localhost:3000`(Next 로컬 HTTPS)으로 Secure 쿠키·Origin 검증. 루트 `.env`가 섞이지 않게 로컬 설정 격리.
- API 오류 시 TS 데모로 자동 전환하지 않는다(오류를 화면에서 보이게). 합성 자료(2024년 기준)는 API 모드에서도 "합성" 표시. 오래된 자료·현재 비중만·데이터 없음은 재현 가능한 시나리오로 둔다.
- 확인 필요: macOS용 torch 설치 방법(CI는 `2.14.1+cpu`), `npm ci`용 잠금 파일.

**테스트 추가**
- #61 스모크에 계정 흐름, `/optimize` as_of 생략, null 지표 케이스 추가.
- 병합 전: 필수 서비스 5개 true·리서치 미설정, BFF 쿠키·Origin·204·PNG, 데모·API 모드 E2E, 프로덕션 빌드. 1440/390 캡처는 리뷰 체크포인트마다.

**위험**: #147 병합 후 선행 변경이 diff에 다시 섞임, #61 출처 계약 누락, 합성 데이터 화면을 운영 준비 완료로 오판.
