# 웹 프런트 (`web/`)

사용자 화면(랜딩·로그인·홈·내 자산·내 정보·대화)은 Next.js 15로 만든 `web/`가 맡고,
Streamlit `dashboard/`는 분석 화면용으로 남는다. 계획과 결정 근거는
[plans/web-redesign-master-plan.md](plans/web-redesign-master-plan.md)를 따른다.

## 로컬 개발

```bash
./scripts/dev.sh        # API(uvicorn --reload, SQLite) + 웹(next dev), http://localhost:3000
```

- 데모 데이터는 없다. 화면의 숫자는 모두 API가 서빙하는 엔진 산출물(파생 결과)이고, 연결되지 않은
  서비스는 '준비 중'으로 보인다. 학습 결과를 연결하는 방법은 [train-pc-w2.md](train-pc-w2.md) 6절을 따른다.

- 루트 `.env`는 섞이지 않는다. API는 `artifacts/dev`에서 실행되고 계정 DB(`artifacts/dev/accounts.db`)와
  `.env`의 `LLM_*` 값만 받는다. 키는 출력하지 않는다.
- 개발 서버는 `web/.next-dev`, 빌드는 `web/.next`를 쓴다. 다른 개발 서버를 더 띄울 때는
  `NEXT_DIST_DIR=.next-test WEB_PORT=3001 API_PORT=8001 ./scripts/dev.sh`처럼 폴더와 포트를 바꾼다.
- Ctrl-C 한 번으로 API와 웹을 함께 종료한다.

## 화면

| 경로 | 내용 | 로그인 |
|---|---|---|
| `/` | 랜딩(블러 등장, 그레인 패널 확장, 벤토 미리보기). 카드는 서버에서 읽은 공개 엔진 결과 | 불필요 |
| `/login`, `/signup` | 이메일 로그인·가입 | 불필요 |
| `/app` | 판단 한 줄 → 조정안 비교 → 왜 이렇게 제안했나요, 오른쪽 가이드 질문·대화 | 필요 |
| `/app/portfolio` | 12자산·현금 평가금액 입력, 비중 미리보기 | 필요 |
| `/app/account` | 이름, 투자 성향 진단, 비밀번호 변경, 탈퇴 | 필요 |

홈의 '현재 비중'은 로그인 사용자가 입력한 보유 자산이고, 입력 전에는 엔진 기준 포트폴리오를 그렇다고 밝히고 보여 준다.
비중 제안은 항상 엔진(`/optimize`, 기준일 생략 시 최신 관측) 결과이며 가이드 답변·투자 성향은 비중을 바꾸지 않는다.

## BFF와 인증

브라우저는 같은 출처의 `/api/*`만 부른다(`web/app/api/[...path]/route.ts`).

- 허용 목록 19개만 FastAPI(`API_BASE_URL`)로 넘긴다. 리서치는 열지 않는다.
- 로그인·가입 응답의 토큰은 본문에서 빼고 `httpOnly`·`SameSite=Lax` 쿠키(배포 시 `Secure`)로만 둔다.
- 상태를 바꾸는 요청은 `Origin`(없으면 `Referer`)이 같은 출처여야 한다. 프록시 뒤에서는 `WEB_ORIGIN`으로 고정할 수 있다.
- 로그아웃·탈퇴·401이면 쿠키를 지운다. 인증·계정·대화 응답은 `no-store`.
- API에 CORS를 열지 않는다.

## 대화(POST /chat)

- `.env`에 `LLM_PROVIDER`·`LLM_MODEL`·`LLM_API_KEY`·`LLM_BASE_URL`이 있으면 켜진다(`/health`의 `chat`).
- 근거는 내 보유 비중, 엔진 최신 제안과 차이(%p), 투자 성향, 가이드 답뿐이다. 원화 금액은 모델에 보내지 않는다.
- 대화 원문은 저장·로그하지 않고, 사용자당 10분 20회로 제한한다.

## 검사

```bash
cd web && npm run lint && npm run typecheck && npm test && npm run build
pytest tests/test_advisor_parity.py   # advisor.ts ↔ dashboard/advisor.py 공유 픽스처
```

`dashboard/advisor.py`를 바꾸면 `python -m tests.test_advisor_parity`로 픽스처를 다시 만들고 `web/lib/advisor.ts`도 맞춘다.
