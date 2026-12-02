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

### 실제 파생 산출물을 Compose로 검증

2018 W2 파생 서빙 묶음이 `artifacts/served`에 있으면 검정 1·2를 포함한 새 묶음을 만든다.
원래 묶음은 그대로 사용할 수 있다. 검정 3의 표본 부족 사유는 ANOVA 화면에 표시된다.

```bash
python -m robo_advisor.experiments.derived_serving \
  --bundle artifacts/served --anova-report docs/report --output artifacts/served-with-anova
sed -E 's#^(API_(POLICY_DECISIONS|SHAP_DERIVED|BACKTEST_DIR|DASHBOARD_MANIFEST))=#\1=/app/artifacts/served-with-anova/#' \
  artifacts/served-with-anova/serving.env > artifacts/served-with-anova/compose.env
docker compose --env-file .env --env-file artifacts/served-with-anova/compose.env up --build -d --wait
python scripts/integration_smoke.py --dashboard http://127.0.0.1:8501 --anova
curl --fail --silent --show-error http://127.0.0.1:8000/dashboard/anova
```

새 체크아웃에서는 `.env.example`을 `.env`로 복사한다. Compose 계정 저장소는 컨테이너 경로를
사용하도록 그 파일의 `API_DATABASE_URL`을 `sqlite:////app/state/accounts.db`로 설정한다.
리서치 서비스의 인수 테스트에는 출처가 검증된 코퍼스 manifest와 LLM 설정이 필요하다.
`--research-request`에 실제 질문과 `as_of`를 담은 JSON을 넘기면 접수와 결과 완료 시간을
따로 측정하고, 같은 응답에서 DART 공시와 금융 뉴스 인용을 확인한다.

검증된 리스크 태그 파일을 받으면 기존 묶음에서 새 파생 묶음을 만든다.

```bash
python -m robo_advisor.experiments.derived_serving \
  --bundle artifacts/served-with-anova --risk-tags artifacts/served/research/risk-tags.json \
  --output artifacts/served-with-risk
```

태그 파일은 `RiskTag` 객체의 JSON 배열이나 배열을 `tags`에 담은 JSON 객체다. 실행 기록 `runs`는 내부 증빙으로 보관한다.
새 묶음의 대시보드 해시를 `serving.env`에 다시 고정하며,
태그 가용 시각과 기존 성과·낙폭 지표의 평가 시각을 구분해 표시한다.
VaR·CVaR 게이지 기준은 같은 Test 구간의 월간 동일가중 전략 95% 손실 지표이고,
`--var-limit` 및 `--cvar-limit`으로 양수 손실 비율을 직접 지정할 수 있다.
낙폭 경보는 한도의 90%에 처음 근접하거나 한도에 도달·초과한 시점에 표시한다.
기본 15% 한도에서 근접 기준은 13.5%이며, 이 경보는 백테스트 경로에서 확인한 시점이다.
Compose에서 리서치도 검증하려면 `API_RESEARCH_MANIFEST=/app/artifacts/served/research/manifest.json`과
해당 파일의 `API_RESEARCH_MANIFEST_SHA256`을 환경 파일에 추가한다.

### 코드 검사

```bash
cd web && npm run lint && npm run typecheck && npm test && npm run build
pytest tests/test_advisor_parity.py   # advisor.ts ↔ dashboard/advisor.py 공유 픽스처
```

`dashboard/advisor.py`를 바꾸면 `python -m tests.test_advisor_parity`로 픽스처를 다시 만들고 `web/lib/advisor.ts`도 맞춘다.
