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

## 고정 PPO 홀드아웃의 제품 서빙

고정 정책을 표준 API와 Next.js·Streamlit에서 **과거 연구 모드**로 조회할 수 있다. 이 모드에서는 사용자 포트폴리오를 바꾸라는 안내 대신 평가 시각과 과거 목표 비중을 보여준다. 현재 서비스 설정은 운영자가 아래 변수로 전환할 때 적용된다.

### 학습 전용 로컬 PC에서 서빙 번들 내보내기

[홀드아웃 재현 단계](report/final-requirements-evidence.md#8-고정-ppo의-2026년-홀드아웃)의 변수와 비공개 원장을 사용한다. 익스포터는 체크포인트·평가 계획·원천 해시와 일별 수익률을 검증한다.

```bash
python -m scripts.export_frozen_holdout_serving \
  "$FREEZE" "$CHECKPOINT" "$PREFLIGHT" "$RUN/2026-sources" "$INDEXES" \
  "$RUN/holdout-2026" "$RUN/run-trend-01/2025-replay/summary.json" \
  "$RUN/served-frozen-2026" --anova-report docs/report \
  --risk-tags "$RUN/research-risk-tags.json"
```

정책·관측·일별 원장 파일은 연구 폴더에 둔다. 배포에는 생성된 파생 번들만 사용한다. SHAP는 2024년 검증 관측을 배경으로 하고, 해당 시각의 후보 포트폴리오와 체결 규칙을 고정한 상태에서 여섯 개 관측 그룹을 비교한다. 가드 현금 전환은 별도 기여도로 기록한다. ANOVA는 기존 W0·W1·W2 연구의 세 검정을 표시한다. 2026년 고정 정책의 입력에 실뉴스 태그를 추가하지 않았으며, 연결한 태그는 가용 시각과 함께 리스크 모니터에 표시한다.

### 읽기 전용 번들로 API·웹·Streamlit 시작

번들을 배포 호스트의 `artifacts/served-frozen-2026`에 배치한다. Compose VM의 공유 폴더에 번들을 두거나, 공유된 절대 경로를 `ROBO_ARTIFACTS_DIR`로 지정한다.

```bash
sed -E 's#^(API_(POLICY_DECISIONS|SHAP_DERIVED|BACKTEST_DIR|DASHBOARD_MANIFEST))=#\1=/app/artifacts/served-frozen-2026/#' \
  artifacts/served-frozen-2026/serving.env > artifacts/frozen-compose.env
printf '\nROBO_BIND_ADDRESS=127.0.0.1\nAPI_REQUIRE_FROZEN_SERVING=true\nAPI_REQUIRE_RESEARCH=true\nAPI_RESEARCH_ISSUER_ROUTING=true\n' >> artifacts/frozen-compose.env
docker compose --env-file .env --env-file artifacts/frozen-compose.env up -d --build --wait
```

`.env`에는 기존 리서치 코퍼스 경로·해시와 제공자 설정을 넣는다. `/ready`는 필수 번들이 비었거나 정책·SHAP·백테스트·대시보드의 모델 ID가 다르면 503을 반환한다. 리서치가 필수인 환경에서는 리서치 색인 로드도 확인한다. 정확한 기업명이 있거나 등록 티커로 식별된 요청은 시점이 확인된 공시와 뉴스에서 바로 인용 후보를 찾는다. 정확한 기업과 두 출처 유형을 확인한 요청은 짧은 단일 합성을 시도한다. 합성이 지연되거나 인용 검증에 실패하면 `evidence_excerpt`로 표시한 원문 근거만 반환한다. 기업을 식별할 수 없거나 출처 유형이 부족하면 기존 에이전트 경로로 처리한다. 응답 시간 보고는 원문 근거와 완료된 투자 보고서를 구분한다. Streamlit의 상세 리포트 선택 또는 API의 `detailed: true`는 공시·뉴스 근거가 확인되면 전체 합성을 실행한다. 추가 검색이 필요한 경우 기본 에이전트 경로를 사용한다. 두 모드는 비동기로 실행하고 캐시를 분리한다.

```bash
python -m scripts.smoke_frozen_holdout_serving \
  config/experiments/w2-relative-trend-2026-holdout.json
```

실제 리서치까지 확인할 때는 `--research-request`로 질의·시각 JSON을, `--research-documents`로 승인된 코퍼스의 로컬 JSONL 경로를 지정한다. 스모크는 응답 인용의 문서 ID를 로드한 코퍼스와 대조한다. 포트폴리오 목표 비중 조회, 설명, 백테스트 응답 시간은 각각 30회 측정한다.

### 인수 검사 결과

2026-12-03 격리 Compose에서 API·Next.js·Streamlit의 스모크 41개가 통과했다. 관련 Python 테스트 162개와 웹 테스트 88개가 통과했다. 같은 모델 ID로 조회한 현금 목표 비중과 SHAP 합계를 대조했고, 가드 이벤트·리서치 태그·기존 ANOVA 3종을 화면 API에서 확인했다.

`/optimize`, `/explain`, `/backtest`는 각각 30회 측정에서 최대 5초 미만이었다. 삼성전자 빠른 모드의 미캐시 표본은 공시·뉴스 인용을 포함한 합성 응답을 3.66초에 완료했다. 상세 모드는 공시·뉴스 인용을 포함한 리포트를 10.33초에 완료했다. 상세 리포트에 5초 보장을 적용할 수 없다. [인수 검사 원본 집계](report/w2-frozen-serving-acceptance.json)
