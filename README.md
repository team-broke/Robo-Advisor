# 통합 자율 로보어드바이저

[배포된 대시보드 열기](https://robo-advisor-production.up.railway.app/)

강화학습 기반 동적 자산배분 엔진과 LLM 에이전틱 투자 리서치를 결합한 설명 가능한 포트폴리오 관리 시스템.

리서치 에이전트가 탐지한 위험 이벤트를 리스크 태그로 변환해 강화학습 환경의 관측 공간과 Safe-Guard 모니터링에 반영하여,
"뉴스에서 발견된 리스크가 포트폴리오 비중 조정에 어떻게 반영되는가"를 end-to-end로 추적한다.

## 상태

기존 W2 실데이터 연구 및 2018년 확장 W1·W2 연구의 제출 증빙을 정리했다.
[확장 W1·W2 결과](docs/report/2018-extension.md)

실데이터 리서치는 DART 공시 344건, 한국경제 RSS 150건, 네이버 뉴스 검색 API 1,106건을 사용했다.
자산 질의 12건이 출처 인용과 함께 완료됐으며, 리스크 태그 6개를 모니터에 연결했다.
`POST /research` 접수는 **2–23ms**, LLM 네 단계의 결과 완료는 **8–16초**로 명세의 5초 기준을 넘었다.
태그는 가용 시각을 표시하며 백테스트 지표의 평가일과 구분한다. [실측 기록 #213](https://github.com/team-broke/Robo-Advisor/pull/213)

[제출용 실험 분석 PDF](docs/report/final-report-review-20261203.pdf) · [제출 요구사항 추적표](docs/requirements-traceability.md)

데이터 수집·스냅샷, 누수 방지 전처리, Gymnasium 환경, PPO 학습기, Walk-Forward 재학습,
MVO·동일가중·합성 벤치마크 비교, SHAP, ANOVA, LangGraph 리서치, FastAPI 5개 엔드포인트,
Streamlit 6개 화면, Docker Compose가 `develop`에 병합되어 있다. W2의 실제 학습은 등록된
연구용 입력으로 수행했으며, 원천 데이터의 정식 학습 승인 표시는 `training_approved=false`다.
공식 W1·W2 판정은 [평가 프로토콜](docs/evaluation-protocol.md)을 따른다.

## 시스템 아키텍처

```text
데이터 수집 ─→ 누수 방지 전처리 ─→ Gymnasium 환경 ─→ PPO 학습 ─→ Walk-Forward 백테스트
                                        ↑                              ↓
                              리스크 태그 피처              MVO · 동일가중 · 벤치마크 비교
                                        ↑                              ↓
뉴스/DART 수집 ─→ ChromaDB ─→ LangGraph 리서치        SHAP 해석 · ANOVA 검증
                                                                       ↓
                                                   FastAPI 5 엔드포인트 ─→ Streamlit 6 페이지
```

> 다이어그램 이미지 버전은 구현 완료 후 교체한다.

## 실행 방법

```bash
cp .env.example .env   # API 키 입력
docker compose up --build
```

- 웹: http://localhost:3000 (랜딩·로그인·홈·내 자산·내 정보·대화, [docs/web.md](docs/web.md))
- API: http://localhost:8000 (Swagger UI: `/docs`)
- 대시보드(분석 화면): http://localhost:8501

`artifacts/`, `models/`, `data/`는 API 컨테이너의 `/app` 아래에 읽기 전용으로 마운트된다.
사전 계산 산출물의 경로(컨테이너 기준)와 신뢰 해시는 `.env`의 `API_*` 변수로 지정하고,
지정하지 않은 서비스는 `/health`에서 사유와 함께 미로드로 표시된다. 대시보드 컨테이너는
`robo_advisor` 패키지 없이 `API_BASE_URL`(`http://api:8000`)로만 API에 접근한다.

대시보드는 이메일 회원가입·로그인 뒤에 열린다. 계정 구성은 [docs/accounts.md](docs/accounts.md)를 따른다.

Railway 배포는 [docs/railway-deploy.md](docs/railway-deploy.md)를 따른다.

화면을 보며 개발할 때는 Docker 없이 `./scripts/dev.sh`로 API(SQLite)와 웹을 함께 띄운다.
자세한 내용은 [docs/web.md](docs/web.md)에 있다.
띄운 상태에서 `python scripts/integration_smoke.py`를 실행하면 API·웹 BFF를 실제 서빙 묶음으로 끝까지 호출한다
(결정·SHAP·백테스트·대시보드·계정 수명주기·쿠키 세션·출처 검사). 테스트 계정은 만들고 지운다.
`--dashboard http://127.0.0.1:8501`로 Streamlit 상태를, `--chat`으로 대화(LLM) 호출까지 확인한다.

WSL Ubuntu의 NVIDIA GPU 학습 PC에서는 Python 3.10 venv를 활성화한 뒤
`bash scripts/install_cuda_torch.sh`를 실행한다. 먼저 `requirements.txt`를 설치하고,
그 파일의 torch 고정 버전을 `torch==<버전>+<cuda>`로 지정해 CUDA 인덱스에서 교체한다.
의존성 해석을 유지해 빠진 NVIDIA 런타임 패키지를 설치하고, 이미 만족된 의존성은 재설치하지 않는다.
기본값은 `cu130`이며 `--cuda cu128` 또는 `TORCH_CUDA_VARIANT=cu128`로 변경한다.
`--dry-run`은 설치·GPU 검사 없이 명령을 확인한다. 실제 실행은 torch 버전·CUDA 가용성·
장치 이름을 출력하고, CUDA를 사용할 수 없거나 요청한 휠 버전과 다르면 실패한다.

## 확정된 설계 결정

| 항목 | 확정값 |
|---|---|
| 자산 유니버스 | 국내 ETF + 해외 ETF 혼합 (12개 목표) |
| 거래일 정합 | 국내·해외 거래일 교집합 + 해외 종가 1일 래그 |
| 기준 통화 | KRW (해외분 USD/KRW 환산), 환헤지 비교본 병행 |
| 판정 벤치마크 | KOSPI / S&P500(KRW 환산) 50:50 합성 지수 |
| 강화학습 | PPO (Stable-Baselines3), 최소 100,000 스텝 |
| 백테스트 | Walk-Forward rolling 4년 학습 → 1년 테스트, 최소 2개 윈도우 |
| `/research` 응답 | 캐시 적중은 동기 5초 이내, 신규 리서치는 비동기 job |

## 보상 함수 설계 근거

세 보상 함수는 같은 포트폴리오 궤적에 적용하고, 보상 수식만 바꿔 비교한다
([`rewards.py`](src/robo_advisor/rl/rewards.py)). $r_t$는 거래 비용(수수료 0.015% + 슬리피지 0.05%,
회전율 기준)을 차감한 일별 포트폴리오 로그수익률이다.

| 변형 | 수식 | 의도 | 예상되는 약점 |
|---|---|---|---|
| `return` | $r_t$ | 기준선. 가장 단순한 목표로 학습이 되는지 확인한다 | 변동성·낙폭을 고려하지 않아 위험한 집중 투자를 학습할 수 있다 |
| `sharpe` | $r_t / \max(\sigma_t, 10^{-8})$ | 위험 대비 수익을 매 스텝 보상한다 | $\sigma_t$가 작은 구간에서 보상 크기가 커져 학습이 불안정할 수 있다 |
| `mdd_penalty` | $r_t - \lambda \cdot MDD_t$ | 고점 대비 낙폭을 직접 벌점으로 주어 Safe-Guard(MDD 15%)에 걸리기 전에 위험을 줄이게 한다 | λ가 크면 현금·채권 위주의 소극적 정책으로 수렴할 수 있다 |

설계 선택의 근거는 다음과 같다.

- **로그수익률 사용.** 로그수익률은 시간에 대해 더해지므로, `return` 보상의 에피소드 합이
  곧 누적 로그수익률이다. 세 변형 모두 같은 $r_t$를 출발점으로 삼아 비교 기준을 맞췄다.
- **$\sigma_t$는 직전 최대 20개 관측, 모집단 표준편차, 연율화하지 않음.** 현재 $r_t$는 $\sigma_t$ 계산에서
  제외해 해당 시점 이전에 알 수 있는 변동성만 쓴다. 이전 관측이 2개 미만이면 보상은 0이다.
  창 길이 20은 기본 관측 lookback(`config/training.yaml`의 `lookback: 20`)과 같지만 코드에 고정되어 있어,
  lookback을 바꿔도 따라 바뀌지 않는다.
- **$MDD_t$는 누적 최대 낙폭이 아니라 현재 고점 대비 낙폭이다.** 누적 최대값을 쓰면 한 번 깊게
  빠진 뒤에는 회복해도 벌점이 줄지 않아, 회복 행동을 보상하지 못한다.
- **Safe-Guard는 보상이 아니라 종료 조건이다.** NAV 기준 낙폭이 15%를 넘으면 학습 에피소드를 끝낸다.
  비교 백테스트에서는 모든 전략을 끝까지 평가하고 15%를 처음 넘긴 날짜만 따로 보고한다.

**λ 선택 절차** ([평가 프로토콜](docs/evaluation-protocol.md) 6절). `mdd_penalty`의 λ ∈ {0.5, 1.0, 2.0}을
seed 42 하나로 학습하고, 학습 구간 마지막 1년인 **검증 구간**의 샤프비율로 하나를 고른다.
테스트 구간 결과로 λ를 고르지 않는다. 본실험은 `return`·`sharpe`·선택된 λ의 `mdd_penalty`
3종 × seed 42–46 × 2개 윈도우(30회)이며, 세 보상의 학습 스텝은 같게 둔다.

기존 W2 연구에서는 세 보상 중 `mdd_penalty`의 Test 평균 Sharpe가 가장 높았다.
별도 λ 탐색에서는 공식 후보 0.5·1.0·2.0 중 λ=1.0의 Validation Sharpe가 가장 높았다.
2018년 확장 연구의 보상 선택은 Validation 기준으로 `sharpe`였다.
[보상·λ·관측 기간 비교](docs/report/final-requirements-evidence.md)

## 성능 지표 요약

기존 W2 `return` 연구에서 PPO의 seed 3개 평균 Sharpe는 1.503, 월간 동일가중은 1.520,
KOSPI·S&P 500(KRW) 50:50은 2.312였다. 세 seed의 평가 전이 232개를 벤치마크와 대조해
PPO 평균 연율 Alpha −4.05%, Beta 0.5185, Information Ratio −2.2010을 산출했다.
동일가중 대비 Sharpe +0.2와 시장 대비 Sharpe +0.2·누적수익률 +10%p에 미달했다.
[12개 성과지표와 2018년 확장 연구 비교](docs/report/final-requirements-evidence.md)

2026년 추가 홀드아웃(11월 30일까지 216개 전이)에서는 데이터 수집 전에 고정한 PPO가
월간 동일가중 대비 Sharpe **+1.233**, 시장 대비 누적수익률 **+17.28%p**로 두 과제 성능 기준을 넘었다.
같은 기간 PPO는 월간 결정 11회 모두 MVO 배분을 선택했다. 동일 체결·가드 조건의 MVO와 일별 수익률이 일치했다.
공식 W1·W2 rolling·5-seed 판정은 별도로 남아 있다.

같은 상대 추세 PPO를 10만 스텝으로 다시 학습했다(#224). 선택 체크포인트가 10만 스텝인 seed 42 모델은
2026 보류 구간에서 Sharpe **1.399**, 동일가중 대비 **+1.33**, 시장 대비 누적수익률 **+19.3%p**였다.
11번 결정 중 8번은 MVO 모드였고, 9–11월에 다른 모드를 골랐다. 2018–2023 워크포워드 세 창은 목표에 미달했다.
2026-12-03부터 이 모델이 서비스 모델이다. [상세 결과](docs/report/w2-relative-trend-100k.md)
[홀드아웃과 2001–2026년 평가 범위](docs/report/final-requirements-evidence.md#8-고정-ppo의-2026년-홀드아웃) · [API·웹·Streamlit 연구 모드 서빙과 인수 결과](docs/web.md#고정-ppo-홀드아웃의-제품-서빙)

2018년 확장 `sharpe` 연구의 PPO 평균 Alpha는 W1 +5.60%, W2 −3.79%였다.
두 창의 12개 지표는 #191 공개 수치와 대조했고, 학습 PC에서 등록 테이프·벤치마크·일별 원장을 사용해 재산출했다.
[윈도우별 12개 지표와 성과·위험 비교 그래프](docs/report/2018-extension.md#3-시장-벤치마크-비교)

기존 W2 SHAP의 [Summary](docs/report/figures/fig6-shap-top-features.png)는 13개 정책 출력의
평균 절대 기여를 보여준다. [SPY Force Plot](docs/report/figures/w2-spy-shap-force.png)은
첫 Test 결정에서 정책 logit의 기준값과 기여를 보여준다.
[확장 W2 SPY 기여도](docs/report/figures/w2-2018-spy-shap-force.png)는 이전 서비스 모델(seed 2024 체크포인트)을 설명한다.
현재 서비스 모델의 SHAP은 모드 확률로 가중한 목표 비중 단위다. 추세 50.8%, 상대추세 21.4%, 위험 14.6% 순이다([상세](docs/report/w2-relative-trend-100k.md#7-shap)).

## ANOVA 검증 결과 요약

W2 연구에서 보상별 One-way는 p=0.554, 전략별 One-way는 p=0.892였다.
W2 단독으로는 하락 블록이 1개여서 전략×시장 국면 Two-way ANOVA를 수행할 수 없었다([기존 결과](docs/report/w2-results.md#7-anova)).

2018년 확장 연구는 하락장 2022년을 Test로 하는 W0 창을 추가해(#215) 세 창(W0·W1·W2)으로 검정 1·2·3을 모두 수행했다.
보상별 p=0.998, 전략별 p=0.481로 유의하지 않았다. 전략×국면 Two-way에서는 **국면 효과만 유의**했고
(F=5.72, p=0.005, η²=0.110, Tukey 상승–횡보 p=0.005), 전략(p=0.457)과 상호작용(p=0.847)은 유의하지 않았다.
세 검정의 표·그림은 Streamlit ANOVA 화면에서 조회할 수 있다. [상세](docs/report/2018-extension.md#4-anova)
묶음 준비와 Compose 실행 절차는 [실제 파생 산출물 서빙](docs/web.md#실제-파생-산출물을-compose로-검증)에서 확인할 수 있다.

## 에러 분석 및 개선 방향

실험 성과의 한계는 [제출 증빙](docs/report/final-requirements-evidence.md)에 정리했다.
원천 데이터 감사에서 확인한 주요 문제는 다음과 같다.

| 문제 | 영향 | 현재 처리 |
|---|---|---|
| Yahoo USD/KRW(`KRW=X`)의 OHLC 모순 156일, 가격 전체 결측 4일 (2019-09–2025) | USD 자산의 원화 환산 가격과 수익률, 그 위의 RSI·MACD까지 오류가 전파될 수 있다 | 스냅샷 `failed`, 학습 차단. 벤치마크 FX는 ALFRED DEXKOUS를 본 결과로, SMBS 매매기준율을 민감도로 쓴다 ([원천 품질 보고서](docs/source-quality-report.md)) |
| KOSPI 2022-01-03, 2022-05-09 결측 | 해당 날짜와 다음 평가일의 벤치마크 수익률을 계산할 수 없다 | 가격 보간 없이 해당 평가일을 전 전략에서 제외하고 사유를 기록한다 ([벤치마크 감사](docs/benchmark-data-validation.md)) |
| yfinance는 비공식 API라 같은 요청이 다른 값을 줄 수 있다 | 실험 간 숫자 차이의 원인을 추적할 수 없다 | 원천을 SHA-256 manifest가 있는 불변 스냅샷으로 저장하고, 새 스냅샷은 이전 manifest와 비교한다 ([스냅샷](docs/data-snapshot.md)) |
| 원천 데이터의 당시 공개 시각 증빙 부족 | 평가 시각에 실제로 알 수 있던 값인지 보장할 수 없다 | `unverified`로 표기하고, 해외 종가 1일 래그와 15:30 KST 평가 시각으로 보수적으로 맞춘다 |

개선 방향은 FX 원천을 OHLC 검증을 통과하는 공식 고시 환율로 교체하고, 결측일의 공식 종가를
확보해 제외일을 줄이는 것이다.

## 기술 스택

Python 3.10 · Gymnasium · Stable-Baselines3 · SHAP · scipy · LangChain · LangGraph · ChromaDB · FastAPI · Streamlit · Docker

## Disclaimer

이 저장소는 **교육 및 연구 목적**으로 작성되었다.
포함된 모든 분석, 포트폴리오 비중, 리서치 리포트는 투자 자문이나 투자 권유가 아니며,
실제 투자 판단과 그 결과에 대한 책임은 전적으로 이용자 본인에게 있다.
과거 백테스트 성과는 미래 수익을 보장하지 않는다.
수집된 시장 데이터와 뉴스 데이터는 각 제공처의 이용약관에 따라 비상업적 목적으로만 사용하며 재배포하지 않는다.
