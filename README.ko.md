<p align="center">
  <img src="docs/assets/logo.svg" width="96" alt="Robo-Advisor 로고" />
</p>

<h1 align="center">Robo-Advisor · 통합 자율 로보어드바이저</h1>
<p align="center"><strong>지금 비중을 바꿔야 할지, 이유와 함께 먼저 알려드려요.</strong><br/>강화학습 자산배분 엔진과 LLM 에이전틱 리서치를 결합한 설명 가능한 포트폴리오 관리 서비스</p>

<p align="center"><a href="README.md">English</a> · <strong>한국어</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python%203.10-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10" />
  <img src="https://img.shields.io/badge/Stable--Baselines3%20PPO-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="Stable--Baselines3 PPO" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Next.js%2015-111111?style=flat-square&logo=nextdotjs&logoColor=white" alt="Next.js 15" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square&logo=langchain&logoColor=white" alt="LangGraph" />
  <img src="https://img.shields.io/badge/Claude%20Haiku-D97757?style=flat-square&logo=claude&logoColor=white" alt="Claude Haiku" />
  <img src="https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white" alt="PostgreSQL" />
  <img src="https://img.shields.io/badge/Railway-0B0D0E?style=flat-square&logo=railway&logoColor=white" alt="Railway" />
</p>

<p align="center">
  <a href="https://robo-advisor-production.up.railway.app/"><strong>서비스 열기</strong></a> ·
  <a href="https://robo-advisor-dashboard.up.railway.app/">분석 대시보드</a> ·
  <a href="docs/report/final-report-review-20261203.pdf">제출 PDF</a> ·
  <a href="#시스템-아키텍처">아키텍처</a> ·
  <a href="#핵심-결과">핵심 결과</a> ·
  <a href="#tech-stack">기술 스택</a> ·
  <a href="#team">팀</a> ·
  <a href="#과제-요구사항-충족-현황">요구사항</a>
</p>

---

## 서비스 소개

자산배분 엔진의 제안을 **지금 내 비중과 나란히 비교**하고, 바꾸면 감수해야 할 점과 그 근거를 함께 보여줍니다. 결정은 사용자가 직접 하고, 서비스는 매매를 실행하지 않습니다.

<a href="docs/assets/web-landing.png"><img src="docs/assets/web-landing.png" width="100%" alt="비중 제안과 서비스 이용 흐름을 소개하는 랜딩 화면" /></a>

| 개요 | 조정안 비교 | 성과·위험 |
| :---: | :---: | :---: |
| <a href="docs/assets/web-overview.png"><img src="docs/assets/web-overview.png" width="100%" alt="데모 포트폴리오 구성, 가이드 답변, 엔진 비중 제안이 보이는 개요" /></a> | <a href="docs/assets/web-compare.png"><img src="docs/assets/web-compare.png" width="100%" alt="자산별 현재 비중과 엔진 제안, 변화 폭 및 감수할 점을 펼친 비교표" /></a> | <a href="docs/assets/web-performance.png"><img src="docs/assets/web-performance.png" width="100%" alt="PPO 누적 수익, 전략 비교, 위험 지표와 통계 검정 화면" /></a> |

[전체 서비스 화면 보기](#서비스-화면-갤러리)

| 기능 | 내용 |
| :--- | :--- |
| 비중 제안 | 매월 첫 결정일에 PPO 정책이 6개 배분 모드 중 하나를 골라 11개 ETF와 현금의 목표 비중을 냅니다. 3%p 이상 달라지는 자산이 있으면 조정안을, 제안보다 5%p 이상 많이 가진 자산이 있으면 알림을 먼저 보여줍니다. |
| 근거 설명 | KernelSHAP으로 어떤 신호(추세·상대추세·변동성·낙폭)가 비중을 움직였는지 자산별로 보여줍니다. |
| 성과 비교 | PPO·월간 MVO·월간 동일가중·KOSPI/S&P 500 50:50의 12개 지표와 누적 수익 곡선을 같은 체결 규칙으로 비교합니다. |
| 리서치 | DART 공시·네이버 뉴스·한국경제 RSS를 근거로 LangGraph 에이전트가 계획 → 검색 → 검증 → 종합하고, 모든 주장에 출처를 답니다. |
| 위험 모니터 | VaR·CVaR 95%, 고점 대비 낙폭, Safe-Guard(MDD 15%) 상태와 뉴스 기반 리스크 태그를 보여줍니다. |
| 대화 | 내 보유 비중과 엔진 제안만 근거로 답하는 로보어드바이저 대화(Claude Haiku). |

## 시스템 아키텍처

> README 필수 항목 2 · 시스템 아키텍처 다이어그램

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.png" />
    <img src="docs/assets/architecture.png" width="100%" alt="Robo-Advisor 아키텍처: 사용자가 Railway의 Next.js 웹과 Streamlit 대시보드에 접속하고, 둘 다 FastAPI를 호출한다. FastAPI는 PostgreSQL, 서빙 묶음, ChromaDB를 쓰고 COPA 게이트웨이로 Claude Haiku를 부른다. DART·네이버 뉴스·한국경제 RSS가 ChromaDB에 색인되고, 학습 PC의 PyTorch·SB3 PPO·SHAP 결과가 서빙 묶음으로 배포된다." />
  </picture>
</p>

- **학습과 서빙 분리:** PPO 학습·SHAP 계산은 학습 PC(WSL2, CUDA)에서만 합니다. 운영 API는 체크포인트 대신 결정 표·SHAP 기여도·지표만 담은 **서빙 묶음**을 SHA-256으로 검증해 읽습니다. 요청 경로에서 학습이나 SHAP 재계산은 하지 않습니다.
- **같은 API, 두 화면:** Next.js 웹은 같은 출처 BFF로만 API를 부르고 세션 토큰은 httpOnly 쿠키에 둡니다. Streamlit 분석 대시보드(8개 화면)도 같은 FastAPI를 씁니다.
- **근거 있는 리서치:** 수집 문서는 제목·300자 요약·원문 링크·가용 시각만 저장합니다. 에이전트는 질문 시점에 이미 공개된 문서만 근거로 씁니다.

<sub>아키텍처 그림은 <a href="https://github.com/wp230/stack-diagram">stack-diagram</a>으로 작성했습니다. HTML 원본은 <a href="docs/assets">docs/assets</a>에 있습니다.</sub>

## 핵심 결과

서비스 모델은 **상대 추세 PPO(10만 스텝, seed 42)** 입니다. 재학습·조정 없이 평가한 2026년 1–11월 보류 구간 결과입니다.

| 전략 | Sharpe | 누적수익률 | MDD |
| :--- | ---: | ---: | ---: |
| **PPO (서비스 모델)** | **1.399** | **+30.6%** | 15.2% |
| 월간 MVO | 0.752 | +15.3% | 27.7% |
| 월간 동일가중 | 0.071 | −0.3% | 22.9% |
| KOSPI·S&P 500(KRW) 50:50 | 0.542 | +11.2% | 34.5% |

- 성능 목표(동일가중 대비 Sharpe +0.2, 시장 대비 누적수익률 +10%p)를 2026 단독 **+1.33 / +19.3%p**, 두 테스트 창(2025·2026) 2년 **+1.32 / +43.4%p**, seed 5개 평균 **+0.93 / +30.0%p**로 달성했습니다.
- 2018–2023 워크포워드 세 창은 목표에 미달했고, 11번 결정 중 8번이 MVO 모드였습니다. 한계와 근거는 [상세 결과](docs/report/w2-relative-trend-100k.md)와 [제출 PDF](docs/report/final-report-review-20261203.pdf)에 적었습니다.
- 리서치 코퍼스는 DART 344건, 한국경제 RSS 150건, 네이버 뉴스 1,106건입니다. 신규 리서치는 접수 4–28ms, 완료 중앙값 **3.9초**입니다. 빠른 답변이 부족하면 정밀 경로로 자동 재실행해 12개 질문 중 11개가 출처와 함께 완료됐습니다([#237](https://github.com/team-broke/Robo-Advisor/pull/237)).

## Tech Stack

| 영역 | 기술 | 적용 내용 |
| :--- | :--- | :--- |
| **강화학습** | <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" /> <img src="https://img.shields.io/badge/Stable--Baselines3%202.3-1F6FEB?style=flat-square" alt="Stable--Baselines3 2.3" /> <img src="https://img.shields.io/badge/Gymnasium-0081A5?style=flat-square" alt="Gymnasium" /> | 다음 시가 체결·비용 반영 환경, 월간 모드 선택 PPO, Safe-Guard(MDD 15%), 워크포워드와 2026 보류 구간 평가 |
| **해석·검정** | <img src="https://img.shields.io/badge/SHAP-8E44AD?style=flat-square" alt="SHAP" /> <img src="https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white" alt="SciPy" /> <img src="https://img.shields.io/badge/statsmodels-4051B5?style=flat-square" alt="statsmodels" /> | KernelSHAP 목표 비중 기여도, 12개 성과지표, One-way·Two-way ANOVA와 Tukey |
| **리서치** | <img src="https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square&logo=langchain&logoColor=white" alt="LangGraph" /> <img src="https://img.shields.io/badge/ChromaDB-FF6446?style=flat-square" alt="ChromaDB" /> <img src="https://img.shields.io/badge/Claude%20Haiku-D97757?style=flat-square&logo=claude&logoColor=white" alt="Claude Haiku" /> | 계획·검색·검증·종합 에이전트, 시점 필터 벡터 검색, 인용 필수 주장, 리스크 태그 |
| **Backend** | <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" /> <img src="https://img.shields.io/badge/Pydantic-E92063?style=flat-square&logo=pydantic&logoColor=white" alt="Pydantic" /> <img src="https://img.shields.io/badge/SQLAlchemy%202.0-D71F00?style=flat-square&logo=sqlalchemy&logoColor=white" alt="SQLAlchemy 2.0" /> <img src="https://img.shields.io/badge/PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white" alt="PostgreSQL" /> | 결정·설명·백테스트·대시보드·리서치·계정·대화 API, 서빙 묶음 SHA-256 검증, 비동기 리서치 job |
| **Web** | <img src="https://img.shields.io/badge/Next.js%2015-111111?style=flat-square&logo=nextdotjs&logoColor=white" alt="Next.js 15" /> <img src="https://img.shields.io/badge/React%2019-149ECA?style=flat-square&logo=react&logoColor=white" alt="React 19" /> <img src="https://img.shields.io/badge/Tailwind%20CSS%204-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white" alt="Tailwind CSS 4" /> <img src="https://img.shields.io/badge/Motion-111111?style=flat-square" alt="Motion" /> | 같은 출처 BFF, httpOnly 세션 쿠키, 개요·리서치·대화·내 자산 화면 |
| **Dashboard** | <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" /> | 홈·포트폴리오·RL 성과·SHAP·리서치·ANOVA·위험 모니터·계정 8개 화면 |
| **Infra · Quality** | <img src="https://img.shields.io/badge/Railway-0B0D0E?style=flat-square&logo=railway&logoColor=white" alt="Railway" /> <img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker" /> <img src="https://img.shields.io/badge/GitHub%20Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white" alt="GitHub Actions" /> <img src="https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest" /> <img src="https://img.shields.io/badge/Vitest-6E9F18?style=flat-square&logo=vitest&logoColor=white" alt="Vitest" /> | api·dashboard·web 3개 이미지, 린트·테스트·이미지 빌드 CI, 누수 검증 필수 체크 |

## Team

| 포지션 | 팀원 | 담당 |
| :--- | :--- | :--- |
| **팀장 · API · 분석** | 남정현 [@NamJungHyeon](https://github.com/NamJungHyeon) | FastAPI 엔드포인트, MVO 백테스트, ANOVA 표본, PPO 설명 래퍼 |
| **ML · 백엔드 · 통합** | 정빈 [@b0e2](https://github.com/b0e2) | RL 환경·PPO·백테스트, SHAP·ANOVA, 리서치 에이전트, 웹·배포, 서비스 모델 |
| **데이터 · 강화학습** | 동환 [@senakim7](https://github.com/senakim7) | 데이터 수집·전처리·감사, 12자산 PPO, 통합 백테스트 |
| **데이터 품질 · 문서** | [@hayohiyo666-collab](https://github.com/hayohiyo666-collab) | 도메인 스키마, 검증·회귀 테스트, 요구사항 추적표, PDF 초안 |

## 과제 요구사항 충족 현황

2026-12-03 기준입니다. 근거 문서와 PR은 [요구사항 추적표](docs/requirements-traceability.md)와 [제출 증빙](docs/report/final-requirements-evidence.md)에 있습니다.

| 요구사항 | 상태 | 근거 | 남은 범위 |
| :--- | :---: | :--- | :--- |
| FR-01·02 데이터 수집·전처리 | ✅ | 12개 ETF·환율·지수 자동 수집, 불변 스냅샷, 로그수익률·RSI·MACD, Train 전용 정규화, 누수 검증 CI | 수정주가 대신 가격 기준(price-only) 수익률 사용을 한계로 명시 |
| FR-03 RL 환경 | ✅ | 다음 시가 체결, 수수료 0.015%·슬리피지 0.05%, MDD 15% Safe-Guard | – |
| FR-04 PPO·보상 3종 | ✅ | return·sharpe·mdd_penalty 비교, λ 0.5·1.0·2.0, 관측 기간 20·40·60일, 서비스 모델 10만 스텝 | – |
| FR-05 Walk-Forward 백테스트·12개 지표 | ✅ | 기존 W2, 확장 W0·W1·W2, 상대 추세 4개 창과 2026 보류 구간의 12개 지표 | 공식 4년 rolling·seed 5개 판정은 미수행 |
| FR-06 MVO 비교 | ✅ | 월간 롤링 Markowitz와 실패 대체 정책, 같은 체결 규칙으로 비교 | – |
| 성능 목표 | ✅ | 평가 프로토콜대로 seed 42–46 평균, 두 테스트 창(2025·2026) 2년: 동일가중 대비 Sharpe **+0.93**, 시장 대비 누적 **+30.0%p**. 5개 seed 모두 통과. 서비스 모델(seed 42)은 +1.32 / +43.4%p | 2018–2023 추가 검증 창은 미달 |
| FR-07·08 Agentic RAG·RiskTag | ✅ | DART 344·한국경제 RSS 150·네이버 1,106건, 출처 인용 질의 12건, 리스크 태그 6개 | 신규 리서치 완료 중앙값 3.9초(12개 중 8개 5초 이내). 자동 재실행된 질문은 약 24초 |
| FR-09 SHAP | ✅ | 서비스 모델 목표 비중 기여도와 특성 그룹 요약·Force 그림 | – |
| FR-10 ANOVA 3종 | ✅ | 서비스 모델 기준 검정 1·2·3, 가정 진단, Tukey HSD (5절) | 잔차 정규성·등분산 위배로 보수적 해석 |
| FR-11 FastAPI | ✅ | `/optimize`·`/explain`·`/research`·`/backtest`·`/dashboard` + 계정·대화, Swagger | – |
| FR-12 Streamlit·Docker | ✅ | Streamlit 8개 화면, Next.js 웹, Compose와 3개 이미지, Railway 배포 | – |
| 실험 분석 PDF 20쪽 이상 | ✅ | [제출 PDF](docs/report/final-report-review-20261203.pdf) 40쪽, 8개 섹션과 금융 면책 | – |
| README 6개 항목 | ✅ | 아래 1–6 | – |
| 테스트 10개 이상 | ✅ | pytest·vitest, CI에서 린트·테스트·이미지 빌드 | – |

## 1. 실행 방법

> README 필수 항목 1 · Docker 기반 실행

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

## 2. 시스템 아키텍처

위 [시스템 아키텍처](#시스템-아키텍처)를 참고하세요.

## 3. 보상 함수 설계 근거

> README 필수 항목 3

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

## 4. 성능 지표 요약

> README 필수 항목 4 · 12개 성과지표

### 서비스 모델 · 2026 보류 구간 (2026-01-05–2026-11-30, 수익률 216개)

| 지표 | PPO (서비스 모델) | 월간 MVO | 월간 동일가중 | KOSPI·S&P 500 50:50 |
| :--- | ---: | ---: | ---: | ---: |
| 누적수익률 | **30.55%** | 15.29% | −0.33% | 11.25% |
| CAGR | **36.49%** | 18.06% | −0.38% | 13.24% |
| 연 변동성 | 24.36% | 26.88% | 18.42% | 32.89% |
| 일간 VaR 95% | 2.78% | 3.14% | 1.94% | 3.78% |
| 일간 CVaR 95% | 3.85% | 4.05% | 2.68% | 4.52% |
| MDD | 15.18% | 27.72% | 22.91% | 34.46% |
| Sharpe | **1.399** | 0.752 | 0.071 | 0.542 |
| Sortino | **2.003** | 1.056 | 0.101 | 0.759 |
| Calmar | **2.404** | 0.651 | −0.017 | 0.384 |
| 연율 Alpha | +24.77% | +8.11% | −6.34% | 0.00% |
| Beta | 0.523 | 0.679 | 0.429 | 1.000 |
| Information Ratio | 0.697 | 0.130 | −0.744 | 정의 불가 |

- 연 252일, 무위험수익률 0, KRW 기준입니다. 서울 15:30에 판단하고 각 시장 다음 정규장 시가에 체결합니다. PPO·MVO·동일가중은 거래비용을 반영했고, 시장은 거래비용 없는 가격지수입니다.
- 성능 목표 판정: 2026 단독으로 동일가중 대비 Sharpe **+1.33**(기준 +0.2), 시장 대비 누적수익률 **+19.3%p**(기준 +10%p)로 충족했습니다.
- [평가 프로토콜](docs/evaluation-protocol.md#5-성능-기준-판정)대로 두 테스트 창(2025·2026)을 이어 붙인 2년 수익률로 판정하면 서비스 모델은 PPO Sharpe 2.00, 누적 +102.0%로 동일가중(0.68, +18.5%) 대비 Sharpe **+1.32**, 시장(1.13, +58.6%) 대비 누적 **+43.4%p**입니다.
- 프로토콜의 **seed 5개(42–46) 평균**으로도 Sharpe 1.62, 누적 +88.6%로 동일가중 대비 **+0.93**, 시장 대비 **+30.0%p**라 **달성**이며, 5개 seed 모두 두 기준을 넘었습니다. [seed별 결과](docs/report/w2-relative-trend-100k.md#5-2026-보류-구간)
- 모델은 동결한 뒤 재학습·조정 없이 평가했습니다. 평가 전에 2025 창의 일별 수익률을 1e-12 이내로 재현했습니다.

### 워크포워드 검증 (Sharpe / 누적수익률)

| 창 | PPO | MVO | 동일가중 | 시장 50:50 | 목표 판정 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| 2018–2019 | 0.24 / +4.2% | 0.03 / −0.5% | 0.70 / +12.5% | 0.38 / +8.3% | 미달 |
| 2020–2021 | 0.46 / +13.5% | 0.22 / +4.2% | 0.75 / +24.3% | 0.95 / +45.4% | 미달 |
| 2022–2023 | −0.09 / −5.3% | 0.40 / +10.3% | 0.09 / +0.5% | 0.06 / −0.9% | 미달 |
| 2025 | 2.87 / +54.7% | 2.38 / +36.2% | 1.53 / +18.9% | 2.31 / +42.5% | 충족 |
| **2026 보류** | **1.40 / +30.6%** | 0.75 / +15.3% | 0.07 / −0.3% | 0.54 / +11.2% | **충족** |

### 창별 12개 지표 (서비스 모델)

| 창 | Sharpe | 누적 | CAGR | 변동성 | MDD | VaR 95% | CVaR 95% | Sortino | Calmar | Alpha | Beta | IR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2018–19 | 0.238 | 4.15% | 2.19% | 12.19% | 17.44% | 1.33% | 2.01% | 0.320 | 0.125 | -1.12% | 0.778 | -0.336 |
| 2020–21 | 0.464 | 13.47% | 6.86% | 17.71% | 20.88% | 1.57% | 2.91% | 0.607 | 0.328 | -3.38% | 0.516 | -0.828 |
| 2022–23 | -0.094 | -5.33% | -2.88% | 16.53% | 23.43% | 1.62% | 2.23% | -0.137 | -0.123 | -2.47% | 0.902 | -0.449 |
| 2025 | 2.867 | 54.70% | 60.63% | 17.05% | 10.36% | 1.48% | 2.43% | 4.672 | 5.855 | 15.01% | 0.846 | 0.971 |
| 2026 보류 | 1.399 | 30.55% | 36.49% | 24.36% | 15.18% | 2.78% | 3.85% | 2.003 | 2.403 | 24.77% | 0.523 | 0.697 |

- PPO는 창별 Validation으로 고른 seed입니다. 2026은 서비스 모델 seed 42입니다. seed 평균, MVO, 동일가중, 시장의 12개 지표는 [지표 집계](docs/report/w2-relative-trend-metrics.json)에 있습니다.
- Alpha·Beta·IR은 시장 50:50 대비입니다.

<p align="center"><img src="docs/report/figures/trend-learning-curves.png" width="100%" alt="창별 seed 3개의 1만 스텝 간격 Validation 점수 학습 곡선" /></p>

### 이전 실험과의 비교 (Test Sharpe)

| 실험 | 구간 | PPO | MVO | 동일가중 | 시장 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 기존 W2 (return, 3 seed 평균) | 2025 | 1.503 | 2.377 | 1.520 | 2.312 |
| 확장 W1 (sharpe) | 2024 | 1.315 | 2.015 | 1.322 | 0.953 |
| 확장 W2 (sharpe) | 2025 | 1.542 | 2.377 | 1.520 | 2.312 |
| 상대 추세 PPO 10만 스텝 | 2026 보류 | **1.399** | 0.752 | 0.071 | 0.542 |

12개 지표 전체: [서비스 모델](docs/report/w2-relative-trend-100k.md#5-2026-보류-구간) · [기존 W2](docs/report/final-requirements-evidence.md#1-기존-w2의-12개-성과지표) · [확장 W0·W1·W2](docs/report/2018-extension.md#3-시장-벤치마크-비교)

```bash
# 학습 PC: 상대 추세 PPO 10만 스텝 학습 → 2026 보류 구간 평가 → 서빙 묶음
python -m scripts.run_walk_forward_recovery ~/w2-mix-196 ~/w2long-inputs/benchmark-returns.csv \
    runs/trend-final100k --trend-modes --workers 4 --checkpoints 100000
python -m scripts.evaluate_frozen_2026 <freeze.json> <seed-42.zip> <preflight.json> <2025 daily.parquet> \
    <2026-sources> <raw indexes> runs/holdout-2026
python -m scripts.export_trend_serving <같은 인자> runs/trend-final100k artifacts/served-trend
```

전체 재현 절차는 [상대 추세 PPO 보고서 10절](docs/report/w2-relative-trend-100k.md#10-재현-학습-pc)에 있습니다.

## 5. ANOVA 검증 결과 요약

> README 필수 항목 5 · 서비스 모델(상대 추세 PPO) 기준, 유의수준 0.05

| 검정 | 표본 | F | p | η² | 판정 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 1. 학습 일정 3종 One-way | 256–1,024 · 1만 격자 · 단일 10만 × seed 3 × 창 4 = Test Sharpe 36개 | 0.032 | 0.969 | 0.002 | 유의하지 않음 |
| 2. 전략 3종 One-way | 5개 창(2018–19·2020–21·2022–23·2025·2026) 21거래일 블록 86개 × PPO·MVO·동일가중 | 0.090 | 0.914 | 0.001 | 유의하지 않음 |
| 2. (민감도) 확률화 블록 모형 | 같은 블록을 공유하는 구조 반영 | 0.353 | 0.703 | 0.001 | 유의하지 않음 |
| 3. 전략 × 국면 · 전략 | 블록 × 전략 3개, 국면 상승 36·횡보 36·하락 12 | 0.073 | 0.930 | 0.001 | 유의하지 않음 |
| 3. 전략 × 국면 · **국면** | 〃 | 9.422 | **<0.001** | 0.071 | **유의** |
| 3. 전략 × 국면 · 상호작용 | 〃 | 0.715 | 0.583 | 0.011 | 유의하지 않음 |

- 블록 Sharpe 평균은 PPO 1.23, MVO 1.09, 동일가중 1.02로 PPO가 가장 높지만, 블록 간 변동이 커서 전략 차이는 유의하지 않았습니다(Friedman p=0.921).
- 국면 효과만 유의했습니다. Tukey HSD에서 상승–횡보(조정 p<0.001), 상승–하락(조정 p=0.028)이 유의했습니다.
- 잔차 정규성(Shapiro p<0.001)과 등분산(Levene p=0.007)이 위배되어 결과는 보수적으로 해석합니다.
- 2018–19 창의 한 블록은 MVO가 Safe-Guard로 현금에 있어 Sharpe를 정의할 수 없어 세 전략 모두에서 뺐습니다.
- 이전 12자산 PPO의 2018 확장 실험(W0·W1·W2) 결과는 [2018 확장 보고서](docs/report/2018-extension.md#4-anova)에 실험 이력으로 남겼습니다. 그 실험에서도 국면 효과만 유의했습니다(p=0.005).

<p align="center"><img src="docs/report/figures/trend-test3-regime.png" width="80%" alt="시장 국면별 PPO·MVO·동일가중 블록 Sharpe 평균" /></p>

```bash
python -m scripts.report_trend_metrics --regime <학습 결과 폴더> --benchmark ~/w2long-inputs/benchmark-returns.csv \
    --bundle <서빙 묶음> --freeze <2026 freeze.json> --preflight <2025 preflight.json> \
    --sources <2026-sources> --indexes ~/w2long-inputs/raw --output docs/report
```

## 6. 에러 분석 및 개선 방향

> README 필수 항목 6

### 모델·평가

| 문제 | 원인 분석 | 현재 처리 | 개선 방향 |
| :--- | :--- | :--- | :--- |
| 초기 PPO(12자산 비중 직접 출력)가 동일가중을 넘지 못함 (2025 Sharpe 1.503 vs 1.520) | 정책이 동일가중 근처에 머물렀고, 현금 약 9% 보유와 일간 리밸런싱 비용이 성과를 깎음 | 실행 규칙(5%p 문턱)과 PPO 기여를 분리해 보고 ([#174](docs/report/w2-execution-rules.md)) | 행동 공간을 월간 배분 모드 선택으로 줄인 상대 추세 PPO로 전환 |
| 학습을 오래 하면 Validation이 떨어짐 (5만 스텝 1.304 → 10만 1.229) | 학습 구간 과적합 | Validation 최고 체크포인트 선택 | 서비스 모델은 선택 체크포인트도 10만 스텝인 모델만 채택 |
| 상대 추세 PPO의 2018–2023 세 창 미달 | 2020–2021 강세장에서 고정 규칙(Sharpe 1.24)·시장(0.95)보다 낮았고, 2022–2023 하락장에서 MDD 23.4%로 MVO(14.7%)·동일가중(12.7%)보다 컸음 | 2026 보류 구간 결과와 함께 한계로 공개 | 국면별 모드 선택을 진단하고 seed 5개·공식 rolling 창으로 재검증 |
| 2026 결정 11번 중 8번이 MVO 모드 | 성과의 상당 부분이 MVO 배분과 Safe-Guard에서 나옴 | 월별 모드와 확률을 대시보드와 보고서에 공개 | MVO 대비 초과 기여를 분리하는 제거 실험 |
| 신규 리서치 완료가 8–16초로 5초 초과 | LLM 네 단계(계획·검색·검증·종합) 순차 호출 | LLM 호출을 한 번으로 합쳐 중앙값 3.9초. 인용 오류는 해당 인용만 빼고, 근거가 부족하면 정밀 경로로 자동 재실행(화면에 '더 나은 답변을 생각하고 있어요' 표시) | 자동 재실행되는 질문(약 24초)의 정밀 경로 단축, 자주 묻는 질문 사전 계산 |

### 데이터


원천 데이터 감사에서 확인한 주요 문제는 다음과 같다. 실험 성과의 한계는 [제출 증빙](docs/report/final-requirements-evidence.md)에 정리했다.

| 문제 | 영향 | 현재 처리 |
|---|---|---|
| Yahoo USD/KRW(`KRW=X`)의 OHLC 모순 156일, 가격 전체 결측 4일 (2019-09–2025) | USD 자산의 원화 환산 가격과 수익률, 그 위의 RSI·MACD까지 오류가 전파될 수 있다 | 스냅샷 `failed`, 학습 차단. 벤치마크 FX는 ALFRED DEXKOUS를 본 결과로, SMBS 매매기준율을 민감도로 쓴다 ([원천 품질 보고서](docs/source-quality-report.md)) |
| KOSPI 2022-01-03, 2022-05-09 결측 | 해당 날짜와 다음 평가일의 벤치마크 수익률을 계산할 수 없다 | 가격 보간 없이 해당 평가일을 전 전략에서 제외하고 사유를 기록한다 ([벤치마크 감사](docs/benchmark-data-validation.md)) |
| yfinance는 비공식 API라 같은 요청이 다른 값을 줄 수 있다 | 실험 간 숫자 차이의 원인을 추적할 수 없다 | 원천을 SHA-256 manifest가 있는 불변 스냅샷으로 저장하고, 새 스냅샷은 이전 manifest와 비교한다 ([스냅샷](docs/data-snapshot.md)) |
| 원천 데이터의 당시 공개 시각 증빙 부족 | 평가 시각에 실제로 알 수 있던 값인지 보장할 수 없다 | `unverified`로 표기하고, 해외 종가 1일 래그와 15:30 KST 평가 시각으로 보수적으로 맞춘다 |

개선 방향은 FX 원천을 OHLC 검증을 통과하는 공식 고시 환율로 교체하고, 결측일의 공식 종가를
확보해 제외일을 줄이는 것이다.

## 부록 · 확정된 설계 결정

| 항목 | 확정값 |
|---|---|
| 자산 유니버스 | 국내 ETF + 해외 ETF 혼합 (12개 목표) |
| 거래일 정합 | 국내·해외 거래일 교집합 + 해외 종가 1일 래그 |
| 기준 통화 | KRW (해외분 USD/KRW 환산), 환헤지 비교본 병행 |
| 판정 벤치마크 | KOSPI / S&P500(KRW 환산) 50:50 합성 지수 |
| 강화학습 | PPO (Stable-Baselines3), 최소 100,000 스텝 |
| 백테스트 | Walk-Forward rolling 4년 학습 → 1년 테스트, 최소 2개 윈도우 |
| `/research` 응답 | 캐시 적중은 동기 5초 이내, 신규 리서치는 비동기 job |

## 서비스 화면 갤러리

실제 배포 웹에서 캡처했습니다. 로그인 후 화면은 데모 계정의 예시 포트폴리오를 사용했습니다. 이미지를 누르면 원본을 볼 수 있습니다.

<details>
<summary>전체 화면 9장 펼치기</summary>

#### 서비스 첫 화면

<a href="docs/assets/web-landing.png"><img src="docs/assets/web-landing.png" width="100%" alt="비중 제안과 서비스 이용 흐름을 소개하는 랜딩 화면" /></a>

#### 개요

<a href="docs/assets/web-overview.png"><img src="docs/assets/web-overview.png" width="100%" alt="데모 포트폴리오 구성, 가이드 답변, 엔진 비중 제안이 보이는 개요" /></a>

#### 조정안 비교

<a href="docs/assets/web-compare.png"><img src="docs/assets/web-compare.png" width="100%" alt="자산별 현재 비중과 엔진 제안, 변화 폭 및 감수할 점을 펼친 비교표" /></a>

#### 성과·위험

<a href="docs/assets/web-performance.png"><img src="docs/assets/web-performance.png" width="100%" alt="PPO 누적 수익, 전략 비교, 위험 지표와 통계 검정 화면" /></a>

#### 뉴스·공시

<a href="docs/assets/web-research.png"><img src="docs/assets/web-research.png" width="100%" alt="수집 문서 목록과 뉴스 문서 상세 화면" /></a>

#### 출처가 있는 리서치 답변

<a href="docs/assets/web-research-agent.png"><img src="docs/assets/web-research-agent.png" width="100%" alt="코스피 최근 위험 요인 질문에 원문 출처를 제시한 리서치 결과" /></a>

#### 포트폴리오 채팅

<a href="docs/assets/web-chat.png"><img src="docs/assets/web-chat.png" width="100%" alt="데모 포트폴리오의 주의점을 묻고 답변을 받은 채팅 화면" /></a>

#### 내 자산

<a href="docs/assets/web-portfolio.png"><img src="docs/assets/web-portfolio.png" width="100%" alt="데모 계정의 자산 5종과 자산군 구성 미리보기" /></a>

#### 모바일 개요

<a href="docs/assets/web-mobile-overview.png"><img src="docs/assets/web-mobile-overview.png" width="390" alt="모바일 하단 메뉴와 가이드 답변이 표시된 포트폴리오 개요" /></a>

</details>

## 라이선스

소스 코드는 [MIT 라이선스](LICENSE)를 따릅니다. 수집한 시장 데이터·뉴스·공시 원문은 라이선스 대상이 아니며 각 제공처의 이용약관을 따릅니다.

## Disclaimer

이 저장소는 **교육 및 연구 목적**으로 작성되었다.
포함된 모든 분석, 포트폴리오 비중, 리서치 리포트는 투자 자문이나 투자 권유가 아니며,
실제 투자 판단과 그 결과에 대한 책임은 전적으로 이용자 본인에게 있다.
과거 백테스트 성과는 미래 수익을 보장하지 않는다.
수집된 시장 데이터와 뉴스 데이터는 각 제공처의 이용약관에 따라 비상업적 목적으로만 사용하며 재배포하지 않는다.
