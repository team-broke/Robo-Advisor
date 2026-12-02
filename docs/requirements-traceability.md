# 요구사항 추적표

> 아래 상세 추적표의 최초 기준은 `develop` / `8b53436`이다. 제출 점검의 최신 증빙은 다음 표에서 확인한다.

## 제출 점검 · 2026-12-03

| 요구사항 | 확인한 증빙 | 남은 범위 |
| --- | --- | --- |
| FR-01·02 수집과 전처리 | 자동 수집·로그수익률·제한적 결측 처리·Train-only 정규화 구현. 12자산 확장 연구 실행 | 수정주가를 요구하는 과제와 분배금 제외 next-open 실험 입력의 차이 명시 |
| FR-03·04 환경·보상·PPO | 비용·15% 종료·보상 3종·N 및 λ 비교·10만 스텝 학습. 학습 종료 민감도 재검산 | 확장 W2의 실제 날짜별 방문량은 별도 계측 필요 |
| FR-05·06 백테스트·MVO | 확장 W1·W2 18회와 두 창의 비교 원장 및 12개 지표 재산출 | 공식 4년 rolling·5 seed 판정, 연구 결과의 성과 기준 미달 |
| FR-07·08 RAG·RiskTag | [#213](https://github.com/team-broke/Robo-Advisor/pull/213)의 실데이터 1,600건·출처 인용 질의 12건, 모니터 태그 6개 | 신규 결과 완료 8–16초로 5초 기준 미달 |
| FR-09 SHAP | 기존 W2 Summary·Force, 현재 서빙 W2의 체크포인트·기여도·정책 출력 일치 | 확장 W1의 개별 시점 그림 |
| FR-10 ANOVA | 검정 1·2·3 집계·진단·Tukey·그림을 Streamlit으로 제공(W0·W1·W2) | W0 학습 약 3년(과제 예시 4년) |
| FR-11·12 API·Streamlit·Docker | 새 Compose에서 API·Next.js·Streamlit 빌드, HTTP 스모크 48/48, 브라우저 Streamlit 6/6, 원격 CI·Docker 성공 확인, 별도 실데이터 리서치 접수·완료 측정 | #213 병합 후 전체 서비스 동시 인수 |
| 리포트 | 34페이지 검토본, 8개 섹션, 확장 지표·실데이터 SHAP·리서치 지연 | 공식 평가·ANOVA 검정 3의 상태와 한계 유지 |

[최신 실증 근거](report/final-requirements-evidence.md) · [PDF QA](report/pdf-qa-issue60.md) · [통합 인수 #203](https://github.com/team-broke/Robo-Advisor/issues/203)

상태 범례: ✅ 완료 · 🚧 진행 중 · ⏳ 후행 작업 대기 · ❌ 미구현

## 1. 문서 목적

이 문서는 프로젝트 명세의 필수 기능 요구사항과 리포트 섹션을 GitHub Issue, 실제 구현,
테스트, 증빙 산출물에 연결한다. 상태는 GitHub Issue의 열림/닫힘 여부가 아니라 위 기준 커밋에
포함된 코드·테스트·산출물과 열린 PR을 직접 확인한 결과로 판정한다.

- ✅ 완료: `develop`에 구현과 검증 근거가 모두 존재한다.
- 🚧 진행 중: 열린 PR에는 구현이 있으나 `develop`에는 아직 없다.
- ⏳ 후행 작업 대기: 일부 기반은 완료됐지만 명시된 후행 Issue의 구현·실험·산출물이 필요하다.
- ❌ 미구현: `develop`과 확인된 열린 PR에 구현 또는 필수 산출물이 없다.

## 현재까지 구현된 주요 기능

- 공통 도메인 스키마 / RiskTag 계약
- RSI / MACD
- 원천 데이터 검증
- 학습 구간 전용 정규화
- Gymnasium 포트폴리오 환경
- 거래비용 / 리밸런싱 회계
- 보상함수 3종
- MDD Safe-Guard
- Walk-Forward 분할
- 성과지표 12종
- Rolling Markowitz / 실패 대체 정책
- 시장 국면 라벨러
- 누수 검증 CI

## 2. 기능 요구사항 추적

### 공통 선행 계약

12개 기능 요구사항에서 함께 사용하는 도메인 계약은 #5에서
구현됐다. 포트폴리오 비중, UTC 시각, 출처, trace ID는
[`common.py`](../src/robo_advisor/schemas/common.py), 리스크 이벤트와 시점 계약은
[`risk.py`](../src/robo_advisor/schemas/risk.py)에 있으며,
[`test_common.py`](../tests/schemas/test_common.py)와
[`test_risk.py`](../tests/schemas/test_risk.py)가 검증한다. 병합된 PR #65가 현재 증빙이며,
별도 실행 산출물은 없다.

### 2.1 요약

| ID | 요구사항 | 관련 Issue | 상태 |
|---|---|---|---|
| FR-01 | 자산·벤치마크·환율 데이터 수집과 원천 데이터 검증 | #9 · #10 · #11 | ⏳ 후행 작업 대기 |
| FR-02 | 누수 방지 전처리, RSI·MACD, 학습 구간 정규화와 입력 계보 | #12 · #13 · #14 · #15 · #16 | 🚧 진행 중 |
| FR-03 | Gymnasium 관측·행동 공간, 거래비용·리밸런싱 회계, MDD Safe-Guard | #17 · #18 · #19 · #20 | ✅ 완료 |
| FR-04 | PPO 학습과 보상함수 3종·lambda 실험, 학습곡선 | #19 · #21 · #22 · #23 | ⏳ 후행 작업 대기 |
| FR-05 | Walk-Forward 완전 재학습 백테스트와 12개 성과지표·비교 결과 | #24 · #25 · #26 · #27 | ⏳ 후행 작업 대기 |
| FR-06 | 롤링 Markowitz, 실패 대체 정책과 MVO 백테스트 | #28 · #29 · #30 | ⏳ 후행 작업 대기 |
| FR-07 | DART·뉴스 수집, 정제·시점 검증과 ChromaDB 색인 | #31 · #32 · #33 | ❌ 미구현 |
| FR-08 | LangGraph Agentic RAG, self-correction, reasoning trace와 리스크 태그의 RL 연계 | #34 · #35 · #36 · #37 · #38 | ⏳ 후행 작업 대기 |
| FR-09 | PPO 정책의 SHAP 설명과 Summary·Force Plot | #39 · #40 · #41 | ❌ 미구현 |
| FR-10 | 시장 국면별 ANOVA 3종, 가정 진단과 Tukey HSD | #42 · #43 · #44 · #45 | ⏳ 후행 작업 대기 |
| FR-11 | FastAPI 5개 엔드포인트, 사전 로드·캐시·오류 추적 | #46 · #47 · #48 · #49 | ⏳ 후행 작업 대기 |
| FR-12 | HTTP 전용 Streamlit 대시보드와 Docker 배포 | #50 · #51 · #52 · #53 · #54 · #55 | ❌ 미구현 |

### 2.2 상세

#### FR-01. 자산·벤치마크·환율 데이터 수집과 원천 데이터 검증

상태: ⏳ 후행 작업 대기

관련 Issue: #9 · #10 · #11

구현: 원천 데이터 검증은 [`validation.py`](../src/robo_advisor/data/validation.py)에 존재한다. 데이터 수집(#9)과 스냅샷(#11)은 미구현이다.

테스트/검증: [`test_data_validation.py`](../tests/test_data_validation.py)

증빙 산출물: 원천 데이터 검증 병합 PR #79. 데이터 스냅샷은 예정(#11)

#### FR-02. 누수 방지 전처리, RSI·MACD, 학습 구간 정규화와 입력 계보

상태: 🚧 진행 중

관련 Issue: #12 · #13 · #14 · #15 · #16

구현: RSI·MACD는 [`indicators.py`](../src/robo_advisor/features/indicators.py), 학습 구간 전용 정규화기는 [`scaling.py`](../src/robo_advisor/features/scaling.py)에 존재한다. 로그수익률·거래일 정합 파이프라인(#12)은 열린 PR #81에서 진행 중이며 `develop`에는 아직 반영되지 않았다. 입력 계보(#15)는 미구현이다.

테스트/검증: [`test_indicators.py`](../tests/test_indicators.py), [`test_scaling.py`](../tests/test_scaling.py). [CI 워크플로](../.github/workflows/ci.yml)가 [`test_indicators.py`](../tests/test_indicators.py), [`test_environment.py`](../tests/test_environment.py), [`test_walk_forward.py`](../tests/test_walk_forward.py)의 leakage 마커 테스트를 별도 실행한다.

증빙 산출물: RSI·MACD 병합 PR #68, 정규화 병합 PR #77, 누수 검증 CI 병합 PR #80. 전처리 데이터·입력 계보 산출물은 예정이다.

#### FR-03. Gymnasium 관측·행동 공간, 거래비용·리밸런싱 회계, MDD Safe-Guard

상태: ✅ 완료

관련 Issue: #17 · #18 · #19 · #20

구현: [`environment.py`](../src/robo_advisor/rl/environment.py), [`accounting.py`](../src/robo_advisor/rl/accounting.py), [`safeguard.py`](../src/robo_advisor/rl/safeguard.py)

테스트/검증: [`test_environment.py`](../tests/test_environment.py), [`test_accounting.py`](../tests/test_accounting.py), [`test_safeguard.py`](../tests/test_safeguard.py)

증빙 산출물: 병합 PR #69 · #71 · #72

#### FR-04. PPO 학습과 보상함수 3종·lambda 실험, 학습곡선

상태: ⏳ 후행 작업 대기

관련 Issue: #19 · #21 · #22 · #23

구현: 보상식만 [`rewards.py`](../src/robo_advisor/rl/rewards.py)에 존재하며 PPO 학습기는 미구현이다.

테스트/검증: [`test_rewards.py`](../tests/test_rewards.py). PPO·실험 검증은 미구현이다.

증빙 산출물: 보상식 병합 PR #70. 모델·실험표·학습곡선은 예정이다.

#### FR-05. Walk-Forward 완전 재학습 백테스트와 12개 성과지표·비교 결과

상태: ⏳ 후행 작업 대기

관련 Issue: #24 · #25 · #26 · #27

구현: 분할기 [`walk_forward.py`](../src/robo_advisor/backtest/walk_forward.py), 지표 [`metrics.py`](../src/robo_advisor/backtest/metrics.py). 재학습·결과 생성은 미구현이다.

테스트/검증: [`test_walk_forward.py`](../tests/test_walk_forward.py), [`test_metrics.py`](../tests/test_metrics.py)

증빙 산출물: 병합 PR #73 · #74. 백테스트 결과는 #27에서 생성할 예정이다.

#### FR-06. 롤링 Markowitz, 실패 대체 정책과 MVO 백테스트

상태: ⏳ 후행 작업 대기

관련 Issue: #28 · #29 · #30

구현: Rolling Markowitz와 실패 대체 정책은 [`mvo.py`](../src/robo_advisor/baselines/mvo.py)에 존재한다. MVO 백테스트(#30)는 미구현이다.

테스트/검증: [`test_mvo.py`](../tests/test_mvo.py)

증빙 산출물: Rolling Markowitz·실패 대체 정책 병합 PR #75. MVO 백테스트 산출물 예정(#30)

#### FR-07. DART·뉴스 수집, 정제·시점 검증과 ChromaDB 색인

상태: ❌ 미구현

관련 Issue: #31 · #32 · #33

구현: 미구현

테스트/검증: 미구현

증빙 산출물: 문서 원문·색인 산출물 예정

#### FR-08. LangGraph Agentic RAG, self-correction, 공개 reasoning trace와 리스크 태그의 RL 연계

상태: ⏳ 후행 작업 대기

관련 Issue: #34 · #35 · #36 · #37 · #38

구현: RiskTag 계약과 환경의 risk score 입력 지점은 [`risk.py`](../src/robo_advisor/schemas/risk.py), [`environment.py`](../src/robo_advisor/rl/environment.py)에 존재한다. 생성·RAG·연계 데이터셋은 미구현이다.

테스트/검증: 스키마·환경 검증만 [`test_risk.py`](../tests/schemas/test_risk.py), [`test_environment.py`](../tests/test_environment.py)에 존재한다.

증빙 산출물: reasoning trace·리서치 결과·연계 데이터셋 예정

#### FR-09. PPO 정책의 SHAP 설명과 Summary·Force Plot

상태: ⏳ 설명 입력 계약 구현 · SHAP 계산과 시각화 후행 대기

관련 Issue: #39 · #40 · #41

구현: [`policy.py`](../src/robo_advisor/explain/policy.py)의 고정 Gaussian mean action·자산별 callable·관측 레이아웃과 [`background.py`](../src/robo_advisor/explain/background.py)의 결정론적 fit 구간 관측 재생·조기 종료 차단·기대 층 누락 검사·학습 구간 전용 층화 배경집합. 계약·예제는 [`ppo-policy-explanation.md`](ppo-policy-explanation.md). SHAP 전체 계산·캐시(#40)와 플롯(#41)은 미구현이다.

테스트/검증: [`test_policy_explanation.py`](../tests/test_policy_explanation.py)의 실제 SB3 정책·작은 KernelSHAP 호출·환경 비중 일치·저장/로드, [`test_explanation_background.py`](../tests/test_explanation_background.py)의 층화 재현·fit 구간 밖 데이터 오염 누수 회귀.

증빙 산출물: 재현 가능한 설명 함수와 배경집합 ID. 실제 금융 모델의 SHAP 캐시·Summary/Force Plot은 #40·#41에서 생성할 예정이다.

#### FR-10. 시장 국면별 ANOVA 3종, 가정 진단과 Tukey HSD

상태: ⏳ 후행 작업 대기

관련 Issue: #42 · #43 · #44 · #45

구현: 시장 국면 라벨러는 [`regimes.py`](../src/robo_advisor/experiments/regimes.py), 검정·가정 진단·Tukey HSD는 [`anova.py`](../src/robo_advisor/experiments/anova.py)(#44, #45, PR #121), 평가 프로토콜 7·8절의 표본 구성은 [`anova_samples.py`](../src/robo_advisor/experiments/anova_samples.py)(#42)에 있다. 실제 학습·백테스트 결과로 만든 표본과 검정 결과는 아직 없다.

테스트/검증: [`test_regimes.py`](../tests/test_regimes.py) · [`test_anova.py`](../tests/test_anova.py) · [`test_anova_samples.py`](../tests/test_anova_samples.py)

증빙 산출물: 시장 국면 라벨러 병합 PR #76. ANOVA 표·진단·사후검정 시각화 예정

#### FR-11. FastAPI 5개 엔드포인트, 사전 로드·캐시·오류 추적

상태: ⏳ 후행 작업 대기

관련 Issue: #46 · #47 · #48 · #49

구현: [`app.py`](../src/robo_advisor/api/app.py)의 /health·/optimize·/explain·/research·/backtest, [`schemas.py`](../src/robo_advisor/api/schemas.py)의 요청·응답 스키마와 Swagger 예제, [`services.py`](../src/robo_advisor/api/services.py)의 서비스 계약과 사전 계산 SHAP 조회 어댑터. /research는 캐시 적중 200 / 미적중 202 job 분기. 모델·산출물 사전 로드와 job 큐(#47), 지연 테스트(#48), 로깅(#49)은 미구현이다.

테스트/검증: [`test_api.py`](../tests/test_api.py)

증빙 산출물: API 응답·지연 측정·로그 산출물 예정

#### FR-12. HTTP 전용 Streamlit 대시보드와 Docker 배포

상태: ❌ 미구현

관련 Issue: #50 · #51 · #52 · #53 · #54 · #55

구현: 패키지 골격 외 미구현

테스트/검증: 미구현

증빙 산출물: 대시보드 화면·Docker 빌드 결과 예정

## 3. 리포트 8개 섹션 추적

리포트 자체와 실험 산출물은 아직 생성되지 않았다. 아래의 기존 코드는 향후 원고의 근거이며,
산출물 경로는 실제 파일이 생기기 전까지 기록하지 않는다.

### 3.1 요약

| ID | 리포트 섹션 | 관련 Issue | 상태 |
|---|---|---|---|
| RPT-01 | 개요·아키텍처 | #58 · #59 · #60 | ⏳ 후행 작업 대기 |
| RPT-02 | 데이터·전처리 | #9 · #10 · #11 · #12 · #13 · #14 · #15 · #16 · #59 | 🚧 진행 중 |
| RPT-03 | RL 환경 설계 | #17 · #18 · #19 · #20 · #59 | ⏳ 후행 작업 대기 |
| RPT-04 | 보상함수 3종 실험 | #22 · #23 · #59 | ⏳ 후행 작업 대기 |
| RPT-05 | 백테스트 결과 | #25 · #27 · #30 · #59 | ⏳ 후행 작업 대기 |
| RPT-06 | SHAP 해석 | #39 · #40 · #41 · #59 | ❌ 미구현 |
| RPT-07 | ANOVA 검증 | #42 · #43 · #44 · #45 · #59 | ⏳ 후행 작업 대기 |
| RPT-08 | 한계·개선 | #57 · #58 · #59 · #60 · #61 | ❌ 미구현 |

### 3.2 섹션별 근거

#### RPT-01. 개요·아키텍처

근거 코드/모듈: [`README.md`](../README.md)의 텍스트 아키텍처, 공통 계약 [`schemas`](../src/robo_advisor/schemas)

데이터·실험 산출물: 최종 아키텍처 그림·리포트 원고 예정

#### RPT-02. 데이터·전처리

근거 코드/모듈: [`validation.py`](../src/robo_advisor/data/validation.py), [`indicators.py`](../src/robo_advisor/features/indicators.py), [`scaling.py`](../src/robo_advisor/features/scaling.py), [CI 워크플로](../.github/workflows/ci.yml)

데이터·실험 산출물: 로그수익률·거래일 정합 파이프라인은 열린 PR #81에서 진행 중이며 `develop`에는 아직 없다. 원천 스냅샷·입력 계보는 미구현

#### RPT-03. RL 환경 설계

근거 코드/모듈: [`environment.py`](../src/robo_advisor/rl/environment.py), [`accounting.py`](../src/robo_advisor/rl/accounting.py), [`safeguard.py`](../src/robo_advisor/rl/safeguard.py)

데이터·실험 산출물: 설계 도표·실행 결과 예정

#### RPT-04. 보상함수 3종 실험

근거 코드/모듈: [`rewards.py`](../src/robo_advisor/rl/rewards.py)

데이터·실험 산출물: 보상·lambda 실험표와 학습곡선은 미구현

#### RPT-05. 백테스트 결과

근거 코드/모듈: [`walk_forward.py`](../src/robo_advisor/backtest/walk_forward.py), [`metrics.py`](../src/robo_advisor/backtest/metrics.py), [`mvo.py`](../src/robo_advisor/baselines/mvo.py)

데이터·실험 산출물: 분할기·성과지표·Rolling Markowitz와 실패 대체 정책은 구현됐지만 PPO·벤치마크·동일가중·MVO 비교 결과는 미구현

#### RPT-06. SHAP 해석

근거 코드/모듈: 미구현

데이터·실험 산출물: SHAP Summary·Force Plot 미구현

#### RPT-07. ANOVA 검증

근거 코드/모듈: 시장 국면 라벨러 [`regimes.py`](../src/robo_advisor/experiments/regimes.py)

데이터·실험 산출물: ANOVA 표·가정 진단·Tukey HSD 시각화 미구현

#### RPT-08. 한계·개선

근거 코드/모듈: [`README.md`](../README.md)에 제목만 있고 본문은 미작성

데이터·실험 산출물: 최종 분석·개선안 예정

## 4. 현재 미충족 항목

현재 `develop`에서 완료되지 않은 필수 항목과 해결 예정 Issue는 다음과 같다.

| 영역 | 남은 작업 | 관련 Issue |
|---|---|---|
| 데이터 | 데이터 수집·스냅샷 | #9 · #11 |
| 전처리 | 로그수익률·거래일 정합 파이프라인은 열린 PR #81에서 진행 중. 입력 계보는 미구현 | #12 · #15 |
| PPO | PPO 학습·보상/lambda 실험·학습곡선 | #21 · #22 · #23 |
| 백테스트 | 윈도우별 완전 재학습과 PPO·벤치마크·동일가중 결과 | #25 · #27 |
| MVO | MVO 백테스트 | #30 |
| 리서치 데이터 | DART·뉴스 수집부터 ChromaDB 색인 | #31 · #32 · #33 |
| Agentic RAG | LangGraph, self-correction, reasoning trace, RiskTag 생성·RL 연계 데이터셋 | #34 · #35 · #36 · #37 · #38 |
| SHAP | SHAP 설명·계산·시각화 | #39 · #40 · #41 |
| ANOVA | ANOVA 표본 구성·검정·가정 진단·사후 분석 | #42 · #44 · #45 |
| API | FastAPI·캐시·지연 테스트·로깅 | #46 · #47 · #48 · #49 |
| 대시보드·배포 | Streamlit 화면과 Docker 배포 | #50 · #51 · #52 · #53 · #54 · #55 |
| 최종화 | 전체 검증, 코드 리뷰, README, 리포트·PDF, 재현성 검증 | #56 · #57 · #58 · #59 · #60 · #61 |

## 5. 유지보수 규칙

후속 PR이 `develop`에 병합될 때 이 문서도 함께 갱신한다.

1. 기준 커밋과 해당 요구사항의 상태를 업데이트한다.
2. `develop`에 실제로 추가된 구현 파일만 구현 모듈에 연결한다.
3. 실제 테스트와 생성된 데이터·모델·표·그래프·리포트 경로만 추가한다.
4. 열린 PR의 내용은 병합 전까지 진행 중으로 유지한다.
5. 코드만 있고 필수 실험·결과 산출물이 없으면 완료로 처리하지 않는다.
6. 근거 없는 경로·테스트명·산출물명을 예상해서 기록하지 않는다.
