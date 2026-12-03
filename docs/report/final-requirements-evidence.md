# 필수 평가·해석 항목의 제출 증빙

기존 W2 검증은 #192에 기록했다. 이번 확장 집계 검증 기준은 #190~#193이 병합된 `origin/develop@7d494fb`이다. 요구사항 전체 추적표는 #131에서 관리한다. [과제 원문](https://nimble-ceder-40b.notion.site/38_-RAG-1bd17efd202c831fb96381f11fb17539) · [평가 프로토콜](../evaluation-protocol.md) · [요구사항 검증 #131](https://github.com/team-broke/Robo-Advisor/pull/131)

## 1. 기존 W2의 12개 성과지표

#168의 return 보상 seed 42·123·2024 원장을 검증했다. ZIP SHA-256은 `ed7c1521f356f924b31818817107d9ac23b3bc206de24c3db18cb112ed9c09a1`다. CRC와 SHA256SUMS의 9개 파일, 비교 manifest의 원장 SHA-256과 등록된 native·preflight 해시를 대조했다. 체크포인트 ID는 비교 manifest에 기록된 SHA-256을 사용했다. ZIP에 가중치와 원래 학습 manifest는 포함되지 않았다. 50,000스텝 선택은 #168의 기존 기록에 따른다. [#168 집계](w2-sweep-summary.json) · [검증 및 집계 JSON](w2-original-relative-metrics.json)

#171의 가격지수 50:50 벤치마크를 등록된 W2 체결 테이프와 기존 지수 스냅샷으로 다시 계산했다. PPO·MVO·월간 동일가중 원장의 시작과 종료 시각은 모두 **232개 전이**에서 벤치마크와 정확히 일치했다. 평가는 2025-01-02–12-30 KST 15:30, KRW, 연 252일, 무위험수익률 0이다. 비교 전략의 비용은 이미 일별 수익률에 들어 있으며 벤치마크는 무비용이다. 절대 지표는 #168·#171의 보고 값과 대조했다. [벤치마크 방법과 가정](w2-benchmark-comparison.md) · [공통 계산기](../../src/robo_advisor/backtest/metrics.py)

| 지표 | PPO return 3 seed 지표 평균 | PPO seed 42 | MVO | 월간 동일가중 | 시장 50:50 |
|---|---:|---:|---:|---:|---:|
| 누적수익률 | 15.96% | 14.78% | 30.49% | 17.23% | 42.54% |
| CAGR | 17.45% | 16.15% | 33.52% | 18.85% | 46.96% |
| 연환산 변동성 | 11.10% | 10.92% | 12.50% | 11.83% | 17.31% |
| 일간 VaR 95% | 1.01% | 0.96% | 1.20% | 1.11% | 1.62% |
| 일간 CVaR 95% | 1.62% | 1.61% | 1.88% | 1.73% | 2.40% |
| MDD | 7.90% | 7.62% | 4.79% | 8.35% | 15.11% |
| Sharpe | 1.5031 | 1.4249 | 2.3766 | 1.5197 | 2.3118 |
| Sortino | 2.3038 | 2.1868 | 3.6375 | 2.3059 | 3.5117 |
| Calmar | 2.2079 | 2.1204 | 6.9982 | 2.2583 | 3.1072 |
| 연환산 Alpha | −4.05% | −4.54% | +13.89% | −4.00% | 0.00% |
| Beta | 0.5185 | 0.5025 | 0.3952 | 0.5491 | 1.0000 |
| Information Ratio | -2.2010 | -2.2523 | -0.6968 | -2.0979 | 정의 불가 |

| PPO seed | 연환산 Alpha | Beta | Information Ratio |
|---:|---:|---:|---:|
| 42 | −4.54% | 0.5025 | -2.2523 |
| 123 | −3.81% | 0.5198 | -2.1788 |
| 2024 | −3.80% | 0.5332 | -2.1718 |
| 평균 | −4.05% | 0.5185 | -2.2010 |

각 seed의 지표를 계산한 뒤 산술평균했다. 벤치마크를 자기 자신과 비교한 IR은 초과수익 표준편차가 0이므로 정의되지 않는다.

### 성능 기준 판정

기존 W2 기본 PPO의 동일가중 대비 Sharpe는 **−0.0166**으로 과제의 +0.2에 미달했고, 시장 대비 누적수익률은 **−26.58%p**로 +10%p에 미달했다. 팀 기준의 시장 대비 Sharpe도 **−0.8087**로 +0.2에 미달했다. 별도 #174의 Validation 선택 **PPO + 실행 규칙**은 같은 W2에서 월간 동일가중 대비 Sharpe **+0.213**을 기록했다. 같은 거래 문턱 등을 균등 전략에도 적용한 비교에서는 PPO의 추가 차이가 약 +0.07~+0.10이었다. #181 경량화는 Validation에서 [32,32]가 1.3323으로 가장 높았고, 보고된 Test에서는 네 구조 모두 동일가중보다 낮았다. [실행 규칙 #174](w2-execution-rules.md) · [경량화 #181](w2-arch-sweep.md)

## 2. 보상함수·관측 기간·λ

기존 W2는 return·sharpe·mdd_penalty 중 seed 평균 Validation Sharpe가 각각 1.292·1.286·1.265로 return을 선택했다. #186에서 N=20·40·60의 평균 Validation Sharpe는 1.292·1.245·1.223이었다. N=20이 가장 높았고 관측 차원은 289로 40일(529), 60일(769)보다 작았다. λ 공식 후보 0.5·1.0·2.0을 seed 42로 대조하면 Validation Sharpe는 1.2314·1.2422·1.2207이므로 λ=1.0이 가장 높다. 추가 후보 5.0은 세 seed 평균 1.293으로 탐색 최고였지만 공식 후보 밖이다. λ에 따른 Validation MDD는 4.90–5.08%였다. 선택은 Validation 기준을 따랐다. [#186 결과와 트레이드오프 그림](w2-lookback-lambda.md) · [실행별 집계](lb-lam/results.json)

## 3. 2018년 확장 W1·W2

#188은 기존 W2와 겹치는 결정 1,216개와 환율 1,330개 등 테이프를 대조했다. FRED DEXKOUS 이력과 당시 가용 시각 가정을 사용했고, KTB10Y의 2020-03-10 Open < Low를 포함한 32일은 같은 분배 구간의 가격 비율과 5원 호가 단위로 네이버 값을 복원했다. 이는 별도 연구 입력의 복원 근거다. 원시 Yahoo 오류는 부모 자료에 남아 있고, 해당 시점의 KRX 원시 OHLC 재확인은 미완료다. #189에서 두 창 18개 명세를 연구 허용 목록에 등록했다. `training_approved=false`가 유지된다. [빌더 #188](https://github.com/team-broke/Robo-Advisor/pull/188) · [등록 #189](https://github.com/team-broke/Robo-Advisor/pull/189)

| 연구 입력 | PPO Train | Validation | Test | Train 행 |
|---|---|---|---|---:|
| 기존 W2 | 2021–2023 | 2024 | 2025 | 714 |
| 확장 W1 | 2018-02-01–2022-12 | 2023 | 2024 | 1,172 |
| 확장 W2 | 2018-02-01–2023-12 | 2024 | 2025 | 1,409 |

공식 rolling 설계는 시작·종료일을 함께 앞당기며 같은 창 길이를 유지한다. 확장 연구는 시작일을 2018-02-01에 고정하고 종료일을 1년 전진시키는 expanding 설계다. 두 창의 seed는 42·123·2024 세 개로, 공식 42–46 다섯 개와 다르다. 이 차이와 연구용 next-open·가격 기준 때문에 공식 W1·W2 합산 판정은 보류한다.

#191에서 확장 18개 실행과 연구용 시장 비교를 확인했다. 같은 W2 Test의 보상별 Sharpe 변화는 return 1.503→1.554, sharpe 1.517→1.542, mdd_penalty 1.549→1.513이었다. 평균 차이 +0.013은 seed 간 변동보다 작았다. 두 창 Validation으로 선택한 보상은 sharpe(평균 1.120)다. [확장 실험 #191](https://github.com/team-broke/Robo-Advisor/pull/191)

| 창 | 선택 PPO 누적 / Sharpe | MVO 누적 / Sharpe | 동일가중 누적 / Sharpe | 시장 누적 / Sharpe |
|---|---|---|---|---|
| 확장 W1 | 12.57% / 1.315 | 22.93% / 2.015 | 13.70% / 1.322 | 12.48% / 0.953 |
| 확장 W2 | 16.81% / 1.542 | 30.49% / 2.377 | 17.23% / 1.520 | 42.54% / 2.312 |

확장 W1은 시장 대비 Sharpe 약 +0.36, 누적수익률 +0.09%p로 시장 Sharpe 목표만 넘었다. 확장 W2의 동일가중 대비 Sharpe 약 +0.023은 과제 기준 +0.2에 미달했다.

### 확장 집계 파일 검증

수신한 집계 JSON 두 개를 그대로 보존했다. 데이터셋 ID는 #189의 등록과 일치한다. Test 결정 범위는 서울 15:30 기준이다. #191 공개 집계의 `start`에는 첫 전이의 종료 시각(각 Test 연도 1월 3일)이 기록되어 있다.

| 집계 파일 | Test 첫 결정~마지막 결정 | 전이 수 | 수신 파일 SHA-256 |
|---|---|---:|---|
| [W1](2018-w1-aggregate.json) | 2024-01-02–2024-12-30 | 235 | `7435515a13d56c96a9d0ae7eec9d01c67d9e40e1c80867d7beff0d8b9cc98bc4` |
| [W2](2018-w2-aggregate.json) | 2025-01-02–2025-12-30 | 232 | `0d45d9364df59ffcbb14e2dc2f147d6106ac3bf6d3c3b49fa11ae08a95db8e37` |

두 집계에서 `sharpe`, 동일 seed 3개(42·123·2024), `training_approved=false`를 확인했다. 기록된 체크포인트 SHA-256은 형식이 올바르며 6개가 서로 다르다. 벤치마크 CSV SHA-256의 기록은 두 집계에서 일치한다. 체크포인트, 벤치마크 CSV 및 일별 원장 원본은 전달받지 않아 그 바이트와 전이별 입력은 독립 검산하지 못했다.

6개 실행과 8개 전략·윈도우 집계의 공통 지표(누적수익률·변동성·MDD·Sharpe) 총 56개를 #191 값과 대조했다. 각 창에서 12개 지표의 형식과 seed 산술평균을 검증했고, Alpha·IR 등은 집계로 재구성할 수 있는 산식의 정합성을 검사했다. PPO 평균 Alpha는 W1 **+5.60%**, W2 **−3.79%**다. [윈도우별 12개 지표·seed별 상대지표·성과 그래프](2018-extension.md#3-시장-벤치마크-비교)

### 원장 기반 독립 재현

기존 ZIP은 2021년 시작 W2의 `return` 모델에만 해당한다. 확장 모델을 원장에서 재현하려면 다음 파일을 **학습 PC**에서 사용한다.

- `~/ra-runs/comparisons/w{1,2}-2018-sharpe-seed{42,123,2024}-v1/`의 비교 `manifest.json`과 `daily_returns.csv` 6쌍
- #189 등록 native `market_execution.json` 및 #191의 `scripts/benchmark_returns.py`로 계산해 둔 비공개 `benchmark-returns.csv`의 `return_end,return` 열. `return_start`가 있으면 함께 검증한다.

```bash
export PYTHONPATH=src:.
for window in W1 W2; do
  python scripts/report_w2_relative_metrics.py \
    --runs "$HOME/ra-runs/comparisons" --tape "$PINNED_NATIVE/market_execution.json" \
    --benchmark "$PRIVATE_BENCHMARK" --window "$window" --reward sharpe \
    --output "$PRIVATE_RESULTS/$window-aggregate.json" || break
done
```

$PINNED_NATIVE는 #189의 두 창에서 공통 해시를 쓰는 native 테이프가 들어 있는 디렉터리다. 도구는 등록 tape·preflight·native 해시, 비교 원장 SHA-256, 모든 전이의 시작·종료 시각과 seed 간 기준전략 일치를 확인한다. 집계 JSON만 출력한다. [집계 도구](../../scripts/report_w2_relative_metrics.py)

## 4. ANOVA 검정 3

W1·W2만으로는 완전 21전이 블록의 하락 국면이 1개(W1 0, W2 1)라 셀당 최소 2블록에 미달했다. #215에서 하락장 2022년을 Test로 하는 W0 창(학습 2018-02–2020, 약 3년)을 추가해 하락 블록 6개(W0 5, W2 1)를 확보했다. 세 창의 블록 33개 × 전략 3개로 Two-way ANOVA를 수행했다.

| 효과 | F | p | η² |
|---|---:|---:|---:|
| 전략 | 0.79 | 0.457 | 0.015 |
| 국면 | 5.72 | **0.005** | 0.110 |
| 전략 × 국면 | 0.35 | 0.847 | 0.013 |

국면 효과만 유의했고 Tukey 사후 검정에서 상승–횡보 차이(2.14, 조정 p=0.005)가 유의했다. 같은 세 창의 검정 1·2는 p=0.998·0.481이다. W0 학습 기간(약 3년)은 과제 예시(4년)보다 짧다. [W0 결과와 ANOVA](2018-extension.md#4-anova) · [#215](https://github.com/team-broke/Robo-Advisor/issues/215)

## 5. SHAP

기존 [Summary 그림](figures/fig6-shap-top-features.png)은 233개 시점·13개 출력의 평균 절대 SHAP 크기다. 아래 그림은 ZIP에서 비교 manifest와 같은 체크포인트인 **기존 W2 seed 42**의 SPY 단일 출력에 대해 첫 Test 결정(2025-01-02 15:30 KST)을 설명한다.

![SPY Force Plot. 기준 logit 0.076490에 순기여 −0.045661을 더하면 출력 0.030829.](figures/w2-spy-shap-force.png)

SPY 기여도 233×289와 예측 233×13의 결정 시각 및 파일 해시가 일치했다. 기준값과 모든 기여도의 합은 예측 logit과 최대 절대오차 **5.98×10⁻⁸ 이내**로 일치했다. 그림은 상위 양·음 기여와 나머지 합을 부호별로 표현한다. 원래 피처 값은 ZIP에 없으므로 라벨에 표시하지 않았다. logit은 softmax 전 정책의 평균 출력이다. 13개 logit을 함께 변환한 목표 비중과 이후 체결된 보유 비중을 구분한다. [기존 해석](w2-results.md#6-shap)

#190은 확장 모델의 SHAP 배경 재생에서만 가드 중단을 끄는 변경이다. Test 설명 절차는 평가 정책을 유지한다. [SHAP 배경 수정 #190](https://github.com/team-broke/Robo-Advisor/pull/190)

2026-12-03 수신한 내부 증빙 묶음의 SHA-256은 `f14c35b67988cc56034872650fa4142a898551a863d045a6266480278613285a`이며 파일별 체크섬 16개가 모두 일치했다. 확장 W2 `sharpe` seed 2024의 SPY 기여도 233×289와 예측표의 모델 ID는 현재 서빙 결정표 및 W2 집계의 체크포인트 ID와 일치했다. 모든 시점의 기준값과 SHAP 합은 정책 예측 logit에 최대 절대오차 6.02×10⁻⁸ 이내로 일치했다. [확장 W2 첫 Test 결정의 SPY 기여도](figures/w2-2018-spy-shap-force.png)

같은 묶음에 든 확장 W1·W2 비교 원장 6개는 각 비교 manifest의 원장 해시와 일치했다. 학습 PC에서 등록 테이프와 비공개 벤치마크로 재실행해 W1 235개·W2 232개 전이와 각 창의 12개 지표를 재산출했다. 재산출 JSON 두 개의 SHA-256은 저장소 집계와 모두 일치했다. 공개 증빙에는 집계와 SHAP 기여도 그림을 사용한다.

## 6. 데이터 기여 및 남은 증빙

#140의 국내 ETF 복구는 24일·48개 관측으로 ALFRED **1,060→1,424행**, SMBS **955→1,319행**을 확보했다. 피처 72개와 Train-only 정규화, 분할·단절 경계의 보상 차단을 유지했다. #153·#155에서 관측·체결·보상 시점을 분리하고 기존 W2의 12자산 native 계보·파일을 고정했다. #188·#189의 확장 복원은 그 뒤의 별도 연구 입력이다. [데이터 복구 및 기존 W2 감사](w2-benchmark-comparison.md) · [원천 감사](../real-data-inventory.md)

남은 증빙은 공식 rolling·5-seed 판정, 확장 W1 SHAP 및 공식 ANOVA 검정 3이다. 위 집계와 그래프의 범위는 비상업 학술 연구용 파생 출력이다.

### 학습 중 Safe-Guard 민감도

확장 W2의 `sharpe` 보상과 동일 seed 세 개를 사용했다. 각 비교 manifest의 체크포인트 ID와 학습 manifest를 대조했고 6개 비교가 완주했다.

| seed | 기본 학습 종료 | 관찰만 적용 | Test Sharpe 차이 |
| ---: | ---: | ---: | ---: |
| 42 | 1.472 | 1.426 | −0.045 |
| 123 | 1.554 | 1.486 | −0.069 |
| 2024 | 1.601 | 1.582 | −0.020 |
| 평균 | 1.542 | 1.498 | −0.045 |

완료 에피소드의 낙폭 종료는 기본 636/1,522회(41.8%), 관찰 모드 0/1,275회(0%)였다. 평가 시 15% 조건은 동일했다. 종료 완화는 세 seed 모두에서 Test Sharpe를 개선하지 못했다. 기존 동일가중 시뮬레이션의 경험량 추정과 실제 PPO의 날짜별 방문량은 별개다. [실험 설정 #205](https://github.com/team-broke/Robo-Advisor/issues/205)

### 동적 팩터 검토

별도 팩터 브랜치 `8559e8c`의 독립 검토에서는 지정 회귀 158개, 게이트 관련 159개, 누수 132개가 통과했다. 베타 추정은 결정 이전까지 완결된 자료를 썼다. 전달받은 크기 추정에서 팩터 보너스는 `sharpe` 보상의 약 1%였으며, 같은 계수라도 `return` 보상에서는 상대적으로 커질 수 있다. 보너스는 평가 시점 실현 비중을 쓰므로 순수 결정 신호와는 구분한다. 추가 33개 관측에 대한 SHAP 레이아웃과 서빙은 별도 구현 범위다. [팩터 실험 PR #208](https://github.com/team-broke/Robo-Advisor/pull/208)

## 7. 검증

기존 #192는 Linux Python 3.10에서 관련 회귀 170개와 누수 테스트 129개를 통과했다. 확장 집계 후속 검증에서는 새 증빙 테스트 7개를 포함한 관련 회귀 166개와 누수 테스트 129개가 통과했다. Black, flake8, `git diff --check`가 통과했고, 기존 Starlette 의존성의 사용 중단 경고가 있었다.

### 2026-12-03 서비스 인수

Colima의 새 Linux 환경에서 API·Next.js·Streamlit 이미지를 빌드하고 Compose로 세 서비스를 기동했다. 확장 W2 seed 2024 파생 묶음에 공식 ANOVA 검정 1·2를 연결해 HTTP 스모크 **48/48**, 로그인 뒤 Streamlit 필수 화면 **6/6**을 확인했다. ANOVA 화면에서 표·그림과 검정 3의 표본 부족 안내를 확인했다. Streamlit 컨테이너에는 `torch`와 `robo_advisor`가 없었다. Compose의 시험 계정은 삭제했다. 별도 로컬 직접 기동 스모크는 LLM 대화까지 **49/49**를 통과했다. Python 전체 테스트는 **2,215개 통과, 1개 건너뜀**이다.

| Compose API, 동일 연결로 30회씩 | p95 | 최대 |
| --- | ---: | ---: |
| `GET /health` | 1.19 ms | 2.59 ms |
| `POST /optimize` | 1.72 ms | 3.22 ms |
| `POST /explain` (SPY) | 1.79 ms | 3.31 ms |
| `GET /backtest` (PPO Test) | 1.22 ms | 1.29 ms |
| `GET /dashboard/anova` | 1.20 ms | 1.31 ms |

`/research`는 코퍼스 미설정으로 503을 반환했다. 이 실행의 성능 결과에는 실뉴스·공시 리서치 완료 시간이나 실데이터 RiskTag 반영이 포함되지 않는다. 최신 원격 `develop@ec643b2`의 [CI](https://github.com/team-broke/Robo-Advisor/actions/runs/46913868295)와 [Docker workflow](https://github.com/team-broke/Robo-Advisor/actions/runs/46913868177)는 성공했다. [Compose 재현 절차](../web.md#실제-파생-산출물을-compose로-검증)

### 리스크 모니터

현재 확장 W2 seed 2024 묶음에서 일간 VaR·CVaR 95%는 각각 1.00%와 1.61%다. 같은 Test 구간 월간 동일가중의 1.11%와 1.73%를 게이지 비교 한도로 사용했다. 이 경로에서는 낙폭 경보가 0건이었다. 15% 한도 근접(13.5%), 도달, 초과 및 회복 뒤 재발동은 별도 테스트로 확인한다. 태그 가용 시각은 백테스트 위험 지표 기준일과 따로 표시한다.

[#213](https://github.com/team-broke/Robo-Advisor/pull/213)의 실측에서는 문서 1,600건으로 자산 질의 12건이 출처와 함께 완료됐다. 접수 2–23ms와 결과 완료 8–16초를 구분해 기록한다. 실제 태그 6개를 새 파생 묶음으로 가져와 `GET /dashboard/risk_monitor`에서 원본 태그와 일치함을 확인했다. 모니터 데이터의 기준은 2026-12-03 KST, 백테스트 위험 지표의 평가일은 2025-12-30 KST다. 내부 리서치 실행 기록은 서빙 응답에 포함하지 않는다.

## 8. 고정 PPO의 2026년 홀드아웃

2024년 검증 결과로 선택한 상대 추세 PPO(seed 42, 256 월간 전이)를 사용했다. 2026년 가격과 환율을 수집하기 전에 [체크포인트 SHA-256과 평가 조건](../../config/experiments/w2-relative-trend-2026-holdout.json)을 고정했다. 2025년의 비용 차감 일별 수익률을 허용오차 `1e-12` 이내로 재현한 후, 모델을 다시 학습하거나 선택하지 않고 2026년 수익률을 평가했다. 기간 종료 후 실행한 연구 홀드아웃이다.

11개 ETF의 다음 정규장 시가로 체결하고 수수료 1.5bp와 슬리피지 5bp를 적용했다. 분배금을 제외한 가격 수익률을 사용했다. 동일가중은 월간 주문과 동일 체결 조건을 적용했다. 시장은 기존 프로토콜의 KOSPI·S&P 500(원화) 50:50 가격지수다. 환율은 ALFRED DEXKOUS의 관측값을 처음 확인한 빈티지로 연결했으며, 해당 날짜 16:15 ET 공개를 가정했다. [ALFRED 빈티지 안내](https://alfred.stlouisfed.org/help/downloaddata) · [KRX 수능일 거래시간 공지](https://kind.krx.co.kr/external/2026/11/05/000141/20261105000216/99303.htm) · [NYSE 거래 일정](https://www.nyse.com/trade/hours-calendars)

| 평가 구간 | 전이 수 | PPO Sharpe | 동일가중 대비 Sharpe | PPO 누적수익률 | 시장 대비 누적수익률 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025 재평가 | 232 | 3.643 | +2.115 | +62.20% | +19.66%p |
| **2026 홀드아웃** | **216** | **1.304** | **+1.233** | **+28.52%** | **+17.28%p** |
| 2025–2026년 11월 연속 재평가 | 449 | 2.115 | +1.411 | +105.99% | +47.53%p |

2026년 동일가중 Sharpe는 0.071이었다. 시장 Sharpe는 0.542, 누적수익률은 +11.25%였다. PPO의 시장 대비 Sharpe는 **+0.761**이다. PPO 최대낙폭은 15.98%였고 10월 13일에 가드가 발동했다. 2025–2026 연속 평가는 연말에 NAV·보유 비중·가드 상태를 초기화하지 않았다. 2025년은 전략 연구에서 이미 확인했던 구간이므로 연속 결과는 별도 참고 수치로 사용한다. [홀드아웃 집계](w2-relative-trend-2026-holdout.json) · [전략별 12개 지표](w2-relative-trend-frozen-periods.json)

### 월간 MVO 대조와 추정 범위

같은 216개 평가 전이에서 PPO가 월간 결정 11회 모두 MVO 배분을 선택했다. 같은 가드·체결·비용을 적용한 MVO와 Sharpe 1.304, 누적수익률 +28.52%, 최대낙폭 15.98%가 일치했다. 일별 수익률의 최대 절대 차이는 0이다. PPO의 추가 개선 폭은 이 기간에 관측되지 않았다.

동일 날짜를 묶어 1만 번 재표집한 21거래일 블록 부트스트랩의 95% 구간은 동일가중 대비 Sharpe [+0.234, +2.089], 시장 대비 누적수익률 [−20.82, +38.80]%p다. 10·42거래일 민감도와 네 고정 배분 비교를 집계에 포함했다. [2026년 MVO 및 불확실성 집계](w2-relative-trend-2026-audit.json)

세 정책 버전의 4개 과거 평가 창과 체크포인트 선택 기록을 보존했다. v1의 집계에는 현금 고정형 낙폭 가드를 동일가중에 적용했고, v2·v3의 기준 동일가중에는 낙폭 가드를 적용하지 않았다. [세 버전의 집계·선택 기록](w2-relative-trend-research-runs.json)

### 2001년부터 평가 기간을 분류한 근거

| 기간 | 처리 |
| --- | --- |
| 2001–2006년 2월 5일 | 동일한 11개 ETF와 두 시장 지수를 함께 관측할 수 없었다. DBC의 설정일은 2006년 2월 3일이고 해당 가격 원천의 첫 일봉은 2월 6일이다. [Invesco DBC](https://www.invesco.com/us/en/financial-products/etfs/invesco-db-commodity-index-tracking-fund.html) |
| 2006년 2월 6일–2007년 1월 3일 | 동일 자산·지수의 공통 수익 전이는 최대 217개다. 고정 정책의 관측·MVO 문맥에 필요한 252개에 부족했다. |
| 2007년 1월 4일–2024년 | 2007년부터 학습 입력 문맥을 구성했다. 실제 학습은 2008–2023년이며 2024년은 체크포인트 선택에 사용했다. |
| 2025년–2026년 11월 | 모델 학습에는 사용하지 않았다. 위 표에 연도별 결과와 연속 평가를 보고한다. |

### 제출 기준과 남은 검증

- 과제의 수익률·Sharpe **수치 기준은 2026년 홀드아웃에서 충족**했다. 저장소의 [공식 프로토콜](../evaluation-protocol.md#5-성능-기준-판정)은 W1·W2 두 창, 4년 rolling 학습, seed 42–46 평균을 요구한다. 이번 2026년 단일 체크포인트 결과에 그 판정을 적용하지 않았다.
- 기존 세 ANOVA 검정의 효과 크기·사후 검정과 제출 PDF는 기존 보고서 범위를 따른다. 새 정책의 SHAP와 Streamlit 서빙 일치 검증은 별도 범위다.
- 기존 최적화 API 측정과 리서치 작업 접수는 5초 이내다. 미캐시 실데이터 리서치 결과 완료는 기존 측정에서 5초를 넘었다. [요구사항 추적표](../requirements-traceability.md)

### 학습 전용 로컬 PC에서 재현

체크포인트·사전 등록 학습 입력·일별 원장은 학습 전용 로컬 PC의 비공개 연구 폴더에 보관한다. 저장소에는 집계와 해시를 포함한다. 이미 보존한 원천 자료를 사용하면 동일한 수집 스냅샷에서 재현할 수 있다.

```bash
export PYTHONPATH="$PWD/src:$PWD"
umask 077
FREEZE=config/experiments/w2-relative-trend-2026-holdout.json
RUN="$HOME/ra-regime-20261203"
PREFLIGHT="$HOME/w2-mix-196/2025-replay/preflight.json"
CHECKPOINT="$RUN/run-trend-01/2025-replay/seed-42.zip"
REPLAY="$RUN/run-trend-01/2025-replay/daily.parquet"
INDEXES="$HOME/w2long-inputs/raw"

python -m scripts.evaluate_frozen_2026 \
  "$FREEZE" "$CHECKPOINT" "$PREFLIGHT" "$REPLAY" "$RUN/2026-sources" \
  "$INDEXES" "$RUN/replay-holdout-2026"
python -m scripts.report_frozen_ppo_periods \
  "$FREEZE" "$CHECKPOINT" "$PREFLIGHT" "$REPLAY" "$RUN/replay-holdout-2026/private-daily.parquet" \
  "$RUN/2026-sources" "$INDEXES" "$RUN/pretrain-sources" "$RUN/replay-period-metrics.json"
python -m scripts.audit_frozen_2026 \
  "$FREEZE" "$CHECKPOINT" "$PREFLIGHT" "$RUN/2026-sources" "$INDEXES" \
  "$RUN/replay-holdout-2026/scorecard.json" "$RUN/replay-holdout-2026/private-daily.parquet" \
  "$RUN/replay-holdout-2026/audit.json"
```

새로 수집해야 할 경우 `python -m scripts.collect_frozen_ppo_sources "$FREEZE" <비공개-출력-폴더>`를 실행한다. `--pretraining-coverage`는 2001년 이후 동일 자산으로 평가 가능한 날짜를 점검하기 위한 초기 가격 파일을 별도 폴더에 수집한다.

## 9. 상대 추세 PPO 10만 스텝과 서비스 모델 교체

#224에서 8절의 상대 추세 v3 PPO를 10만 스텝으로 다시 학습했다.
- 기본 일정(256–1,024스텝)으로 다시 실행한 결과가 #222 결과와 완전히 일치했다.
- 그다음 체크포인트를 10만 스텝 하나로 정해 4개 창 × seed 3개를 학습했다.

2025 창에서 선택한 seed 42 모델(sha256 `8838dfc2…`)을 동결했다.
- 2025 일별 순수익률을 1e-12 이내로 재현한 뒤 2026년 1–11월 보류 구간을 평가했다.
- Sharpe 1.399, 누적수익률 +30.6%로 동일가중 대비 Sharpe +1.33, 시장 대비 누적수익률 +19.3%p다. 성능 목표 두 가지를 모두 충족했다.
- 2018–2023 세 창은 미달했고 2025 창만 충족했다.
- 11번 결정 중 8번이 MVO 모드였다.

2026-12-03부터 이 모델을 서비스 모델로 쓴다.
- 서빙 묶음은 `scripts/export_trend_serving.py`로 만든다.
- 이전 묶음은 되돌릴 수 있게 보존했다.

[상세 결과](w2-relative-trend-100k.md) · [집계 JSON](w2-relative-trend-100k.json) · [PR #224](https://github.com/team-broke/Robo-Advisor/pull/224)
