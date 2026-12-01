# PPO 15:30 관측과 시장별 다음 시가 모의 체결

`NextOpenPortfolioEnv`의 환경 식별자는 `market-next-open-v1`이다. 검토된 `market_execution.json`을 포함한 연구 입력에서만 기존 학습기가 이 환경을 선택한다. 일반 입력은 기존 `PortfolioEnv`를 사용한다.

## 시점 계약

| 필드 | 의미 |
|---|---|
| `market_timestamp` | 종가나 환율이 형성된 시점 |
| `available_at` | 관측값의 공개·가용 시점. 가용 이력의 근거 수준은 `verified`, `assumed`, `synthetic`으로 표시 |
| `evaluation_at` | 공통 평가 일정의 15:30 KST 투자 판단 |
| `order_at` | 판단에 따라 목표 원화 가액을 확정한 시점 |
| `execution_at` | 해당 시장 명시 일정에서 판단 이후 처음 열리는 정규장 시가 |
| `valuation_at` | 다음 공통 평가일의 15:30 KST NAV 평가 |

관측 가격은 판단보다 먼저 형성되고 판단까지 공개된 최신 종가다. 국내 15:30 종가는 같은 시각 판단에 포함하지 않는다. 미국 현지 당일 종가는 그 시장이 닫히고 자료가 가용해진 이후 사용할 수 있다. USD 가격은 해당 시각까지 사용할 수 있는 KRW/USD 환율로 환산하며, 관측 연령 한도를 명시해야 한다. 실제 공개 시각을 입증하지 못한 연구 자료에는 `assumed`를 사용한다. 정정 가격의 빈티지가 분리되는 자료는 빈티지를 확인해 입력으로 준비해야 한다.

관측 수익률, RSI, MACD에는 이 종가 이력만 쓴다. RiskTag는 기존 `available_at` 필터를 거친다. `period_end`는 배타적이다. 이전 구간 가격은 지표 준비와 관측 문맥에 사용하고, 첫 보상 전이는 평가 구간의 첫 결정 이후부터 다음 결정 시점까지 계산한다. 기존 #125의 첫날 성과 기록 방식과 새 실행 구간의 연결은 실제 전략 비교 전 검토한다. 평가일은 기본 국내 세션 또는 별도 전달된 공통 평가 일정과 일치해야 한다.

## 회계와 주문

1. 투자 판단 시점에 총 NAV와 목표 비중으로 자산별 목표 원화 가액을 고정한다. 판단 시점의 보유 수량과 현금에서 시장별 주문을 만든다.
2. 사전에 입력한 시장별 타임존 포함 개장·폐장 시각을 사용한다. 휴장과 서머타임은 일정 입력에 반영한다. 대기 중인 시장의 주문은 최초 목표를 보존하고 후속 주문을 중복으로 기록한다.
3. 일봉 시가로 모의 체결한다. USD 자산의 체결가는 해당 시점까지 사용 가능한 환율로 원화 환산한다. 동시에 열리는 시장의 매도를 먼저 정산한 뒤 동일한 비율로 매수를 줄여 가용 현금을 지킨다. 이후 시장의 매도대금은 미리 사용할 수 없다. 수수료와 슬리피지는 실제 처리한 거래 금액에 적용한다.
4. 필요한 시가나 환율이 비어 있으면 그 시장의 주문을 미체결로 기록하고 기존 수량을 유지한다. 마감이 늦은 자산은 평가 시점까지 가용한 최신 시가를 평가 마크로 쓸 수 있다. `opening_mark_available_at`이 없으면 모의 시가가 개장 시점에 가용하다고 가정한다. 해당 시가가 누락되거나 공개되지 않아 직전 종가로 평가했을 때 보유 자산이 있으면 불완전 이력을 남긴다. 종가로 시가를 대체해 체결하지 않는다.
5. 새 NAV에 기존 보상 함수와 MDD 가드를 적용한다. MDD는 평가 시점에 표본화한다. 마지막 평가에 체결 대기 주문이 남거나 기간에 체결·평가 자료가 누락되면 `execution_complete=false`다.

일봉 시가와 원화 현금 즉시 정산을 가정하며, 거래소 호가·체결 수량·결제 지연·장중 MDD는 입력 범위 밖이다. 전략별 실제 성과 산출 전 비용, FX 계약, 미체결·데이터 누락, 시장별 정산 가정, 첫날과 마지막 날 평가 귀속을 고정한다. 시장·자산 간 비교에는 신뢰 가능한 가격 기준과 동일 평가 마크가 필요하다.

## PPO 및 전략 비교

관측 벡터와 행동 공간의 형태, PPO 알고리즘, 보상 함수는 유지한다. 기존 체크포인트를 이 환경에서 추론하려면 자산 순서, lookback, 입력 처리 및 manifest를 먼저 대조한다. 같은 모양의 입력도 수익률과 보상의 의미가 달라질 수 있으므로 두 환경의 동일 체크포인트 결과는 환경 민감도로 보고한다.

`next_open_comparison` 실행기는 PPO·월간 동일가중·MVO를 같은 `NextOpenPortfolioEnv`에 연결한다. 세 전략의 첫 판단을 Test 안으로 제한한다. 월간 전략의 재조정은 첫 전이와 서울 기준 월이 바뀌는 전이에 요청하며, 그 외 전이에서는 기존 보유 및 미체결 주문을 유지한다. MVO는 판단 시각 미만 252개 관측으로 추정한다. 검토된 정책의 `safeguard`가 `observe_only`이면 세 전략 모두 조기 종료를 해제한다. 공통 조건이 입증된 시장 벤치마크가 확보되기 전에는 시장 성과 판정을 보류한다.


## ALFRED W2 적용 조건

11월 복구 ALFRED는 W2 평가의 우선 후보다. 현재 실제 공시·가격·환율 가용 시각과
원천 이용 범위는 미확인이다. 기존 연구용 변환은 원천 이용 증빙 누락으로 중단되었다.
원천 이용과 시점 증빙이 확보되면 아래 변환 명령으로 native 입력을 만들고 #141 등록을 검토한다. ALFRED 체크포인트와 금융 백테스트는 아직 없다.

관측 근거에는 `reference_at`, `available_at`, `assumed_usable_at`이 기록된다.
보상 전이에는 `decision_at`, `reward_start_at`, `reward_end_at`이 기록되며
시장별 `execution_at`과는 분리된다. 가격과 환율의 연구 가정은 실제 공개 시각을 채우지 않는다.

## 변환·학습·비교 실행

변환 명세에는 `dataset_id`, `window_id`, 배타 종료의 Train·Validation·Test `periods`,
그리고 `lineage`, `source_audit`, `calendar`, `evaluation_policy`, `training_config`,
`execution_tape`의 상대 경로 및 SHA-256을 기록한다. 설정의 `dataset_dir`는 `native`다.
거래 일정에는 목표 판단 세션을, 테이프에는 최소 33개 선행 판단과 KRX/미국 시장의 실제
정규장 개장·폐장 일정을 입력한다. 해당 테이프는 `version`, `asset_order`, `decisions`,
`sessions`(시장별 `open_at`과 `close_at`), `assets`(자산별 `currency`, `market`, `opens`,
`closes`), `fx`, `fx_direction=KRW_per_USD`, `fx_max_age_days`를 담는다. 가격·환율마다
`timing_status`와 `rows`가 필요하다. 행의 `reference_at`·`value`에 실제 공개시각이 확인된
경우 `available_at`, 가정이 필요한 경우 `assumed_usable_at`을 더한다. 실측과 가정이 혼재하면
현재 시리즈 단위 계약에서 가정이 포함된 시리즈 전체를 가정으로 검토한다.
시가와 종가는 모든 자산에서 동일한 `price_basis`를 사용한다. 배당을 제외한 분할수정
가격은 `split_adjusted_price_only`, 배당을 반영해 조정된 가격은 `total_return_adjusted`다.
기준이 다른 복구 종가와 시가를 섞는 입력은 변환에서 차단한다.

원천 감사에는 원본 계보 해시와 이용 근거를 기록한다. 이용이 확인된 경우
`source_use.status=confirmed`와 `source_use.review_ref`를 사용한다. 미확인 원천의
로컬 연구 검토 절차는 [PPO 연구 입력 게이트](ppo-training-gate.md)를 따른다.
평가 정책에는 `execution_model`과 정렬된 `assumed_sources`(예: `FX`, `SPY.close`)를 담고,
승인 시 `approval_ref`를 기록한다. 가정을 쓰면 `source_status=unverified` 상태를 유지한다.
허용 목록 등록은 기존 입력 SHA-256에 테이프 해시 및 `preflight_spec_sha256`을 포함해
권리·정책·일정의 정확한 검토본을 고정한다. 등록은 별도 리뷰를 거친다.

```sh
python -m robo_advisor.features.next_open_input recipe.json approved-W2
python -m robo_advisor.ops.ppo_reproducibility preflight --root approved-W2 --spec approved-W2/preflight.json
python -m robo_advisor.rl.train --config approved-W2/training_config.json --dataset-dir approved-W2/native --preflight-spec approved-W2/preflight.json --run-id alfred-w2-return-seed42-v1
python -m robo_advisor.backtest.next_open_comparison --root . --spec comparison.json --output w2-comparison
```

비교 명세는 `preflight`, `training_manifest`, `checkpoint` 상대 경로 및 SHA-256을 받는다.
학습 manifest가 기록한 Validation 선택 체크포인트와 데이터 해시에 일치해야 한다.
기존 비교 저장 형식으로 수익률·NAV·배분·체결·성과 CSV를 생성한다.
같은 체크포인트를 Train·Validation·Test 각 구간으로 평가해 `generalization_metrics.csv`,
`generalization_nav.csv`, `train_test_gap.csv`를 생성한다. Train 성과는 in-sample이며
Validation은 모델 선택 구간이다. 구간 미완주 시 해당 지표와 이를 요구하는 차이를 비워 둔다.
누적수익률 차이는 구간별 관측수와 함께 읽으며 단일 seed의 과적합 판정에 사용하지 않는다.
`validation_history.csv`는 원본 학습 manifest의 실제 선택 점수를 보존한다.
`test_regime_metrics.csv`는 과거 60판단의 자산 평균 관측 수익률로 21판단 블록의 국면을
정하고 Test 수익률의 관측수와 평균을 기록한다. 이는 연구용 시장 대용 지표로, 독립적인
시장 벤치마크나 과적합 판정 근거는 아니다.
