# 11종 월간 MVO·고정 혼합·PPO 순차 비교

## 평가 구간

| 구간 | Train 시작–끝 | Validation | Test의 역할 |
|---|---|---|---|
| 2018–2019 | 2008–2016 | 2017 | 순차 평가 |
| 2020–2021 | 2008–2018 | 2019 | 순차 평가 |
| 2022–2023 | 2008–2020 | 2021 | 순차 평가 |
| 2025 | 2008–2023 | 2024 | 기존 2025년 비교 재현 |

3개 순차 평가는 서로 겹치지 않는다. 2025년은 이미 성과가 공개된 구간이므로 주 판정에서 제외한다. 각 정책은 해당 Train 구간만 사용하며 같은 폴드의 Validation에서 MVO 혼합 비율과 체크포인트를 고른다. 폴드가 바뀌면 학습을 새로 시작한다. 세 구간은 사후에 구성한 역사적 평가이며 미래 성과의 보장이 아니다.

## 같은 체결 조건의 대조군

- 매달 첫 공동 결정일의 서울 15:30에 비중을 결정한다. 대상 시장의 다음 정규장 시가로 체결한다. 월중 새 주문은 내지 않는다.
- 동일한 초기 현금, 수수료 1.5bp, 슬리피지 5bp를 적용한다. 모든 날짜를 관찰하기 위해 MDD 조기 종료 없이 NAV와 MDD를 측정한다. 이는 실험 정책이며 기존 서비스 중단 정책과 실행 목적이 다르다.
- MVO는 직전 252개 결정 구간으로 비중을 산출한다. 2008년 초의 워밍업 부족은 동일가중으로 대체하고 기록한다.
- 고정 혼합은 MVO 100%·90%·75% 후보 중 Validation Sharpe가 가장 높은 비율이다. 나머지는 동일가중이다. 동점이면 MVO 비중이 큰 후보를 쓴다.
- PPO의 행동은 같은 3개 비율 중 하나다. 입력은 직전 21·63 결정 구간의 동일가중 수익률 합과 변동성, 현재 MVO 최대 비중이다. 월간 비용 차감 로그수익률에서 같은 월 MVO 로그수익률을 빼고 100을 곱해 보상으로 사용한다.
- seed 42·123·2024마다 2,048 월간 전이를 학습한다. 0·512·1,024·1,536·2,048 전이에서 Validation Sharpe를 비교해 최고점을 선택하고, 동점이면 이른 체크포인트를 유지한다. 주 비교 PPO는 매달 세 정책의 MVO 비율을 평균한 한 포트폴리오다.

## 판정과 불확실성

비용 차감 일별 Sharpe(연환산 252, 무위험수익률 0), 누적수익률, MDD, 변동성을 구간 및 연도별로 기록한다. PPO와 각 대조군 사이의 Sharpe 차이에 paired moving-block bootstrap을 적용한다. 전략 간 같은 날짜를 함께 뽑고, 블록은 각 폴드 안에서만 뽑는다. 기본 21거래일 블록과 10·42거래일 민감도, 10,000회 재표집 및 95% 백분위 구간을 보고한다. 2018–2023년 연결 성과에서 두 대조군 대비 차이가 양수이고 두 기본 구간의 하한이 모두 0을 넘을 때 추가 효과를 확인한다.

일별 수익률·체결 원천·모델은 학습 PC에 보관한다. 저장소에는 해시, 설정, 집계 결과를 기록한다. 연결 구간은 각각 현금에서 재시작한 독립 폴드의 수익률을 연결한 설명 통계다. 신뢰구간은 이미 선택한 전략을 이 시장 경로 위에 고정한 불확실성을 나타낸다.

## 재현

```bash
export PYTHONPATH="$PWD/src:$PWD"
umask 077
ROOT="$HOME/w2-mix-196"
mkdir -m 700 -p "$ROOT"
python -m scripts.prepare_walk_forward_mix \
  "$HOME/w2-11asset-196/build/2008/recipe.json" "$ROOT/build" \
  --approval-ref https://github.com/team-broke/Robo-Advisor/issues/196

for fold in 2018-2019 2020-2021 2022-2023 2025-replay; do
  python -m robo_advisor.features.next_open_input "$ROOT/build/$fold/recipe.json" "$ROOT/$fold"
  python -m scripts.run_walk_forward_mix "$fold" "$ROOT/$fold/preflight.json" "$ROOT/runs/$fold"
done
python -m scripts.report_walk_forward_mix "$ROOT/runs"
```
