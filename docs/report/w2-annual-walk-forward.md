# 2008년 입력의 연도별 PPO 워크포워드

## 실험 설계

- 11종 ETF의 기존 2008년 연구용 체결 테이프에서 2012~2025년을 한 해씩 평가한다. 각 창의 직전 4년 중 앞 3년에서 학습하고 마지막 1년에서 체크포인트를 선택한다. 2012년 창의 첫 학습 가능일은 관측 준비 구간을 반영해 기록한다.
- 2022~2025년에는 rolling, 2008년 시작 expanding, 2018년 시작 expanding을 같은 검증·테스트에서 비교한다. Sharpe 보상과 seed 42·123·2024, 동일 학습 설정을 사용한다.
- 10만과 12만 5천 스텝 목표에서 체크포인트를 저장하고 검증 Sharpe로 고른다. 모든 비교군에 같은 단일 환경, 롤아웃 1,024, 배치 512, 업데이트당 5 epoch를 적용한다. PPO 롤아웃 경계에 따라 실제 스텝은 목표 이상이다. 두 체크포인트 모두 검증에서 조기 종료되면 기간을 더 오래 유지한 체크포인트를 평가하고, 검증 미완주를 명시한다.
- 모든 전략은 다음 시가, 수수료 0.015%, 슬리피지 0.05%, MDD 15% 한도를 사용한다. 월간 MVO는 과거 252개 관측, 공매도 금지, 자산별 상한 40%를 적용한다. 조기 종료된 경로는 종료 날짜와 원장을 남기고 연간 Sharpe와 누적수익률을 공란 처리한다.
- 시장은 KOSPI·원화 환산 S&P 500을 같은 결정 구간에서 50:50으로 계산한다. 기존 연구 시장 원장이 있는 날짜에는 원장 값을 사용하고, 앞선 구간은 동일 산식으로 확장한다. 입력과 기존 원장의 차이는 별도 기록한다.
- 2024·2025 rolling에는 동일 환경의 수익률·MDD 보상 실험도 추가한다. 이는 가격 수익률·H.10 환율·세 seed의 연구 비교다. 공식 ALFRED·다섯 seed 검정과 구분한다. [팀 평가 프로토콜](../evaluation-protocol.md)

## 재현

```bash
annual_root="$HOME/ra-runs/annual-wf"
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.run_w2_annual_walk_forward --root "$HOME/w2-11asset-196" \
  --output "$annual_root" --stage pilot
python -m scripts.run_w2_annual_walk_forward --root "$HOME/w2-11asset-196" \
  --output "$annual_root" --stage all --reward-sweep
python -m scripts.report_w2_annual_walk_forward benchmark \
  --tape "$HOME/w2-11asset-196/approved-2008/native/market_execution.json" \
  --legacy "$HOME/w2-factor-196/market-benchmark.csv" --output "$annual_root/market"
python -m scripts.report_w2_annual_walk_forward summarize \
  --output "$annual_root" --benchmark "$annual_root/market/market.csv"
```

완주한 각 전략에는 동일한 시작·종료 타임스탬프의 시장 수익률로 12개 요구 지표를 계산한다. 연도 집계는 세 시드가 모두 완주했을 때만 평균을 표시하고, 시작점 비교는 같은 연도·같은 시드의 완주 쌍에서 계산한다. `annual-scorecard.csv`에는 과제의 동일가중 대비 Sharpe·시장 대비 누적수익률과 팀의 시장 대비 Sharpe를 각각 기록한다.

시장을 2007-01-05부터 2025-12-30까지 재구성했고, 기존 원장과 겹치는 1,923개 전이에서 최대 절대 오차는 1.0×10⁻¹⁶이었다. KOSPI 원천값이 없는 달력 세션 6개에는 기존 산식의 직전 값 규칙을 적용했으며 날짜는 `market-sources.json`에 남겼다.

기존 ALFRED 산출물 `wf-v1`은 보상·λ를 합한 다섯 변형, 두 창, seed 42~44로 실행된 기록이다. W1 확인본은 126개 수익 구간이었다. 공식 다섯 seed·완전한 연도·정렬된 비교군과 이를 바탕으로 한 ANOVA는 이 연구 결과로 판정하지 않는다.

## 2020·2022 우선 검증

| 연도 | 전략 | 완주 | Sharpe | 누적수익률 |
| --- | --- | ---: | ---: | ---: |
| 2020 | Rolling PPO | 0/3 | — | — |
| 2020 | 월간 동일가중 | 0/1 | — | — |
| 2020 | 월간 MVO | 0/1 | — | — |
| 2022 | Rolling PPO | 3/3 | −0.636 | −10.91% |
| 2022 | 2008년 시작 PPO | 3/3 | −0.621 | −9.91% |
| 2022 | 2018년 시작 PPO | 3/3 | −0.636 | −10.91% |
| 2022 | 월간 동일가중 | 1/1 | −0.595 | −10.20% |
| 2022 | 월간 MVO | 1/1 | +0.097 | +0.12% |

2020년의 미완주 5건은 모두 MDD 15% 초과가 원인이었다. 동일가중은 47개, MVO는 51개 수익 구간 뒤 종료했다. 2022년 Rolling PPO의 시장 대비 누적수익률 차이는 +8.00%p, 동일가중 대비 Sharpe 차이는 −0.041이었다. 2008년 시작은 2018년 시작보다 평균 Sharpe가 0.015 높고 누적수익률이 1.00%p 높았다. 동일가중 대비 Sharpe는 −0.026, 시장 대비 누적수익률은 +9.00%p였다. 2022년 Rolling과 2018년 시작은 같은 학습 구간이며 시드별 결과도 일치했다.

본 연구는 교육 목적이다. 실제 투자 조언에 사용할 수 없으며 백테스트 성과는 미래 수익을 보장하지 않는다.
