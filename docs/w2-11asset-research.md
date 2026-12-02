# 2008년부터의 11종 W2 PPO 연구 입력 (#196)

미국 ETF 10종(SPY, IWM, EFA, EEM, IEF, TIP, LQD, GLD, DBC, VNQ)과 KODEX 200(069500)으로 W2 입력을 구성했다. 2008년판과 2018년판은 한 next-open 체결 테이프를 공유하고 Train 시작일만 다르다. 두 판 모두 2024년 Validation으로 체크포인트를 선택하고 2025년 Test에서 평가한다.

## 데이터와 실행 규칙

| 원천 | 커버리지 | 확인 결과 |
|---|---|---|
| Yahoo 미국 ETF 10종, `auto_adjust=False` | 2007-01-03~2025-12-31 | 종목당 4,780 OHLC행, 미국 달력 대비 누락 0건 |
| 네이버 모바일 KODEX 200 비수정 일봉 | 2007-01-02~2025-12-30 | 4,686 OHLC행, KRX 달력 대비 누락 0건. 2008년 248행 |
| FRED DEXKOUS | 2006년 11월~2025년 12월 수집 | H.10의 발표 가능 시각과 최대 14일 관측 수명을 적용 |

KODEX 200 네이버 시가·종가는 Yahoo가 시세를 가진 공통일 4,095일에 모두 일치했다. Yahoo에 시가·종가가 비어 있는 공통일 5일은 분배 기록만 있었고, 그중 2일이 2008년이다. 네이버 비수정 OHLC를 국내 원천으로 채택했다.

거래일과 개장·마감 시각은 `exchange-calendars==4.5.8`의 XKRX·XNYS를 사용했다. 2016년 8월 이전 KRX 정규장 마감은 15:00이다. 2017년 수능 연기, 2021~2025년 수능일 지연 개장, 2025년 임시 휴장 세 건을 반영했다. 결정은 두 시장 공통 거래일의 서울 15:30에 내리고, 당시 알 수 있는 가격만 관측에 사용한다. 체결은 각 시장의 다음 정규장 시가다. 가격·환율의 당시 공개 시각은 추정이며 수익률은 분배금을 제외한다. [KRX 거래시간 변경](https://global.krx.co.kr/contents/GLB/01/0107/0107010000/20170630_eng_brochure.pdf#page=16) · [KRX 수능일 거래시간 공지](https://docs.publicnow.com/viewDoc?filename=37151%5CEXT%5CA2882258C9CF15D99B17E51B0BF86CC9B41122E1_97A2A0F7E5DEC7F9EE85968870F331E029806F9D.PDF#page=1) · [NYSE 2025년 1월 9일 휴장 공지](https://www.nyse.com/publicdocs/nyse/markets/american-options/rule-interpretations/2025/National_Day_of_Mourning_20250102.pdf)

기존 12종 2018 W2와 겹치는 기간에서 결정 1,924개, KRX 세션 1,990개, 미국 세션 2,038개, FX 2,064개와 공통 미국 ETF 10종의 시가·종가가 모두 일치했다. 두 11종 입력은 첫 학습 결정 앞 19개 결정을 lookback 문맥으로 사용한다. 해당 행은 PPO 갱신 구간에 들어가지 않는다.

| 학습 시작 | 2023년까지 Train 결정 | 2024년 Validation 결정 | 2025년 Test 결정 |
|---|---:|---:|---:|
| 2008-01-02 | 3,833 | 236 | 233 |
| 2018-02-01 | 1,409 | 236 | 233 |

## 재현

수집에는 `yfinance==1.8.0`과 `exchange-calendars==4.5.8`을 사용했다. 변환 및 학습 해시는 x86_64 학습 PC에서 고정했다. 재실행 시 원천 이력이 바뀔 수 있으므로 등록된 해시로 재현하려면 수집 당시의 스냅샷을 사용한다. 학습 PC의 비공개 디렉터리에 원천, 생성된 입력, 모델, 일별 성과를 보관한다.

```bash
export PYTHONPATH="$PWD/src"
ROOT="$HOME/w2-11asset-196"
mkdir -m 700 -p "$ROOT"
python -m scripts.collect_historical_w2 "$ROOT/sources"
python -m scripts.build_historical_w2 \
  --raw "$ROOT/sources" --output "$ROOT/build" \
  --approval-ref https://github.com/team-broke/Robo-Advisor/issues/196 \
  --w2-training-config "$HOME/w2-inputs/source/training-config.json" \
  --verify "$HOME/w2long-inputs/build/W2/execution-tape.json"
for year in 2008 2018; do
  python -m robo_advisor.features.next_open_input \
    "$ROOT/build/$year/recipe.json" "$ROOT/approved-$year"
  python -m scripts.make_experiment_preflights "$ROOT/approved-$year/preflight.json" \
    --rewards sharpe --seeds 42 123 2024
done
bash scripts/run_historical_w2.sh "$ROOT"
```

## 2008년 시작판 학습 예산 시험

2008년 시작 입력에서 목표 스텝만 30만으로 늘리고, Validation을 2.5만 스텝마다 계산한다. 같은 실행에서 10만 스텝 이하의 최고 Validation Sharpe와 10만 초과~30만 스텝의 최고 Validation Sharpe를 seed별로 비교한다. 평가 구간은 2024년이다.

```bash
python -m scripts.make_experiment_preflights "$ROOT/approved-2008/preflight.json" \
  --rewards sharpe --seeds 42 123 2024 --tag 300k \
  --set total_timesteps=300000 --set validation.eval_freq=25000
export MODELS_DIR="$ROOT/models" ARTIFACTS_DIR="$ROOT/artifacts"
for seed in 42 123 2024; do
  python -m robo_advisor.rl.train \
    --config "$ROOT/approved-2008/training_config-sharpe-s$seed-300k.json" \
    --dataset-dir "$ROOT/approved-2008/native" \
    --preflight-spec "$ROOT/approved-2008/preflight-sharpe-s$seed-300k.json" \
    --run-id "w2-11asset-2008-sharpe-seed$seed-300k-v1"
done
```
