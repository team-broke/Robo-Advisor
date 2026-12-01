# Issue #27 비교 결과 준비와 집계

## 체크포인트 없이 기준전략 실행

기존 단일 창 비교 CLI는 **diagnostic**을 사용하면 PPO를 포함한다. **baseline**을 사용하면 모델을 로드하지 않고 기존 월간 MVO, 월간 동일가중, 벤치마크 감사를 실행한다. 두 입력 방식은 각각 하나만 선택한다. 모델을 확보하기 전에는 W1·W2에서 baseline 명세를 각각 실행한다.

~~~powershell
$env:PYTHONPATH = (Join-Path (Get-Location) "src")
python -m robo_advisor.backtest.comparison --spec input/W1.json --root input --output artifacts/W1
python -m robo_advisor.backtest.comparison --spec input/W2.json --root input --output artifacts/W2
~~~

| 명세 키 | 계약 |
| --- | --- |
| schedule | evaluation_at 한 열의 시간대 포함 CSV에 대한 상대 path/sha256 |
| benchmark | 벤치마크 감사 명세의 path/sha256. 생략 또는 감사 실패 시 지수 비교를 보류 |
| policy | 기존 ComparisonPolicy 값. 평가 버전, 첫 수익률, 조기 종료, PR/TR, FX 및 MVO 설정 |
| baseline.returns | 검토한 **비용 전 KRW 일별 단순수익률** Parquet에 대한 path/sha256. 행 인덱스는 전이 종료시각, 열은 위험자산. 독립 일정과 같고 첫 Test 전이의 직전 행 및 MVO 추정 이력이 필요 |
| baseline 경계 | history_start, test_start, test_end. 시간대를 명시하며 종료는 배타적 |
| baseline 출처·비용 | kind를 synthetic 또는 research_baselines로 명시. currency는 KRW, return_type은 policy와 동일. commission_rate, slippage_rate는 비용률 |

#125를 따르는 경우 기존 정책의 15:30 서울 일정과 ALFRED PR 기준, 비용 0.00015 + 0.0005, 월간 MVO 252거래일·최대 40%, 월간 동일가중 및 비용 없는 일별 50:50 지수를 사용한다. 후보 경로와 출처 증빙을 확보한 뒤 실행한다. MVO fallback과 첫 Test 전이를 각각 확인한다. 한 전략의 결측을 보간하거나 입력 수익률을 새로 가공하는 기능은 제공하지 않는다.

## W1·W2와 seed 집계

비교 CLI가 생성한 각 manifest.json의 SHA-256을 별도로 고정한다. 집계 CLI는 manifest와 그 안에 등록된 daily_returns.csv의 바이트를 검증한다.

~~~json
{
  "schema_version": 1,
  "baselines": {
    "W1": {"path": "W1/manifest.json", "sha256": "SHA256_W1"},
    "W2": {"path": "W2/manifest.json", "sha256": "SHA256_W2"}
  }
}
~~~

PPO를 추가할 때에는 이미 선택된 보상을 selected_reward에 쓰고 runs 배열에 window, seed, manifest descriptor를 넣는다. 한 창에 기준전략 결과가 따로 없다면 해당 창의 PPO 비교 결과에서 기준 경로를 읽는다. 같은 창의 비교에는 동일 일정, 기준전략 일별 수익률, 비용, 정책 및 입력 계보가 필요하다. W1의 마지막 종료시각과 W2의 첫 시작시각이 같아야 이어 붙인다. PPO 통합 지표와 기준 판정에는 두 창의 정수 seed 42~46 슬롯이 모두 필요하다. 중복 실행, 미완료 실행, 시장 수익률의 완주 표시와 원천 상태 불일치는 집계를 막는다. 연구 후보는 일정·수익률 파일 해시가 필요하고, PPO 실행은 체크포인트와 학습 manifest 및 네이티브 입력 파일 해시를 함께 검증한다.

~~~powershell
python -m robo_advisor.backtest.reporting --spec results-spec.json --root artifacts --output artifacts/summary --api-preview
~~~

- metrics.csv에는 W1, W2, W1_W2 및 전략별 12개 성과지표가 있다. metrics_by_seed.csv에는 구간별 seed 지표가 있다. 누적 수익률과 위험 지표는 일별 순수익률을 연결해 seed별로 다시 계산한 뒤 지표를 평균한다. 두 창은 각각 현금 100%로 시작해 초기 편입 비용을 한 번씩 부담한다. 집계는 비용 후 수익률을 복리 연결하고 별도 편입비나 청산비를 추가하지 않는다. 시장 50:50 지수에는 비용을 부과하지 않는다.
- manifest.json은 동일가중 대비 Sharpe +0.2, 시장 대비 Sharpe +0.2, 시장 대비 누적수익률 +10%p를 별도로 계산하고, 기준을 충족한 seed 수와 누락 사유, 산출물 SHA-256을 담는다. 입력의 가용성과 정책 합의가 남아 있어 공식 판정은 보류한다.
- cumulative_return.png, drawdown.png, allocation.png는 복리 누적수익률, 시점별 고점 대비 낙폭, 일별 평가 후 비중의 평균을 보여준다. PPO 비교선은 seed별 경로의 평균이고, 평균 MDD는 seed별 최대낙폭의 평균이다. 벤치마크는 ETF 비중 그래프에 넣지 않는다. 이전 윈도우 결과는 비중 열이 없을 수 있어 해당 비중을 생략한다.
- 실제 모델과 입력 확보 후 기존 diagnostic 명세 및 신뢰 체크포인트로 비교를 실행한다. 서로 다른 관측·체결·보상 시점, ALFRED 가용성 및 PR 기준, 첫 Test 수익률의 문맥을 먼저 검토한다. Test 지표로 보상을 선택하지 않는다.

## FastAPI와 Streamlit 연결

--api-preview는 기존 로더의 파일 계약으로 **로컬 미리보기**를 별도 생성한다. Backtest 로더에는 API_BACKTEST_DIR로 api_preview 디렉터리를, API_BACKTEST_MANIFEST_SHA256으로 run_manifest.json 해시를 제공한다. /backtest의 window 값에 synthetic_W1_W2 또는 research_candidate_W1_W2처럼 출처 상태가 남는다. 대시보드 로더에는 API_DASHBOARD_MANIFEST로 dashboard_manifest.json의 경로를, API_DASHBOARD_MANIFEST_SHA256으로 해시를 제공한다. /dashboard/rl_performance의 비교선·성과 지표, /dashboard/risk_monitor의 낙폭 배열을 기존 Streamlit 화면이 사용한다. synthetic 또는 research_candidate 표시를 각 전략 및 시계열 이름에 남긴다. 두 미리보기 manifest에는 status=unverified와 공식 판정 보류를 기록한다. 정적 자산배분 PNG는 보고서 파일로 제공한다. /dashboard/portfolio의 weights는 단일 보유 포트폴리오 계약이므로 여러 전략의 평균 비중을 현재 보유 비중으로 등록하지 않는다.

학습 게이트 및 연구용 허용 목록과 별개다. 미리보기는 배포 설정을 변경하지 않으며 training_approved=false를 유지한다. 운영 데이터 연결에는 원천 이용 범위, 정책 및 실제 입력에 대한 팀 확인이 필요하다.
