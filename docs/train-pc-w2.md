# 학습 PC에서 W2 PPO 학습하기

W2 연구 입력(`team12-w2-h10-next-open-price-only-v1`)으로 학습 PC에서 PPO를 학습하는 절차다.
학습 PC는 Windows의 **WSL Ubuntu 22.04**에서 학습한다(Python 3.10, CUDA torch). 입력은 비상업 대학
연구용 로컬 자료라 저장소·클라우드에 올리지 않고 작업자 PC와 학습 PC 사이에서만 옮긴다([게이트](ppo-training-gate.md)).

## 0. 준비 상태 확인

| 항목 | 확인 |
|---|---|
| 정책 | #157 병합 후, 허용 목록 갱신 PR(파생 서빙 정책·새 preflight 해시)까지 `develop`에 병합 |
| 입력 | `scripts/rebind_derived_serving.py`로 만든 출력 폴더(예: `approved-W2-derived`) |
| 접속 | 작업자 PC에서 `ssh train-pc 'wsl -e bash -lc "nvidia-smi -L"'`이 GPU를 출력(Tailscale 연결) |

2026-12-02 기준 학습 PC WSL에는 Python 3.10.12, `~/Robo-Advisor/.venv`(torch `2.14.1+cu130`,
SB3 `2.3.2`, shap `0.45.0`)가 있고 `torch.cuda.is_available()`이 참이다. 기존 체크아웃은 다른 작업
브랜치이므로 건드리지 않고 별도 worktree(`~/ra-w2`)를 쓴다. develop 대비 추가 의존성은 계정 DB용
`psycopg`뿐이라 학습에는 기존 venv를 그대로 쓴다.

## 1. 입력 전송과 재변환

재변환은 **학습 PC(x86_64)에서** 한다. Apple Silicon(ARM) Mac에서는 numpy·pandas 버전이 같아도
RSI·MACD의 부동소수점 결과가 달라 `rsi.parquet`·`macd.parquet` 해시가 등록값과 달라진다(2026-12-02 확인:
Mac은 2/4 불일치, 학습 PC는 4/4 일치). 수익률과 체결 테이프는 두 환경에서 같다.

```bash
# 작업자 PC: 받은 원본 묶음(7개)을 Windows 디스크를 거치지 않고 WSL 홈으로 보낸다.
COPYFILE_DISABLE=1 tar --no-xattrs -C ~/w2-inputs -czf - source \
  | ssh train-pc 'wsl -e bash -c "mkdir -p ~/w2-inputs && chmod 700 ~/w2-inputs && tar -xzf - -C ~/w2-inputs"'
```

```bash
# 학습 PC(WSL): 원본은 그대로 두고 복사본으로 재변환한다. 입력 해시가 등록값과 다르면 종료 코드 1.
cp -R ~/w2-inputs/source ~/w2-inputs/rebind-src
cd ~/ra-w2 && PYTHONPATH=$PWD/src:$PWD ~/Robo-Advisor/.venv/bin/python scripts/rebind_derived_serving.py \
  ~/w2-inputs/rebind-src/recipe.json ~/w2-inputs/approved-W2-derived \
  --approval-ref https://github.com/team-broke/Robo-Advisor/pull/157
```

출력된 갱신안의 `preflight_spec_sha256`·`source_use_policy`로 허용 목록 PR을 만들고, `limitations`의
공개 서빙 금지 문구는 파생 결과 서빙 범위에 맞게 고친다.

## 2. 학습 PC 작업 폴더 (WSL, 처음 한 번)

```bash
cd ~/Robo-Advisor && git fetch origin
git worktree add --detach ~/ra-w2 origin/develop     # 이미 있으면 cd ~/ra-w2 && git checkout --detach origin/develop
cd ~/ra-w2
export PYTHONPATH=$PWD/src                            # 기존 venv의 editable 설치 대신 이 worktree 코드를 쓴다
PY=~/Robo-Advisor/.venv/bin/python
$PY -c "import robo_advisor, torch; print(robo_advisor.__file__, torch.cuda.is_available())"
```

출력 경로가 `~/ra-w2/src/...`이고 `True`여야 한다. 테스트가 필요하면 공용 venv를 바꾸지 않도록
`$PY -m pip install --target .devtools pytest pytest-xdist` 후 `PYTHONPATH=$PWD/src:$PWD/.devtools`로 실행한다.

SB3 PPO의 작은 MLP 정책은 CPU가 GPU보다 빠른 경우가 많다. 학습 설정의 `device`도 preflight에 고정되므로
실험 구성을 정할 때 함께 정하고, 바꾸려면 재등록한다.

## 3. 학습 전 검사

```bash
cd ~/ra-w2 && git fetch origin && git checkout --detach origin/develop   # 허용 목록 갱신 반영
IN=~/w2-inputs/approved-W2-derived
$PY -m robo_advisor.ops.ppo_reproducibility preflight --root $IN --spec $IN/preflight.json
```

`technical_status`가 `passed`, `source_use_policy`가 `academic_derived_serving_unverified_v1`이어야 한다.
`IN=~/w2-inputs/approved-W2-derived`를 쓴다.

## 4. 학습

```bash
export MODELS_DIR=~/ra-runs/models ARTIFACTS_DIR=~/ra-runs/artifacts
RUN=w2-derived-return-seed42-v1
nohup $PY -m robo_advisor.rl.train --config $IN/training_config.json --dataset-dir $IN/native \
  --preflight-spec $IN/preflight.json --run-id $RUN > ~/ra-runs/$RUN.out 2>&1 &
tail -f ~/ra-runs/artifacts/training/$RUN/train.log
```

- 게이트는 실제 설정·입력 해시·preflight 해시·학습 구간을 허용 목록과 대조한 뒤에만 학습을 시작한다.
- 학습 설정(seed·보상·스텝·device)은 preflight에 해시로 고정된다. seed나 보상을 바꾼 실험은 각각
  별도 preflight와 허용 목록 등록이 필요하다. 여러 seed·보상 실험의 등록 방식은 팀이 정한다.
- SSH 연결이 끊겨도 학습이 이어지도록 `nohup`으로 실행한다.

## 5. 결과 확인·회수

```bash
python3 -m json.tool ~/ra-runs/artifacts/training/$RUN/manifest.json | grep -A6 input_gate
```

`input_gate`에 `source_use_policy: academic_derived_serving_unverified_v1`,
`public_serving_allowed: derived_outputs_only`, `redistribution_allowed: false`가 기록돼야 한다.

작업자 PC로는 학습 결과만 가져온다. `~/w2-inputs`(원천 가격·테이프·학습 입력)는 옮기지 않는다.

```bash
ssh train-pc "wsl -e bash -c 'tar -C ~/ra-runs -czf - models/$RUN artifacts/training/$RUN'" \
  | tar -xzf - -C ./runs
```

모델 가중치(`*.zip`)도 공개·재배포하지 않는다. 웹·API에는 모델이 계산한 파생 결과만 서빙한다.

## 6. 비교 백테스트와 파생 산출물 내보내기

학습 PC(WSL)에서 Test 구간 비교(PPO·MVO·동일비중)를 실행한 뒤, 공개 가능한 파생 결과만 묶는다.

```bash
# 비교 스펙: preflight·training_manifest·checkpoint(best_model.zip)를 --root 기준 경로와 SHA-256으로 고정한다.
$PY -m robo_advisor.backtest.next_open_comparison --root ~ \
  --spec ~/ra-runs/w2-comparison-spec.json --output ~/ra-runs/w2-comparison
# SHAP(Test 결정 233개 × 출력 13개, 학습 PC에서 약 40분). 결과에 관측이 들어 있어 학습 PC 밖으로 옮기지 않는다.
nohup $PY -W ignore -m robo_advisor.experiments.next_open_shap --root ~ \
  --spec ~/ra-runs/w2-comparison-spec.json --output ~/ra-runs/w2-shap > ~/ra-runs/w2-shap.out 2>&1 &
$PY -m robo_advisor.experiments.derived_serving --comparison ~/ra-runs/w2-comparison \
  --training ~/ra-runs/artifacts/training/$RUN --output ~/ra-runs/served/$RUN --shap ~/ra-runs/w2-shap
```

`--shap`을 주면 결정 표는 SHAP이 설명한 것과 같은 관측에서 계산한 목표 비중(경계로 자른 정책 평균의
softmax)이 되고, `explanations/`에 기여도·정책 평균·기준값만 담긴다(관측값 없음). 없으면 결정 표는 체결 뒤
보유 비중이고 `/explain`은 꺼진다.

내보내기는 `input_gate.public_serving_allowed`가 `derived_outputs_only`이고 비교 결과가 그 실행의 선택
체크포인트에서 나온 경우에만 동작한다. 결과 폴더에는 평가 시각별 PPO 보유 비중(`decisions/`), 전략·구간별
집계 지표(`backtests/`), 화면 JSON(`dashboard/`), SHAP 기여도(`explanations/`), API 설정(`serving.env`)만 있다. 체결 가격(`rebalance_history`)·
관측·모델 가중치는 넣지 않는다.

```bash
# 작업자 PC: 파생 산출물만 가져와 로컬 API에 연결한다(artifacts/는 Git 제외).
mkdir -p artifacts/served
ssh train-pc 'wsl -e bash -s' <<<"tar -C ~/ra-runs/served/$RUN -czf - ." | tar -xzf - -C artifacts/served
./scripts/dev.sh api    # serving.env를 읽어 optimizer·explainer·backtests·dashboard를 켠다
```

## 7. 보상 3종 × seed 3개 실험과 ANOVA (#165)

허용 목록에 실험별 preflight 해시 9개가 등록돼 있다. 변형 preflight는 기준 preflight 옆에 만든다.
학습 PC에서 한 번만 만들면 되고, 이미 있으면 건너뛴다.

```bash
cd ~/ra-w2 && git fetch origin && git checkout --detach origin/develop
PYTHONPATH=$PWD/src:$PWD $PY scripts/make_experiment_preflights.py ~/w2-inputs/approved-W2-derived/preflight.json \
  --rewards return sharpe mdd_penalty --seeds 42 123 2024
cp scripts/run_w2_sweep.sh ~/ra-tools/ && setsid nohup ~/ra-tools/run_w2_sweep.sh </dev/null >~/ra-runs/sweep.nohup 2>&1 &
tail -F ~/ra-runs/sweep.log      # 실행마다 학습(약 80초)·Test 비교(약 12초) 결과가 한 줄씩 남는다
```

작업자 PC로는 실행별 포트폴리오 일별 수익률·전략 지표와 학습 요약만 가져온다(`artifacts/sweep`, Git 제외).
ANOVA와 그림은 `PYTHONPATH=. python scripts/report_w2_anova.py --runs artifacts/sweep --output docs/report`로 만든다.

## 8. 2018년부터 확장한 W1·W2 (#187)

원천은 `~/w2long-inputs/raw`(권한 700)에 둔다. 빌드·변환·학습·비교는 [2018 확장 보고서](report/2018-extension.md)의
재현 절차를 따른다. 입력 폴더는 `~/w2long-inputs/approved-W1-2018`, `~/w2long-inputs/approved-W2-2018`이고,
18개 학습·비교는 `scripts/run_2018_sweep.sh`(로그 `~/ra-runs/sweep-2018.log`)로 돌린다.

- 실행 이름: `w1-2018-<보상>-seed<seed>-v1`, `w2-2018-<보상>-seed<seed>-v1`
- 이전 서빙 모델(2026-12-03까지): W2에서 선택 보상(`sharpe`) 중 Validation 최고 seed(`w2-2018-sharpe-seed2024-v1`).
  현재 서비스 모델과 묶음 생성 절차는 [상대 추세 PPO 보고서](report/w2-relative-trend-100k.md) 8절을 따른다. SHAP과
  `derived_serving`은 6절과 같은 명령을 이 실행에 쓴다. 긴 Train은 Safe-Guard에 걸리므로 SHAP 배경 재생은
  관찰 모드로 돈다(#190).

