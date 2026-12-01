# 학습 PC에서 W2 PPO 학습하기

W2 연구 입력(`team12-w2-h10-next-open-price-only-v1`)으로 학습 PC(Windows)에서 PPO를 학습하는 절차다.
입력은 비상업 대학 연구용 로컬 자료다. 원천 가격·체결 테이프·학습 입력은 저장소·클라우드에 올리지 않고,
학습 PC와 작업자 PC 사이에서만 옮긴다([게이트](ppo-training-gate.md)).

## 0. 준비 상태 확인

| 항목 | 확인 |
|---|---|
| 정책 | #157 병합 후, 허용 목록 갱신 PR(파생 서빙 정책·새 preflight 해시)까지 `develop`에 병합 |
| 입력 | `scripts/rebind_derived_serving.py`로 만든 출력 폴더(예: `approved-W2-derived`) |
| 접속 | 작업자 PC에서 `ssh train-pc whoami`가 학습 PC 계정을 출력(Tailscale 연결) |

## 1. 작업자 PC(Mac)에서 입력 준비·전송

```bash
# 받은 변환 명세 묶음으로 재변환. 입력 해시가 등록값과 다르면 종료 코드 1로 멈춘다.
python scripts/rebind_derived_serving.py ~/w2-inputs/recipe.json ~/w2-inputs/approved-W2-derived \
  --approval-ref https://github.com/team-broke/Robo-Advisor/pull/157

ssh train-pc "powershell -NoProfile -Command New-Item -ItemType Directory -Force C:/ra/inputs | Out-Null"
scp -r ~/w2-inputs/approved-W2-derived train-pc:C:/ra/inputs/
```

## 2. 학습 PC 환경 (PowerShell, 처음 한 번)

```powershell
cd C:\ra
git clone https://github.com/team-broke/Robo-Advisor.git
cd Robo-Advisor
git switch develop; git pull
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

`scripts/install_cuda_torch.sh`는 Bash 전용이라 Windows에서는 아래처럼 같은 버전의 CUDA 휠로 바꾼다.

```powershell
$torch = (Select-String -Path requirements.txt -Pattern '^torch==([0-9.]+)\+cpu').Matches[0].Groups[1].Value
python -m pip install "torch==$torch+cu130" --index-url https://download.pytorch.org/whl/cu130
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

SB3 PPO의 작은 MLP 정책은 CPU가 GPU보다 빠른 경우가 많다. 먼저 `--device cpu`로 짧게 돌려 시간을
비교하고 정한다. 학습 설정의 `device`도 preflight에 고정되므로 바꾸려면 재등록이 필요하다.

## 3. 학습 전 검사

```powershell
git pull   # 허용 목록 갱신이 반영됐는지 확인
python -m robo_advisor.ops.ppo_reproducibility preflight `
  --root C:\ra\inputs\approved-W2-derived --spec C:\ra\inputs\approved-W2-derived\preflight.json
```

`technical_status`가 `passed`, `source_use_policy`가 `academic_derived_serving_unverified_v1`이어야 한다.

## 4. 학습

```powershell
$env:MODELS_DIR = "C:\ra\runs\models"
$env:ARTIFACTS_DIR = "C:\ra\runs\artifacts"
$in = "C:\ra\inputs\approved-W2-derived"
python -m robo_advisor.rl.train --config $in\training_config.json --dataset-dir $in\native `
  --preflight-spec $in\preflight.json --run-id w2-derived-return-seed42-v1
```

- 게이트는 실제 설정·입력 해시·preflight 해시·학습 구간을 허용 목록과 대조한 뒤에만 학습을 시작한다.
- 학습 설정(seed·보상·스텝·device)은 preflight에 해시로 고정된다. seed나 보상을 바꾼 실험은 각각
  별도 preflight와 허용 목록 등록이 필요하다. 여러 seed·보상 실험의 등록 방식은 팀이 정한다.
- 진행은 `C:\ra\runs\artifacts\training\<run-id>\train.log`에서 본다.

## 5. 결과 확인·회수

```powershell
Get-Content C:\ra\runs\artifacts\training\w2-derived-return-seed42-v1\manifest.json | python -m json.tool
```

`input_gate`에 `source_use_policy: academic_derived_serving_unverified_v1`,
`public_serving_allowed: derived_outputs_only`, `redistribution_allowed: false`가 기록돼야 한다.

작업자 PC로는 학습 결과만 가져온다. `inputs` 폴더(원천 가격·테이프·학습 입력)는 옮기지 않는다.

```bash
scp -r train-pc:C:/ra/runs/models/w2-derived-return-seed42-v1 ./runs/models/
scp -r train-pc:C:/ra/runs/artifacts/training/w2-derived-return-seed42-v1 ./runs/artifacts/training/
```

모델 가중치(`*.zip`)도 공개·재배포하지 않는다. 웹·API에는 모델이 계산한 파생 결과만 서빙한다.
