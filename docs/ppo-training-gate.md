# PPO 연구 입력 게이트

`run_training()`은 CLI, 직접 호출, 재학습, 실험 호출 모두에서 같은 게이트를 통과해야 한다.
`config/research_datasets.yaml`은 파일 해시와 학습 범위가 검토된 연구 실행을 제한한다.
통과한 실행도 `training_approved=false`이고 성과는 연구 결과로만 다룬다.

## 연구용 데이터 등록

1. PR #134 형식의 preflight 명세를 만들고 `kind: research`, `dataset_id`를 기록한다.
   명세는 평가 일정, 정책, 변환 manifest, 원천 계보와 감사 결과, 학습 설정 및 각 파일의
   SHA-256을 고정한다. 학습 설정의 `data.dataset_dir`는 명세가 있는 디렉터리 기준 상대 경로다.
2. 팀이 입력 파일과 원천 감사, 미확인 사항을 검토한 뒤 저장소의
   `config/research_datasets.yaml`에 ID, 실제 PPO 입력 파일별 SHA-256, 허용 학습 시작·종료
   시각, 이 저장소의 검토 PR/Issue URL, 미확인 한계를 등록한다. 선택적인
   `risk_tags.parquet`가 있으면 그 해시도 등록한다. 변경은 코드 리뷰로만 병합한다.
3. 학습은 실제 적용 설정과 preflight 설정, 입력 바이트와 허용 목록 해시, 학습 구간을
   대조한 뒤 시작한다. `technical_status=passed`여도 원천 상태가 `failed`이면 차단한다.
   `unverified`는 한계를 명시한 검토 기록이 정확히 일치할 때만 연구용으로 허용한다.
   preflight의 최종 `status=blocked`는 정식 승인 보류를 뜻할 수 있으므로 기술 상태와
   원천 상태를 각각 확인한다.

```bash
python -m robo_advisor.rl.train --config ROOT/config.json \
  --dataset-dir ROOT/converted --preflight-spec ROOT/preflight.json
```

체결 테이프가 있는 실행 연구 항목은 전체 preflight의 SHA-256도 고정한다(`preflight_spec_sha256`).
보상·seed처럼 preflight에 고정되는 학습 설정만 다른 실험은 같은 데이터셋 항목에 해시 목록으로 등록한다.
학습 preflight는 목록 중 하나와 정확히 일치해야 하고, 빈 목록·중복·형식 오류는 허용 목록을 읽는 단계에서 거부한다.

```yaml
preflight_spec_sha256:
  - 0529fd01...  # return, seed 42
  - 7c1e...      # sharpe, seed 42
```

학습 요청자가 지정하는 명세 경로는 증거 위치일 뿐 허용 목록의 위치를 바꾸지 못한다.
검증 실패는 모델·환경·학습 산출물 디렉터리 생성 전에 중단된다. 학습 manifest에는
`input_gate`에 자료 유형, ID, 검토 근거, 입력 해시, 기술·원천 상태 및 한계를 기록한다.

## 이용 근거가 미확인된 원천의 로컬 연구 검토

`market-next-open-v1`은 비상업적 대학 과제의 로컬 연구에 한해
`local_academic_unverified_v1`을 검토할 수 있다. 이용 근거가 미확인된 원천은
`unverified`로 기록한다. 명시적으로 이용이 금지된 원천과 품질 감사 `failed` 입력은 차단한다.
팀의 연구용 등록은 공급자 허가를 발급하지 않는다.

- 원천 감사의 `source_use`에 `status: unverified`, `policy: local_academic_unverified_v1`,
  `scope: local_noncommercial_academic`, `redistribution_allowed: false`,
  `public_serving_allowed: false`를 기록한다. `sources`에는 12자산과 `FX`의 상태,
  출처 참조 `source_ref`, 수집 증빙의 `acquisition_sha256`을 각각 기재한다. 검토자가
  원본의 증빙 해시와 이용 범위를 대조한다.
- 시점 정책이 초안이어도 변환과 기술 검사는 가능하다. 실제 학습에는 승인된 평가 정책과
  이 정책을 명시한 허용 목록 항목이 모두 필요하다. 평가 정책의 `fx_max_age_days`는
  테이프에 기록된 1~14일의 한도와 일치해야 하며, 14일 적용도 검토 대상이다.
  허용 목록은 체결 테이프를 포함한
  파일별 해시, 전체 preflight 해시, 검토 근거 및 허용 학습 범위를 고정한다.
- 학습 manifest에 원천 미확인과 공개 서빙·재배포 금지 범위를 남긴다. 원천을 복사하는
  재현 패키지 생성은 차단된다. 로컬 실행 범위 준수는 팀이 통제하며, 공개 서빙은 별도의
  이용 근거와 팀 검토가 필요하다.

## 파생 결과만 공개 서빙하는 비상업 연구 서비스

`academic_derived_serving_unverified_v1`(#156)은 `local_academic_unverified_v1`과 같은 원천 조건
(이용 근거 미확인, 명시적 금지·품질 `failed` 차단, 12자산과 `FX`별 출처·수집 증빙)을 요구한다.
차이는 학습한 run의 **파생 결과**를 비상업 대학 연구 서비스(웹)에서 공개할 수 있다는 점뿐이다.

- 원천 감사의 `source_use`에 `policy: academic_derived_serving_unverified_v1`,
  `scope: noncommercial_academic_service`, `redistribution_allowed: false`,
  `public_serving_allowed: "derived_outputs_only"`를 기록한다. 값과 타입이 정확히 같아야 한다.
- 공개할 수 있는 것: 목표 비중, 집계 성과지표, 누적 수익 곡선, SHAP 기여도, 리스크 태그 요약.
- 공개·재배포하지 않는 것: 원천 가격·OHLC·체결 테이프, 학습 입력 파일, 모델 가중치, 관측 원본.
  원천을 담는 handoff 번들 생성은 이 정책에서도 차단된다.
- 서비스 화면에 연구용 결과, 투자 권유 아님, 데이터 출처와 한계를 표시하고 상업적으로 이용하지 않는다.
- 학습 manifest의 `input_gate`에 `public_serving_allowed: "derived_outputs_only"`가 기록된다.
  두 정책 모두 허용 목록의 `source_use_policy`와 preflight 결과가 같아야 학습할 수 있다.
- 기존 `local_academic_unverified_v1` 등록과 해시는 바뀌지 않는다. W2를 이 정책으로 서빙하려면
  원천 감사의 `source_use`를 바꿔 다시 변환하고, v2 평가 정책
  (`config/research_policies/w2-h10-next-open-price-only-v2.json`) 승인 사본으로 preflight를 만든 뒤
  허용 목록 항목의 `source_use_policy`, 파일 해시, preflight 해시를 리뷰로 다시 고정한다.

### W2 H.10 가격수익률 명세

`config/research_policies/w2-h10-next-open-price-only-v1.json`은 PR #155의 검토 초안이다.
서울 15:30 판단, 다음 정규장 시가 모의 체결, H.10 최대 14일, 로컬 연구 범위를 함께 검토한다.
W2의 Train은 2021~2023년, Validation은 2024년, Test는 2025년이다. 허용 목록의 종료 시각에는
체크포인트 선택에 필요한 마지막 Validation 세션이 포함된다.

검토 승인과 `develop` 병합이 확인되면 초안의 `status`를 `approved`로 바꾸고
`approval_ref`에 PR #155 URL을 추가한 로컬 사본을 `evaluation-policy.approved.json`으로 저장한다.
직렬화는 `ppo_preflight.json_bytes`를 사용한다. 기존 preflight 사본에서
`evaluation_policy` 경로·해시만 바꾼 뒤 허용 목록의 전체 preflight 해시와 대조한다.
기존 초안 해시는 일치하지 않으며 승인 기록 없이 학습을 진행하지 않는다.
검토에 따라 정책이나 입력이 바뀌면 관련 해시를 다시 고정한다.

## 합성 테스트와 신뢰 경계

기존 합성 smoke 테스트는 저장소의 지정된 pytest fixture 모듈이 만든 임시 입력의 해시를
명시적으로 등록한 경우만 허용한다. 등록과 학습 호출은 현재 실행 중인 동일한 테스트
모듈에서 이루어져야 한다. 등록 뒤 바이트가 바뀌면 재등록 전까지 차단한다.
PR #134의 핵심 입력 파일 구조 검사를 재사용하고 선택적 risk tag 파일도 해시를 고정한다.
학습 로더는 학습 구간에 포함되는 risk tag를 검증하며, 실제 로드한 파일 해시를 다시 대조한다.
완전한 합성 preflight 명세가 있는 fixture는 일정·구간 검사까지 수행한다.
운영 CLI는 연구용 preflight 명세를 요구하며 합성 명세를 거부한다. 따라서 CLI의
`--smoke`, 입력 manifest의 `training_approved` 선언, 임의의 JSON/YAML 경로만으로
합성 또는 연구용 권한을 얻을 수 없다. 합성 fixture 등록 경로는 저장소 테스트의 직접
함수 호출 전용이며 일반 합성 학습을 위한 운영 인터페이스가 아니다.

허용 목록과 fixture 모듈을 검토된 저장소 코드로 신뢰한다. GitHub PR/Issue URL은
형식과 저장소를 검사하지만 GitHub 리뷰의 실제 승인 여부를 실행 중 조회하지 않는다.
따라서 브랜치 보호, 필수 리뷰, 권한 관리가 신뢰 경계다. 로컬 저장소 설정이나 Python
프로세스 코드를 바꿀 권한이 있는 공격자를 이 소프트웨어만으로 막을 수는 없다.
정식 금융 학습 승인 발급·폐기 체계와 실제 금융 성과 검증은 이 게이트의 범위 밖이다.
