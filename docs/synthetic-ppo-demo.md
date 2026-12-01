# 합성 12자산 PPO 시연

기존 Team12의 순서를 유지하고 합성 데이터에는 SYNTH_ 접두어를 붙인다. 다섯 투자 성향은 계정 서비스의 분류를 재사용한다. 하나의 PPO 원본 출력을 위험 한도와 현금 하한으로 조정하는 방식을 사용한다. 성향별 모델은 연산과 검증 범위가 커지고, 성향을 관측으로 추가하면 기존 입력 계약과 맞지 않는다. 한도는 실험 설정이며 투자 조언이나 모델이 학습한 목표 비율이 아니다.

원척도 감사 산출물에는 로그수익률, RSI, MACD, Signal, Histogram, 변동성 등 72열이 있다. PPO 입력은 비용 전 단순수익률과 RSI, 가격으로 나눈 MACD다. 외부 정규화기를 적용하지 않으며 환경이 RSI를 100으로 나눈다. Lookback 20에서 관측 길이는 289, 행동 길이는 13이다. 시나리오 라벨은 분석 파일에만 저장한다.

## 실행

Linux의 기존 프로젝트 의존성 이미지에서 아래처럼 실행한다. pytest의 임시 루트에서만 합성 데이터를 등록한다.

    RUN_SYNTHETIC_TEAM12=1 python -m pytest -s tests/test_ppo_reproducibility.py::test_train_synthetic_team12_pilot --basetemp=/tmp/team12

생성한 best_model.zip의 SHA-256을 확인한 후 패키지를 만든다. 출력 하위 디렉터리는 새 경로를 사용한다.

    python -m robo_advisor.experiments.synthetic_team12_delivery create /tmp/team12/test_train_synthetic_team12_pi0 artifacts/final-ppo-delivery/synthetic --model-sha256 CHECKPOINT_SHA256
    python -m robo_advisor.experiments.synthetic_team12_delivery serve artifacts/final-ppo-delivery/synthetic

같은 합성 Test 날짜에 MVO 252관측, 월간 동일가중, 비용 없는 50:50 합성 지수와 비교한다. 실제 KOSPI와 S&P 500은 사용하지 않는다. 미완주 경로는 별도 표시하고 비교용 Alpha, Beta 및 IR은 비워 둔다. 전체 팀 설계나 공식 성과 판정은 이 단일 파일럿 범위 밖이다.

## 프런트엔드 계약

로컬 시연 API는 정확한 as_of 시각과 기존 계정 성향 라벨을 받는다. 응답의 ppo_weights와 recommended_weights를 구분하고 reasons, model_id, as_of, kind, training_approved와 함께 표시한다. 예제는 API 패키지의 api/responses.json에 있다. 로컬 엔드포인트는 명시적 성향만 사용하고 계정 데이터를 읽거나 쓰지 않는다. 운영 연동은 #151에서 인증된 현재 계정의 저장된 성향을 조회하여 이 제약 함수에 전달한다. 운영 라우터와 as_of 생략 정책은 이 브랜치에서 수정하지 않는다.
