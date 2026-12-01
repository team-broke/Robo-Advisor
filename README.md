# 통합 자율 로보어드바이저

[배포된 대시보드 열기](https://robo-advisor-production.up.railway.app/)

강화학습 기반 동적 자산배분 엔진과 LLM 에이전틱 투자 리서치를 결합한 설명 가능한 포트폴리오 관리 시스템.

리서치 에이전트가 탐지한 위험 이벤트를 리스크 태그로 변환해 강화학습 환경의 관측 공간과 Safe-Guard 모니터링에 반영하여,
"뉴스에서 발견된 리스크가 포트폴리오 비중 조정에 어떻게 반영되는가"를 end-to-end로 추적한다.

## 상태

초기 설정 단계. 아래 항목은 구현이 진행되면서 채워진다.

## 시스템 아키텍처

```text
데이터 수집 ─→ 누수 방지 전처리 ─→ Gymnasium 환경 ─→ PPO 학습 ─→ Walk-Forward 백테스트
                                        ↑                              ↓
                              리스크 태그 피처              MVO · 동일가중 · 벤치마크 비교
                                        ↑                              ↓
뉴스/DART 수집 ─→ ChromaDB ─→ LangGraph 리서치        SHAP 해석 · ANOVA 검증
                                                                       ↓
                                                   FastAPI 5 엔드포인트 ─→ Streamlit 6 페이지
```

> 다이어그램 이미지 버전은 구현 완료 후 교체한다.

## 실행 방법

```bash
cp .env.example .env   # API 키 입력
docker compose up --build
```

- 웹: http://localhost:3000 (랜딩·로그인·홈·내 자산·내 정보·대화, [docs/web.md](docs/web.md))
- API: http://localhost:8000 (Swagger UI: `/docs`)
- 대시보드(분석 화면): http://localhost:8501

`artifacts/`, `models/`, `data/`는 API 컨테이너의 `/app` 아래에 읽기 전용으로 마운트된다.
사전 계산 산출물의 경로(컨테이너 기준)와 신뢰 해시는 `.env`의 `API_*` 변수로 지정하고,
지정하지 않은 서비스는 `/health`에서 사유와 함께 미로드로 표시된다. 대시보드 컨테이너는
`robo_advisor` 패키지 없이 `API_BASE_URL`(`http://api:8000`)로만 API에 접근한다.

대시보드는 이메일 회원가입·로그인 뒤에 열린다. 계정 구성은 [docs/accounts.md](docs/accounts.md)를 따른다.

Railway 배포는 [docs/railway-deploy.md](docs/railway-deploy.md)를 따른다.

화면을 보며 개발할 때는 Docker 없이 `./scripts/dev.sh api`로 API(SQLite)와 웹을 함께 띄운다
(`demo`는 웹만). 자세한 내용은 [docs/web.md](docs/web.md)에 있다.

WSL Ubuntu의 NVIDIA GPU 학습 PC에서는 Python 3.10 venv를 활성화한 뒤
`bash scripts/install_cuda_torch.sh`를 실행한다. 먼저 `requirements.txt`를 설치하고,
그 파일의 torch 고정 버전을 `torch==<버전>+<cuda>`로 지정해 CUDA 인덱스에서 교체한다.
의존성 해석을 유지해 빠진 NVIDIA 런타임 패키지를 설치하고, 이미 만족된 의존성은 재설치하지 않는다.
기본값은 `cu130`이며 `--cuda cu128` 또는 `TORCH_CUDA_VARIANT=cu128`로 변경한다.
`--dry-run`은 설치·GPU 검사 없이 명령을 확인한다. 실제 실행은 torch 버전·CUDA 가용성·
장치 이름을 출력하고, CUDA를 사용할 수 없거나 요청한 휠 버전과 다르면 실패한다.

## 확정된 설계 결정

| 항목 | 확정값 |
|---|---|
| 자산 유니버스 | 국내 ETF + 해외 ETF 혼합 (12개 목표) |
| 거래일 정합 | 국내·해외 거래일 교집합 + 해외 종가 1일 래그 |
| 기준 통화 | KRW (해외분 USD/KRW 환산), 환헤지 비교본 병행 |
| 판정 벤치마크 | KOSPI / S&P500(KRW 환산) 50:50 합성 지수 |
| 강화학습 | PPO (Stable-Baselines3), 최소 100,000 스텝 |
| 백테스트 | Walk-Forward rolling 4년 학습 → 1년 테스트, 최소 2개 윈도우 |
| `/research` 응답 | 캐시 적중은 동기 5초 이내, 신규 리서치는 비동기 job |

## 보상 함수 설계 근거

구현 후 작성. 3종(단순 수익률 / 샤프 기반 / MDD 페널티) 비교 결과와 λ 선택 근거를 기술한다.

## 성능 지표 요약

구현 후 작성. 12개 지표를 벤치마크·동일가중·MVO와 비교한다.

## ANOVA 검증 결과 요약

구현 후 작성.

## 에러 분석 및 개선 방향

구현 후 작성.

## 기술 스택

Python 3.10 · Gymnasium · Stable-Baselines3 · SHAP · scipy · LangChain · LangGraph · ChromaDB · FastAPI · Streamlit · Docker

## Disclaimer

이 저장소는 **교육 및 연구 목적**으로 작성되었다.
포함된 모든 분석, 포트폴리오 비중, 리서치 리포트는 투자 자문이나 투자 권유가 아니며,
실제 투자 판단과 그 결과에 대한 책임은 전적으로 이용자 본인에게 있다.
수집된 시장 데이터와 뉴스 데이터는 각 제공처의 이용약관에 따라 비상업적 목적으로만 사용하며 재배포하지 않는다.
