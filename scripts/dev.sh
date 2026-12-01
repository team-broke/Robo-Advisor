#!/usr/bin/env bash
# 로컬에서 웹 화면을 보며 고치기 위한 실행 스크립트.
#
#   ./scripts/dev.sh demo   웹(next dev)만 실행. 화면은 데모 데이터로 그린다.
#   ./scripts/dev.sh api    API(uvicorn --reload, SQLite) + 웹(next dev). 계정·데이터를 실제 API로 조회한다.
#
# - 루트 .env가 섞이지 않게 API는 artifacts/dev에서 실행하고 필요한 API_* 값만 넘긴다.
# - 계정 DB는 artifacts/dev/accounts.db에 남아 재시작해도 유지된다(artifacts/는 Git 제외).
# - 루트 .env의 LLM_* 값(대화용 게이트웨이)만 API에 넘긴다.
# - 학습 결과의 파생 산출물(SERVED_DIR, 기본 artifacts/served)에 serving.env가 있으면 그 API_* 값을
#   절대 경로로 바꿔 넘긴다(결정 표·백테스트 지표·대시보드). 없으면 해당 서비스는 503(not_configured).
# - Ctrl-C 한 번이면 띄운 프로세스를 모두 정리한다.
set -euo pipefail

MODE="${1:-demo}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEV_DIR="$ROOT/artifacts/dev"
SERVED_DIR="${SERVED_DIR:-$ROOT/artifacts/served}"
API_PORT="${API_PORT:-8000}"
WEB_PORT="${WEB_PORT:-3000}"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
PIDS=()

say() { printf '\033[2m[dev]\033[0m %s\n' "$*"; }
die() { printf '\033[31m[dev]\033[0m %s\n' "$*" >&2; exit 1; }

cleanup() {
  trap - EXIT INT TERM
  if ((${#PIDS[@]})); then
    say "정리 중…"
    for pid in "${PIDS[@]}"; do
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

port_free() {
  ! lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1
}

ensure_web_deps() {
  if [[ ! -d "$ROOT/web/node_modules" ]]; then
    say "web 의존성 설치(npm ci)"
    (cd "$ROOT/web" && npm ci)
  fi
}

start_api() {
  [[ -x "$PYTHON" ]] || die "Python 가상환경이 없어요: $PYTHON (README의 설치 단계를 먼저 실행하세요)"
  port_free "$API_PORT" || die "포트 $API_PORT 이 이미 사용 중이에요. API_PORT=8001 처럼 바꿔 실행하세요."
  mkdir -p "$DEV_DIR"
  # 루트 .env에서 대화용 LLM_* 값만 가져온다(키는 출력하지 않는다).
  local llm_env=()
  if [[ -f "$ROOT/.env" ]]; then
    while IFS='=' read -r key value; do
      case "$key" in
        LLM_PROVIDER|LLM_MODEL|LLM_API_KEY|LLM_BASE_URL) [[ -n "$value" ]] && llm_env+=("$key=$value") ;;
      esac
    done < "$ROOT/.env"
  fi
  # 파생 산출물(학습 PC에서 내보낸 결과). 경로 값은 serving.env 폴더 기준이라 절대 경로로 바꾼다.
  local served_env=()
  if [[ -f "$SERVED_DIR/serving.env" ]]; then
    while IFS='=' read -r key value; do
      case "$key" in
        API_POLICY_DECISIONS|API_BACKTEST_DIR|API_DASHBOARD_MANIFEST|API_SHAP_DERIVED) served_env+=("$key=$SERVED_DIR/$value") ;;
        API_*_SHA256) served_env+=("$key=$value") ;;
      esac
    done < "$SERVED_DIR/serving.env"
  fi
  say "API  → http://127.0.0.1:$API_PORT  (계정 DB: artifacts/dev/accounts.db, LLM 설정 ${#llm_env[@]}개, 파생 산출물 ${#served_env[@]}개)"
  (
    cd "$DEV_DIR"
    exec env -i PATH="$PATH" HOME="$HOME" LANG="${LANG:-en_US.UTF-8}" \
      ${llm_env[@]+"${llm_env[@]}"} \
      ${served_env[@]+"${served_env[@]}"} \
      API_DATABASE_URL="sqlite:///$DEV_DIR/accounts.db" \
      "$PYTHON" -m uvicorn robo_advisor.api.app:app \
      --host 127.0.0.1 --port "$API_PORT" --reload --reload-dir "$ROOT/src" --log-level warning
  ) &
  PIDS+=("$!")

  for _ in $(seq 1 120); do
    if curl -fsS "http://127.0.0.1:$API_PORT/health" >/dev/null 2>&1; then
      say "API 서비스 상태: $(curl -fsS "http://127.0.0.1:$API_PORT/health" | "$PYTHON" -c \
        'import json,sys; s=json.load(sys.stdin)["services"]; print(", ".join(f"{k}={'"'"'on'"'"' if v else '"'"'off'"'"'}" for k,v in s.items()))')"
      return
    fi
    sleep 0.5
  done
  die "API가 60초 안에 뜨지 않았어요."
}

start_web() {
  local data_mode="$1"
  port_free "$WEB_PORT" || die "포트 $WEB_PORT 이 이미 사용 중이에요. WEB_PORT=3001 처럼 바꿔 실행하세요."
  ensure_web_deps
  say "웹   → http://localhost:$WEB_PORT  (데이터: $data_mode)"
  (
    cd "$ROOT/web"
    exec env NEXT_TELEMETRY_DISABLED=1 NEXT_DIST_DIR="${NEXT_DIST_DIR:-.next-dev}" API_BASE_URL="http://127.0.0.1:$API_PORT" \
      NEXT_PUBLIC_DATA_MODE="$data_mode" npx next dev --port "$WEB_PORT"
  ) &
  PIDS+=("$!")
}

case "$MODE" in
  demo)
    start_web demo
    ;;
  api)
    start_api
    start_web api
    ;;
  *)
    die "사용법: ./scripts/dev.sh [demo|api]"
    ;;
esac

say "브라우저에서 http://localhost:$WEB_PORT 을 열어 두세요. 코드를 고치면 바로 반영돼요. 종료: Ctrl-C"
# 둘 중 하나라도 끝나면 나머지도 정리한다(macOS 기본 bash 3.2에는 wait -n이 없다).
while :; do
  for pid in "${PIDS[@]}"; do
    kill -0 "$pid" 2>/dev/null || exit 0
  done
  sleep 1
done
