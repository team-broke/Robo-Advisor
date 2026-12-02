"""리서치 API 결과에서 위험 이벤트를 골라 RiskTag 목록을 만든다(#209).

자산별 질문을 ``POST /research``로 보내고, 완료된 결과의 인용 주장 중 ``classify_event``가 분류한 문장만
``RiskEvent``로 만든다. 변환은 기존 ``convert_risk_events``가 한다. 검증·종합 단계를 통과한 출처,
게시·가용 시각, 원문 URL이 모두 일치해야 태그가 된다. 결과 JSON은 리스크 모니터(서빙 묶음의
``risk_monitor.tags``)와 PPO 관측의 RiskTag 입력 형식(``schemas.risk.RiskTag``)과 같다.

- severity: 사건 유형별 고정값(아래 ``SEVERITY``). 규칙 기반이며 모델 추정값이 아니다.
- confidence: 검증 단계를 통과해 종합에 인용된 주장은 0.75(변환 임계값 0.7 이상).

    python scripts/build_risk_tags.py --api http://127.0.0.1:8001 --output risk-tags.json
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from robo_advisor.research.contracts import ResearchResult
from robo_advisor.research.risk_tags import classify_event, convert_risk_events
from robo_advisor.schemas.risk import RiskEventType

# 자산별 리서치 질문(학습 입력 12자산과 같은 이름).
QUESTIONS = {
    "KODEX_200TR": "코스피 국내 증시 최근 위험 요인",
    "KTB10Y": "국고채 금리 최근 위험 요인",
    "SPY": "미국 증시 최근 위험 요인",
    "IWM": "미국 중소형주 최근 위험 요인",
    "EFA": "유럽 일본 증시 최근 위험 요인",
    "EEM": "신흥국 증시 최근 위험 요인",
    "IEF": "미국 국채금리 최근 위험 요인",
    "TIP": "미국 물가 인플레이션 최근 위험 요인",
    "LQD": "미국 회사채 신용 최근 위험 요인",
    "GLD": "금 가격 최근 위험 요인",
    "DBC": "유가 원자재 최근 위험 요인",
    "VNQ": "미국 부동산 리츠 최근 위험 요인",
}
SEVERITY = {
    RiskEventType.EARNINGS_SHOCK: 0.7,
    RiskEventType.SHARP_MOVE: 0.6,
    RiskEventType.GEOPOLITICAL: 0.6,
    RiskEventType.REGULATION_CHANGE: 0.5,
}
CONFIDENCE = 0.75


def _call(api, method, path, body=None):
    request = urllib.request.Request(
        api.rstrip("/") + path,
        data=None if body is None else json.dumps(body).encode(),
        method=method,
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def research(api, question, as_of, *, timeout=180):
    job = _call(api, "POST", "/research", {"question": question, "as_of": as_of})
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = _call(api, "GET", f"/research/jobs/{job['job_id']}")
        if state["status"] not in ("queued", "running", "pending"):
            return state
        time.sleep(1)
    return {"status": "timeout", "job_id": job["job_id"]}


def events_from(result: ResearchResult, asset: str):
    events = []
    for claim in result.claims:
        event_type = classify_event(claim.text)
        if event_type is None:
            continue
        citation = claim.citations[0]
        events.append(
            {
                "description": claim.text,
                "asset": asset,
                "severity": SEVERITY[event_type],
                "confidence": CONFIDENCE,
                "published_at": citation.published_at,
                "available_at": citation.available_at,
                "source_doc_id": citation.doc_id,
                "source_url": str(citation.url),
                "source_trace_id": result.trace_id,
            }
        )
    return events


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--as-of", help="기본: 지금(UTC)")
    args = parser.parse_args(argv)
    as_of = args.as_of or datetime.now(timezone.utc).isoformat()
    tags, runs = [], []
    for asset, question in QUESTIONS.items():
        try:
            state = research(args.api, question, as_of)
        except (urllib.error.URLError, TimeoutError, ValueError) as error:
            runs.append(
                {"asset": asset, "status": "request_failed", "reason": type(error).__name__}
            )
            continue
        row = {"asset": asset, "question": question, "status": state.get("status")}
        if state.get("status") != "completed" or not state.get("result"):
            row["reason"] = state.get("failure_reason")
            runs.append(row)
            continue
        result = ResearchResult.model_validate(state["result"])
        events = events_from(result, asset)
        conversion = convert_risk_events(events, result, as_of=as_of)
        tags.extend(conversion.tags)
        row.update(
            trace_id=result.trace_id,
            retries=result.retries,
            claims=len(result.claims),
            events=len(events),
            tags=len(conversion.tags),
            excluded=[item.reason for item in conversion.excluded],
        )
        runs.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    payload = {
        "schema_version": 1,
        "as_of": as_of,
        "rules": {"severity": {k.value: v for k, v in SEVERITY.items()}, "confidence": CONFIDENCE},
        "tags": [tag.model_dump(mode="json") for tag in tags],
        "runs": runs,
    }
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "tags": len(tags)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
