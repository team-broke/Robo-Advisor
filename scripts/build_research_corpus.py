"""DART 공시, NAVER API HUB 뉴스 검색, 허용 RSS에서 리서치 문서 묶음(documents.jsonl·manifest)을 만든다(#209).

수집은 robots.txt와 호스트별 1초 간격을 지키는 PoliteClient로 한다. 저장 필드는 제목·300자 이내 요약·
게시 시각·원문 URL·출처뿐이다. 결과는 교육 목적 전용이며 재배포하지 않는다(출력 폴더는 Git 제외).
RSS는 최근 항목만 제공하므로 ``--existing``으로 이전 묶음을 넘겨 누적한다. 이미 저장된 문서의
가용 시각은 앞당기지 않는다(``ingest`` 규칙).

API는 manifest의 SHA-256으로 문서 묶음을 검증해 연다.

    python scripts/build_research_corpus.py --output ~/ra-research/corpus \\
        --existing ~/ra-research/corpus-prev/documents.jsonl --dart-days 90
    # API: API_RESEARCH_MANIFEST=<output>/manifest.json API_RESEARCH_MANIFEST_SHA256=<출력된 해시>
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from robo_advisor.research.ingestion import ingest, load_documents, save_documents
from robo_advisor.research.sources.dart import DartAdapter
from robo_advisor.research.sources.http import PoliteClient, SourceError, load_sources_config
from robo_advisor.research.sources.naver import NaverNewsAdapter
from robo_advisor.research.sources.rss import RSSAdapter

# KODEX 200TR 구성 상위 대형주(DART 고유번호 → 관련 자산). 2026-12-03 company.json으로 이름을 확인했다.
DART_CORPS = {
    "00126380": "삼성전자",
    "00164779": "SK하이닉스",
    "01515323": "LG에너지솔루션",
    "00877059": "삼성바이오로직스",
    "00164742": "현대자동차",
    "00106641": "기아",
    "00413046": "셀트리온",
    "00266961": "NAVER",
    "00688996": "KB금융지주",
    "00155319": "POSCO홀딩스",
}
DART_ASSET = "KODEX_200TR"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(config, *, dart_start: date, dart_end: date):
    """원천별 원문 후보와 수집 기록을 모은다. 한 원천이 실패해도 나머지는 계속한다."""
    client = PoliteClient(
        interval=config.request_interval, user_agent=config.user_agent, timeout=config.timeout
    )
    raws, report = [], []
    try:
        rss = RSSAdapter(client)
        for feed in config.rss_feeds:
            try:
                result = rss.fetch(feed)
            except SourceError as error:
                report.append({"source": feed.name, "status": "failed", "reason": str(error)})
                continue
            raws.extend(result.documents)
            report.append(
                {
                    "source": feed.name,
                    "status": "ok",
                    "documents": len(result.documents),
                    "skipped": len(result.skipped),
                }
            )
        naver = NaverNewsAdapter(client)
        for search in config.naver_news:
            name = f"naver:{search.query}"
            try:
                result = naver.fetch(search)
            except SourceError as error:
                report.append({"source": name, "status": "failed", "reason": str(error)})
                continue
            raws.extend(result.documents)
            report.append(
                {
                    "source": name,
                    "status": "ok",
                    "documents": len(result.documents),
                    "skipped": len(result.skipped),
                }
            )
        dart = DartAdapter(client, page_count=config.dart.page_count)
        for corp_code, name in DART_CORPS.items():
            try:
                result = dart.fetch(
                    dart_start,
                    dart_end,
                    corp_code=corp_code,
                    related_assets={corp_code: (DART_ASSET,)},
                )
            except SourceError as error:
                report.append({"source": f"dart:{name}", "status": "failed", "reason": str(error)})
                continue
            raws.extend(result.documents)
            report.append(
                {"source": f"dart:{name}", "status": "ok", "documents": len(result.documents)}
            )
        statuses = collections.Counter(
            f"{log.kind}:{log.status_code}" for log in client.request_logs if log.kind != "blocked"
        )
        blocked = sum(1 for log in client.request_logs if log.kind == "blocked")
        intervals = [log.interval for log in client.request_logs if log.interval is not None]
    finally:
        client.close()
    requests = {
        "total": sum(statuses.values()),
        "by_status": dict(statuses),
        "robots_blocked": blocked,
        "min_interval_seconds": min(intervals) if intervals else None,
    }
    return raws, report, requests


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--existing", type=Path, help="누적할 이전 documents.jsonl")
    parser.add_argument("--config", type=Path, default=Path("config/research_sources.yaml"))
    parser.add_argument("--dart-days", type=int, default=90)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    config = load_sources_config(args.config)
    today = datetime.now(timezone.utc).astimezone().date()
    start = today - timedelta(days=args.dart_days)
    raws, report, requests = collect(config, dart_start=start, dart_end=today)
    existing = load_documents(args.existing) if args.existing else ()
    result = ingest(raws, existing)
    args.output.mkdir(parents=True)
    documents_path = save_documents(result.documents, args.output / "documents.jsonl")
    by_source = collections.Counter(doc.source.value for doc in result.documents)
    manifest = {
        "schema_version": 1,
        "kind": "research_documents",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "documents": {"path": "documents.jsonl", "sha256": _sha256(documents_path)},
        "counts": {
            "documents": len(result.documents),
            "by_source": dict(by_source),
            "added": len(result.added),
            "dropped": collections.Counter(item.reason for item in result.dropped),
            "existing": len(existing),
        },
        "dart_window": [start.isoformat(), today.isoformat()],
        "sources": report,
        "requests": requests,
        "usage": "교육 목적 전용. 원문 재배포 금지. 저장 필드: 제목·300자 이내 요약·게시 시각·URL",
    }
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = {
        "manifest": str(manifest_path),
        "sha256": _sha256(manifest_path),
        "counts": manifest["counts"],
        "sources": report,
        "requests": requests,
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
