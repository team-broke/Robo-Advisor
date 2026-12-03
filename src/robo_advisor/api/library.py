"""리서치 에이전트가 근거로 쓰는 수집 문서(뉴스·공시) 목록.

원문 재배포 금지 원칙에 따라 색인에 이미 있는 제목·300자 요약·원문 링크·시각만 돌려준다.
지금 시각에 아직 쓸 수 없는 문서(available_at이 미래)는 보여 주지 않는다.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from collections.abc import Iterable

from robo_advisor.research.ingestion import ResearchDocument


def library_page(
    documents: Iterable[ResearchDocument],
    *,
    now: datetime,
    source: str | None = None,
    query: str | None = None,
    asset: str | None = None,
    doc_id: str | None = None,
    limit: int = 30,
    offset: int = 0,
) -> dict:
    visible = [document for document in documents if document.available_at <= now]
    counts = Counter(document.source.value for document in visible)
    if doc_id:
        visible = [document for document in visible if document.doc_id == doc_id]
    if source:
        visible = [document for document in visible if document.source.value == source]
    if asset:
        visible = [document for document in visible if asset in document.related_assets]
    if query:
        needle = query.casefold()
        visible = [
            document
            for document in visible
            if needle in document.title.casefold()
            or needle in document.summary.casefold()
            or needle in document.source_name.casefold()
        ]
    visible.sort(key=lambda document: (document.published_at, document.doc_id), reverse=True)
    items = visible[offset : offset + limit]
    return {
        "total": len(visible),
        "offset": offset,
        "limit": limit,
        "counts": dict(sorted(counts.items())),
        "items": [
            {
                "doc_id": document.doc_id,
                "source": document.source.value,
                "source_name": document.source_name,
                "title": document.title,
                "summary": document.summary,
                "url": str(document.url),
                "published_at": document.published_at,
                "published_precision": document.published_precision,
                "available_at": document.available_at,
                "related_assets": list(document.related_assets),
            }
            for document in items
        ],
    }
