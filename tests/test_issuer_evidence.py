"""Issuer fast-path sources must be exact, available, and drawn from both families."""

from datetime import datetime, timezone
from types import SimpleNamespace

from robo_advisor.research.documents import SourceKind
from robo_advisor.research.issuer_evidence import IssuerEvidence, synthesize_issuer

AT = datetime(2026, 12, 3, tzinfo=timezone.utc)
EARLY = datetime(2026, 12, 1, tzinfo=timezone.utc)
LATE = datetime(2026, 12, 4, tzinfo=timezone.utc)


def document(doc_id, source, *, available=EARLY, title="삼성전자 실적"):
    filing = source == SourceKind.DART
    return SimpleNamespace(
        doc_id=doc_id,
        source=source,
        metadata={"corp_name": "삼성전자", "stock_code": "005930"} if filing else {},
        title=title,
        summary=title,
        url="https://dart.fss.or.kr/notice" if filing else "https://www.hankyung.com/news",
        published_at=EARLY,
        available_at=available,
    )


def test_direct_issuer_synthesizes_only_available_filing_and_news():
    index = IssuerEvidence(
        [
            document("filing", SourceKind.DART),
            document("news", SourceKind.NAVER_NEWS),
            document("future", SourceKind.RSS, available=LATE),
            document("unrelated", SourceKind.NAVER_NEWS, title="다른 기업"),
        ]
    )

    def generate(stage, payload):
        assert stage == "issuer_synthesize"
        assert {source["doc_id"] for source in payload["sources"]} == {"filing", "news"}
        return '{"claims":[{"text":"공시와 뉴스의 실적 비교","source_ids":["filing","news"]}]}'

    outcome = synthesize_issuer(
        "005930 삼성전자 실적",
        AT,
        index=index,
        llm=SimpleNamespace(generate=generate),
        fallback=lambda *_: None,
    )
    assert outcome.status == "completed"
    assert [step.tool for step in outcome.trace] == ["issuer_index", "llm"]


def test_incomplete_or_ambiguous_issuer_uses_normal_graph():
    index = IssuerEvidence([document("filing", SourceKind.DART)])

    def fallback(*_):
        return "fallback"

    assert synthesize_issuer("005930", AT, index=index, llm=None, fallback=fallback) == "fallback"
    assert not index.find("005930과 000660 비교", AT)


def test_provider_timeout_returns_labeled_excerpts_without_another_call():
    index = IssuerEvidence(
        [document("filing", SourceKind.DART), document("news", SourceKind.NAVER_NEWS)]
    )

    def fail(*_):
        raise RuntimeError("provider timeout")

    outcome = synthesize_issuer(
        "005930",
        AT,
        index=index,
        llm=SimpleNamespace(generate=fail),
        fallback=fail,
    )
    assert outcome.result_kind == "evidence_excerpt"
    assert {item.citations[0].doc_id for item in outcome.claims} == {"filing", "news"}
    assert all("원문 근거" in item.text for item in outcome.claims)


def test_detailed_job_uses_separate_cache_key_and_runner():
    from robo_advisor.api.cache import ResearchCache, ResearchJobs

    index = IssuerEvidence([document("filing", SourceKind.DART), document("news", SourceKind.RSS)])

    def unavailable(*_):
        raise RuntimeError("provider timeout")

    excerpt = synthesize_issuer(
        "005930",
        AT,
        index=index,
        llm=SimpleNamespace(generate=unavailable),
        fallback=unavailable,
    )
    full = excerpt.model_copy(update={"result_kind": "agent_report"})
    cache = ResearchCache()
    service = ResearchJobs(
        lambda *_: excerpt,
        cache,
        model_id="a" * 64,
        artifact_version="b" * 64,
        detailed_runner=lambda *_: full,
    )
    try:
        cache.put(service._key("005930", AT), excerpt)
        assert service.cached("005930", AT).result_kind == "evidence_excerpt"
        assert service.cached("005930", AT, detailed=True) is None
        job_id = service.submit("005930", AT, detailed=True)
        service._executor.shutdown(wait=True)
        assert service.job(job_id).result.result_kind == "agent_report"
        assert service.cached("005930", AT).result_kind == "evidence_excerpt"
    finally:
        service.close()


def test_detailed_issuer_uses_full_synthesis_without_excerpt_fallback():
    index = IssuerEvidence([document("filing", SourceKind.DART), document("news", SourceKind.RSS)])

    def generate(stage, payload):
        assert stage == "synthesize"
        assert len(payload["sources"]) == 2
        return '{"claims":[{"text":"두 출처에 근거한 비교","source_ids":["filing","news"]}]}'

    outcome = synthesize_issuer(
        "005930",
        AT,
        index=index,
        llm=SimpleNamespace(generate=generate),
        fallback=lambda *_: None,
        detailed=True,
    )
    assert outcome.result_kind == "agent_report"
    assert len(outcome.claims[0].citations) == 2
