"""Resolve explicit issuers to time-valid filing and news evidence in the pinned corpus."""

from __future__ import annotations

import re
import time
from uuid import uuid4

from robo_advisor.research.contracts import Citation, ResearchClaim, ResearchResult, Synthesis
from robo_advisor.research.documents import SUMMARY_MAX_LENGTH, SourceKind
from robo_advisor.research.graph import _json_response
from robo_advisor.research.trace import TraceStep, public_url, redact

NEWS = (SourceKind.NAVER_NEWS, SourceKind.RSS)
SEARCH_TERMS = ("실적", "분기보고서", "반기보고서", "사업보고서", "영업")


def _compact(text):
    return re.sub(r"[^0-9A-Za-z가-힣]", "", text).casefold()


class IssuerEvidence:
    def __init__(self, documents):
        self.documents = documents
        self.companies = {
            document.metadata["stock_code"]: document.metadata["corp_name"]
            for document in documents
            if document.source == SourceKind.DART
            and re.fullmatch(r"[0-9]{6}", document.metadata.get("stock_code", ""))
            and len(_compact(document.metadata.get("corp_name", ""))) >= 3
        }

    def find(self, question, as_of):
        compact = _compact(question)
        tickers = set(re.findall(r"(?<!\d)\d{6}(?!\d)", question))
        issuers = [
            (code, name)
            for code, name in self.companies.items()
            if code in tickers or _compact(name) in compact
        ]
        if len(issuers) != 1:
            return ()
        code, name = issuers[0]
        if tickers and tickers != {code}:
            return ()
        target = _compact(name)
        filings, news = [], []
        for document in self.documents:
            if document.available_at > as_of:
                continue
            if document.source == SourceKind.DART and document.metadata.get("stock_code") == code:
                filings.append(document)
            elif document.source in NEWS and target in _compact(
                f"{document.title} {document.summary}"
            ):
                news.append(document)
        if not filings or not news:
            return ()

        def score(document):
            topic = any(word in document.title for word in SEARCH_TERMS)
            return ("실적" in question and topic, document.published_at, document.doc_id)

        return tuple(
            sorted(filings, key=score, reverse=True)[:2] + sorted(news, key=score, reverse=True)[:2]
        )


def synthesize_issuer(question, as_of, *, index, llm, fallback, secrets=(), detailed=False):
    """Use one synthesis call for exact, cross-source issuer evidence.

    Ambiguous or insufficient queries retain the normal agentic graph.
    """
    started = time.monotonic()
    evidence = index.find(question, as_of)
    if not evidence:
        return fallback(question, as_of)
    try:
        return _synthesize(question, as_of, evidence, llm, started, secrets, detailed=detailed)
    except (ValueError, TypeError, RuntimeError):
        if detailed:
            return fallback(question, as_of)
        return _evidence_excerpt(question, as_of, evidence, started, secrets)


def _evidence_excerpt(question, as_of, evidence, started, secrets):
    filing = next(document for document in evidence if document.source == SourceKind.DART)
    news = next(document for document in evidence if document.source in NEWS)
    claims = []
    for label, document in (("공시 원문 근거", filing), ("금융 뉴스 원문 근거", news)):
        excerpt = redact(document.summary[:240].strip() or document.title, secrets=secrets)
        claims.append(
            ResearchClaim(
                text=f"{label} · {excerpt}",
                citations=(
                    Citation(
                        doc_id=document.doc_id,
                        url=public_url(str(document.url), secrets=secrets),
                        published_at=document.published_at,
                        available_at=document.available_at,
                    ),
                ),
            )
        )
    return ResearchResult(
        trace_id=str(uuid4()),
        question=redact(question, secrets=secrets),
        as_of=as_of,
        status="completed",
        result_kind="evidence_excerpt",
        claims=tuple(claims),
        retries=0,
        trace=(
            TraceStep(
                step="retrieve",
                tool="issuer_index",
                query=redact(question, secrets=secrets),
                source_ids=(filing.doc_id, news.doc_id),
                validation=("exact_issuer_publication_and_availability", "source_excerpt_only"),
                retries=0,
                elapsed_ms=(time.monotonic() - started) * 1000,
            ),
        ),
    )


def _synthesize(question, as_of, evidence, llm, started, secrets, *, detailed):
    question = redact(question, secrets=secrets)
    citations = {
        document.doc_id: Citation(
            doc_id=document.doc_id,
            url=public_url(str(document.url), secrets=secrets),
            published_at=document.published_at,
            available_at=document.available_at,
        )
        for document in evidence
    }
    trace_id = str(uuid4())
    elapsed = (time.monotonic() - started) * 1000
    started = time.monotonic()
    result = _json_response(
        llm.generate(
            "synthesize" if detailed else "issuer_synthesize",
            {
                "trace_id": trace_id,
                "question": question,
                "as_of": as_of.isoformat(),
                "requirements": (
                    "Give a structured comparison, cite both a DART filing and financial news, "
                    "distinguish announcements from interpretation and state uncertainty."
                    if detailed
                    else "Return exactly two concise claims, each at most 75 Korean characters. "
                    "Compare the filing and a related news risk. "
                    "Cite both types and state uncertainty."
                ),
                "schema": Synthesis.model_json_schema(),
                "sources": [
                    {
                        "doc_id": document.doc_id,
                        "source": document.source,
                        "title": redact(document.title, secrets=secrets),
                        "summary": redact(
                            document.summary[: min(SUMMARY_MAX_LENGTH, 500)], secrets=secrets
                        ),
                        "published_at": document.published_at.isoformat(),
                        "available_at": document.available_at.isoformat(),
                    }
                    for document in evidence
                ],
            },
        ),
        Synthesis,
    )
    used = {source for claim in result.claims for source in claim.source_ids}
    types = {document.source for document in evidence if document.doc_id in used}
    if used - citations.keys() or SourceKind.DART not in types or not types.intersection(NEWS):
        raise ValueError("issuer synthesis requires both filing and news citations")
    claims = tuple(
        ResearchClaim(
            text=redact(claim.text, secrets=secrets),
            citations=tuple(citations[source] for source in dict.fromkeys(claim.source_ids)),
        )
        for claim in result.claims
    )
    steps = [
        TraceStep(
            step="retrieve",
            tool="issuer_index",
            query=question,
            source_ids=tuple(citations),
            validation=("exact_issuer_publication_and_availability",),
            retries=0,
            elapsed_ms=elapsed,
        ),
        TraceStep(
            step="synthesize",
            tool="llm",
            query=question,
            source_ids=tuple(sorted(used)),
            validation=("filing_and_news_citations_verified",),
            retries=0,
            elapsed_ms=(time.monotonic() - started) * 1000,
        ),
    ]
    return ResearchResult(
        trace_id=trace_id,
        question=question,
        as_of=as_of,
        status="completed",
        claims=claims,
        retries=0,
        trace=tuple(steps),
    )
