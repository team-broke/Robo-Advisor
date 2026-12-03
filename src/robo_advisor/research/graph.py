"""계획·검색·근거 검증·합성과 상한이 있는 재검색 그래프."""

from __future__ import annotations

import argparse
import json
import re
import time
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, StateGraph

from robo_advisor.config import get_settings
from robo_advisor.research.contracts import (
    Citation,
    CompactResearch,
    EvidenceReview,
    QueryPlan,
    ResearchClaim,
    ResearchOptions,
    ResearchRequest,
    ResearchResult,
    Synthesis,
)
from robo_advisor.research.documents import SUMMARY_MAX_LENGTH
from robo_advisor.research.ingestion import ResearchDocument, canonical_url
from robo_advisor.research.llm import HttpResearchLLM, ResearchLLM
from robo_advisor.research.trace import TraceStep, public_url, redact
from robo_advisor.research.vector_store import ResearchVectorStore, SearchHit


class ResearchState(TypedDict):
    """실행 중 상태. hits와 모델 원문은 공개 결과에 포함하지 않는다."""

    trace_id: str
    query: str
    rewrite_query: str | None
    hits: tuple[SearchHit, ...]
    verified: tuple[SearchHit, ...]
    claims: tuple[ResearchClaim, ...]
    problems: tuple[str, ...]
    retries: int
    trace: tuple[TraceStep, ...]


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


_FENCED = re.compile(r"\A\s*```(?:json)?\s*\n(?P<body>.*?)\n?```\s*\Z", re.DOTALL)


def _json_response(text, schema):
    def nonfinite(_):
        raise ValueError("nonfinite JSON")

    # Anthropic 모델은 JSON 하나를 ```json 코드 블록으로 감싸 답하기도 한다(#209).
    # 응답 전체가 코드 블록 하나일 때만 벗기고, 앞뒤 설명이 붙은 응답은 그대로 거부한다.
    fenced = _FENCED.match(text)
    if fenced:
        text = fenced.group("body")
    data = json.loads(text, object_pairs_hook=_unique_object, parse_constant=nonfinite)
    return schema.model_validate(data)


ISSUER_REQUIREMENT = "Cite both a DART filing and financial news."


def _review_hits(expected, review):
    ids = [item.doc_id for item in review.evidence]
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError("review must assess every retrieved source exactly once")
    if any(
        pair.left not in expected or pair.right not in expected or pair.left == pair.right
        for pair in review.conflicts
    ):
        raise ValueError("conflicts must reference distinct retrieved sources")
    return review.evidence


COMPACT_TIME_BUDGET_S = 4.0  # 이 시간을 넘기면 재검색하지 않고 확인된 근거로 마친다.
EXCERPT_LIMIT = 2


def _cited_claims(hits, drafts, *, secrets, aliases=None, lenient=False):
    """주장마다 확인된 출처만 인용한다.

    lenient이면 확인되지 않은 출처 ID는 빼고, 남는 출처가 없는 주장만 버린다(compact 가드레일).
    """
    sources = {
        hit.doc_id: Citation(
            doc_id=hit.doc_id,
            url=hit.url,
            published_at=hit.published_at,
            available_at=hit.available_at,
        )
        for hit in hits
    }
    if aliases is not None:
        sources = {
            alias: sources[hit.doc_id] for alias, hit in aliases.items() if hit.doc_id in sources
        }
    if lenient:
        drafts = [
            draft.model_copy(
                update={"source_ids": [sid for sid in draft.source_ids if sid in sources]}
            )
            for draft in drafts
        ]
        drafts = [draft for draft in drafts if draft.source_ids]
    if not drafts or any(
        source_id not in sources for draft in drafts for source_id in draft.source_ids
    ):
        raise ValueError("missing or unknown citation")
    return tuple(
        ResearchClaim(
            text=redact(draft.text, secrets=secrets),
            citations=tuple(sources[source_id] for source_id in dict.fromkeys(draft.source_ids)),
        )
        for draft in drafts
    )


def _excerpt_result(final, request, question, trace_id, secrets):
    """주장을 만들지 못했지만 관련이 확인된 출처가 있으면 원문 발췌로 답한다.

    관련도 평가 자체가 실패한 경우(모델 오류·시간 초과)에만 검색 상위 문서를 쓴다.
    관련 없다고 판정된 문서는 발췌하지 않는다.
    """
    problems = set(final["problems"])
    sources = final["verified"]
    if not sources and problems & {"invalid_review_or_draft"}:
        sources = final["hits"]
    sources = tuple(sources)[:EXCERPT_LIMIT]
    if not sources or problems & {"conflicting_evidence"}:
        return None
    claims = tuple(
        ResearchClaim(
            text=redact(
                f"관련 원문 근거 · {(hit.summary or hit.title)[:240].strip()}", secrets=secrets
            ),
            citations=(
                Citation(
                    doc_id=hit.doc_id,
                    url=hit.url,
                    published_at=hit.published_at,
                    available_at=hit.available_at,
                ),
            ),
        )
        for hit in sources
    )
    return ResearchResult(
        trace_id=trace_id,
        question=question,
        as_of=request.as_of,
        status="completed",
        result_kind="evidence_excerpt",
        claims=claims,
        retries=final["retries"],
        trace=(
            *final["trace"],
            TraceStep(
                step="synthesize",
                tool="rules",
                query=final["query"],
                source_ids=tuple(hit.doc_id for hit in sources),
                validation=(*dict.fromkeys(final["problems"]), "source_excerpt_only"),
                retries=final["retries"],
                elapsed_ms=0.0,
            ),
        ),
    )


def run_research(
    question_or_ticker: str,
    as_of,
    *,
    store=None,
    llm: ResearchLLM | None = None,
    options: ResearchOptions | None = None,
    compact: bool = False,
    asset: str | None = None,
    issuer_documents: tuple[ResearchDocument, ...] = (),
) -> ResearchResult:
    """관측 시점까지의 근거만 사용하고 실패를 명시한 인용 결과를 반환한다.

    max_retries는 최초 검색 이후 허용하는 쿼리 재작성 횟수다. 구조화 응답 오류와
    검색·모델 오류도 같은 예산을 쓰며, 원문 오류 메시지는 기록하지 않는다.
    """
    request = ResearchRequest(question=question_or_ticker, as_of=as_of)
    run_started = time.monotonic()
    options = options or ResearchOptions()
    settings = get_settings()
    secrets = (settings.llm_api_key.get_secret_value(),) if settings.llm_api_key else ()
    llm = llm if llm is not None else HttpResearchLLM(settings)
    store = store if store is not None else ResearchVectorStore()
    question = redact(request.question, secrets=secrets)

    def record(state, step, started, problems, *, query=None, hits=(), tool=None):
        return (
            *state["trace"],
            TraceStep.model_validate(
                redact(
                    {
                        "step": step,
                        "tool": tool or ("vector_store" if step == "retrieve" else "llm"),
                        "query": state["query"] if query is None else query,
                        "source_ids": [hit.doc_id for hit in hits],
                        "validation": list(problems) or ["passed"],
                        "retries": state["retries"],
                        "elapsed_ms": max(0.0, (time.monotonic() - started) * 1000),
                    },
                    secrets=secrets,
                )
            ),
        )

    def generate(stage, state, schema, hits=()):
        payload = {
            "trace_id": state["trace_id"],
            "question": question,
            "query": state["query"],
            "as_of": request.as_of.isoformat(),
            "problems": list(state["problems"]),
            "schema": schema.model_json_schema(),
            "sources": [
                {
                    "doc_id": hit.doc_id,
                    "title": hit.title,
                    "summary": hit.summary,
                    "url": hit.url,
                    "published_at": hit.published_at,
                    "available_at": hit.available_at,
                }
                for hit in hits
            ],
        }
        return _json_response(llm.generate(stage, payload), schema)

    def plan(state):
        started = time.monotonic()
        if compact:
            query = " ".join(question.split())
            return {
                "query": query,
                "trace": record(state, "plan", started, (), query=query, tool="rules"),
            }
        try:
            query = redact(generate("plan", state, QueryPlan).query.strip(), secrets=secrets)
            problems = ()
        except Exception:
            query, problems = state["query"], ("invalid_plan_response",)
        return {
            "query": query,
            "problems": problems,
            "trace": record(state, "plan", started, problems, query=query),
        }

    def retrieve(state):
        started, hits, rejected = time.monotonic(), {}, []
        urls = set()
        try:
            if issuer_documents:
                found = tuple(
                    SearchHit(
                        doc.doc_id,
                        0.0,
                        str(doc.url),
                        doc.title,
                        doc.summary,
                        doc.source.value,
                        doc.published_at.isoformat(),
                        doc.available_at.isoformat(),
                    )
                    for doc in issuer_documents
                )
            else:
                filters = {"asset": asset} if asset and not state["retries"] else {}
                found = store.search(
                    state["query"], as_of=request.as_of, n_results=options.n_results, **filters
                )
            for hit in found:
                try:
                    if redact(hit.doc_id, secrets=secrets) != hit.doc_id:
                        raise ValueError("source ID must not contain sensitive data")
                    citation = Citation(
                        doc_id=redact(hit.doc_id, secrets=secrets),
                        url=public_url(hit.url, secrets=secrets),
                        published_at=hit.published_at,
                        available_at=hit.available_at,
                    )
                    if (
                        citation.published_at > request.as_of
                        or citation.available_at > request.as_of
                    ):
                        rejected.append("future_source_excluded")
                        continue
                    if not 0 <= hit.distance <= options.max_distance:
                        rejected.append("low_similarity_excluded")
                        continue
                    url_identity = canonical_url(str(citation.url))
                    if citation.doc_id in hits or url_identity in urls:
                        rejected.append("duplicate_source_excluded")
                        continue
                    urls.add(url_identity)
                    hits[citation.doc_id] = SearchHit(
                        citation.doc_id,
                        hit.distance,
                        str(citation.url),
                        redact(hit.title, secrets=secrets),
                        redact(hit.summary[:SUMMARY_MAX_LENGTH], secrets=secrets),
                        hit.source,
                        citation.published_at.isoformat(),
                        citation.available_at.isoformat(),
                    )
                except (ValueError, TypeError, AttributeError):
                    rejected.append("invalid_source_excluded")
            problems = ()
        except Exception:
            hits, problems = {}, ("retrieval_error",)
        hits = tuple(hits.values())
        return {
            "hits": hits,
            "verified": (),
            "claims": (),
            "rewrite_query": None,
            "problems": problems,
            "trace": record(
                state,
                "retrieve",
                started,
                (*problems, *dict.fromkeys(rejected)),
                hits=hits,
                tool="issuer_index" if issuer_documents else "vector_store",
            ),
        }

    def verify(state):
        started, hits, verified = time.monotonic(), state["hits"], ()
        problems = state["problems"]
        if not hits:
            problems = (*problems, "missing_citations")
        elif len(hits) < options.min_evidence:
            problems = (*problems, "insufficient_evidence")
        else:
            try:
                review = generate("verify", state, EvidenceReview, hits)
                selected = {
                    item.doc_id
                    for item in _review_hits({hit.doc_id for hit in hits}, review)
                    if item.relevance >= options.min_relevance
                }
                verified = tuple(hit for hit in hits if hit.doc_id in selected)
                if review.conflicts:
                    problems = ("conflicting_evidence",)
                elif len(verified) < options.min_evidence:
                    problems = ("insufficient_relevance",)
            except Exception:
                problems = ("invalid_verification_response",)
        return {
            "problems": problems,
            "verified": verified,
            "trace": record(state, "verify", started, problems, hits=verified),
        }

    def rewrite(state):
        started = time.monotonic()
        next_state = {**state, "retries": state["retries"] + 1}
        if compact:
            proposed = state["rewrite_query"]
            # Keep the original question if retrieval failed before the model had a chance
            # to suggest a targeted query.
            keywords = re.sub(
                r"최근|최신|뉴스에서|뉴스를|바탕으로|알려\s*주세요|설명해\s*주세요|무엇인가요",
                " ",
                question,
            )
            query = redact(" ".join((proposed or keywords).split()) or question, secrets=secrets)
            return {
                "retries": next_state["retries"],
                "query": query,
                "problems": (),
                "trace": record(next_state, "rewrite", started, (), query=query, tool="rules"),
            }
        try:
            query = redact(generate("rewrite", state, QueryPlan).query.strip(), secrets=secrets)
            problems = ()
        except Exception:
            query, problems = state["query"], ("invalid_rewrite_response",)
        return {
            "retries": next_state["retries"],
            "query": query,
            "problems": problems,
            "trace": record(next_state, "rewrite", started, problems, query=query),
        }

    def synthesize(state):
        started, claims = time.monotonic(), ()
        try:
            synthesis = generate("synthesize", state, Synthesis, state["verified"])
            claims = _cited_claims(state["verified"], synthesis.claims, secrets=secrets)
            problems = ()
        except Exception:
            problems = ("invalid_synthesis_or_citations",)
        return {
            "claims": claims,
            "problems": problems,
            "trace": record(state, "synthesize", started, problems, hits=state["verified"]),
        }

    def review_and_draft(state):
        started, hits = time.monotonic(), state["hits"]
        problems = state["problems"]
        verified, claims, correction = (), (), None
        if not hits:
            problems = (*problems, "missing_citations")
        elif len(hits) < options.min_evidence:
            problems = (*problems, "insufficient_evidence")
        else:
            aliases = {str(i): hit for i, hit in enumerate(hits, 1)}
            try:
                report = _json_response(
                    llm.generate(
                        "review_and_draft",
                        {
                            "question": question,
                            "query": state["query"],
                            "as_of": request.as_of.isoformat(),
                            "asset": asset,
                            "schema": CompactResearch.model_json_schema(),
                            "requirements": (
                                "Assess every source exactly once. If fewer than two are relevant "
                                "or evidence conflicts, return no claims and suggest "
                                "rewrite_query. "
                                "Otherwise give two short claims in the question's language, each "
                                "at most 90 characters, supported by relevant source IDs. "
                                "Related-asset articles can describe its underlying market "
                                "without naming the ticker. Don't imply that they directly "
                                "discuss the ETF. "
                                + (ISSUER_REQUIREMENT if issuer_documents else "")
                            ),
                            "sources": [
                                {
                                    "doc_id": alias,
                                    "title": hit.title[:150],
                                    "summary": hit.summary[:210],
                                    "published_at": hit.published_at,
                                    "source": hit.source,
                                }
                                for alias, hit in aliases.items()
                            ],
                        },
                    ),
                    CompactResearch,
                )
                assessed = _review_hits(aliases.keys(), report)
                selected = {
                    item.doc_id for item in assessed if item.relevance >= options.min_relevance
                }
                verified = tuple(hit for alias, hit in aliases.items() if alias in selected)
                correction = report.rewrite_query
                if report.conflicts:
                    problems = ("conflicting_evidence",)
                elif len(verified) < options.min_evidence:
                    problems = ("low_relevance",)
            except Exception:
                problems = ("invalid_review_or_draft",)
        trace = record(
            state,
            "verify",
            started,
            problems,
            hits=verified or hits,
            tool="llm" if len(hits) >= options.min_evidence else "rules",
        )
        if not problems:
            started = time.monotonic()
            try:
                claims = _cited_claims(
                    verified, report.claims, secrets=secrets, aliases=aliases, lenient=True
                )
                if issuer_documents:
                    used = {cite.doc_id for claim in claims for cite in claim.citations}
                    kinds = {hit.source for hit in verified if hit.doc_id in used}
                    if "dart" not in kinds or not kinds.intersection({"rss", "naver_news"}):
                        claims = ()
                        raise ValueError("issuer claims require filing and news evidence")
            except ValueError:
                problems = ("invalid_synthesis_or_citations",)
            trace = record(
                {**state, "trace": trace},
                "synthesize",
                started,
                problems,
                hits=verified,
                tool="rules",
            )
        return {
            "verified": verified,
            "claims": claims,
            "problems": problems,
            "rewrite_query": correction,
            "trace": trace,
        }

    def retry_or_end(state):
        if compact and not set(state["problems"]).intersection(
            {"missing_citations", "insufficient_evidence", "low_relevance", "conflicting_evidence"}
        ):
            return END
        if compact and time.monotonic() - run_started > COMPACT_TIME_BUDGET_S:
            return END
        return "rewrite" if state["retries"] < options.max_retries else END

    graph = StateGraph(ResearchState)
    for name, node in (
        ("plan", plan),
        ("retrieve", retrieve),
        ("verify", review_and_draft if compact else verify),
        ("rewrite", rewrite),
        ("synthesize", synthesize),
    ):
        graph.add_node(name, node)
    graph.set_entry_point("plan")
    graph.add_conditional_edges(
        "plan", lambda state: retry_or_end(state) if state["problems"] else "retrieve"
    )
    graph.add_edge("retrieve", "verify")
    graph.add_conditional_edges(
        "verify",
        lambda state: (
            retry_or_end(state) if state["problems"] else END if compact else "synthesize"
        ),
    )
    graph.add_conditional_edges(
        "rewrite", lambda state: retry_or_end(state) if state["problems"] else "retrieve"
    )
    graph.add_conditional_edges(
        "synthesize", lambda state: retry_or_end(state) if state["problems"] else END
    )
    initial = ResearchState(
        trace_id=str(uuid4()),
        query=question,
        rewrite_query=None,
        hits=(),
        verified=(),
        claims=(),
        problems=(),
        retries=0,
        trace=(),
    )
    final = graph.compile().invoke(initial, {"recursion_limit": 8 + options.max_retries * 5})
    failed = bool(final["problems"])
    if compact and failed:
        excerpt = _excerpt_result(final, request, question, initial["trace_id"], secrets)
        if excerpt is not None:
            return excerpt
    return ResearchResult(
        trace_id=initial["trace_id"],
        question=question,
        as_of=request.as_of,
        status="failed" if failed else "completed",
        claims=() if failed else final["claims"],
        reasons=(
            (*final["problems"], "retry_limit_exceeded")
            if failed and (not compact or final["retries"] >= options.max_retries)
            else final["problems"]
        ),
        retries=final["retries"],
        trace=final["trace"],
    )


def main(argv=None):
    """시점과 재검색 상한을 명시한 리서치 결과 JSON을 출력한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question_or_ticker")
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--path")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--min-evidence", type=int, default=2)
    parser.add_argument("--base-url")
    args = parser.parse_args(argv)
    try:
        result = run_research(
            args.question_or_ticker,
            args.as_of,
            store=ResearchVectorStore(args.path),
            llm=HttpResearchLLM(base_url=args.base_url),
            options=ResearchOptions(max_retries=args.max_retries, min_evidence=args.min_evidence),
        )
    except ValueError:
        parser.exit(2, "리서치 입력 또는 LLM_PROVIDER/LLM_MODEL/LLM_API_KEY 설정을 확인하세요.\n")
    print(result.model_dump_json(indent=2))
    return 1 if result.status == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
