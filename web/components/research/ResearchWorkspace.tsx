"use client";

import { type FormEvent, useEffect, useRef, useState } from "react";

import { call } from "@/lib/source";

const sources = { dart: "DART 공시", naver_news: "NAVER 뉴스", rss: "RSS 뉴스" };
type Source = keyof typeof sources;
type Filters = { source: Source | ""; q: string; asset: string };
type Document = {
  doc_id: string;
  source: Source;
  source_name: string;
  title: string;
  summary: string;
  url: string;
  published_at: string;
  published_precision: "date" | "datetime";
  available_at: string;
  related_assets: string[];
};
type Page = { items: Document[]; counts: Partial<Record<Source, number>>; total: number };
type Citation = { doc_id: string; url: string };
const steps = { plan: "계획", retrieve: "검색", verify: "검증", rewrite: "질의 수정", synthesize: "종합" };
type Report = {
  status: "completed" | "failed";
  result_kind: "agent_report" | "evidence_excerpt";
  claims: { text: string; citations: Citation[] }[];
  trace: { step: keyof typeof steps; query: string; elapsed_ms: number }[];
};
type Job = { job_id: string; status: "queued" | "running" | "completed" | "failed"; result?: Report | null };
const initial: Filters = { source: "", q: "", asset: "" };
const input = "min-w-0 rounded-lg border border-line bg-transparent px-3 py-2 text-sm placeholder:text-ink-3";
const button = "rounded-lg border border-line px-3 py-2 text-sm text-ink-2 hover:text-ink disabled:opacity-50";
const dateTime = new Intl.DateTimeFormat("ko-KR", { timeZone: "Asia/Seoul", dateStyle: "medium", timeStyle: "short" });
const dateOnly = new Intl.DateTimeFormat("ko-KR", { timeZone: "Asia/Seoul", dateStyle: "medium" });

function getDocuments(filters: Partial<Filters> & { doc_id?: string }, offset: number, signal?: AbortSignal) {
  const query = new URLSearchParams({ offset: String(offset) });
  for (const [name, value] of Object.entries(filters)) if (value) query.set(name, value);
  return call<Page>(`research/documents?${query}`, { signal });
}

function Detail({ doc }: { doc: Document }) {
  return (
    <>
      <p className="text-xs text-ink-3">{sources[doc.source]} · {doc.source_name}</p>
      <h2 className="mt-2 break-words text-xl font-medium">{doc.title}</h2>
      <dl className="my-4 grid gap-2 text-sm text-ink-2 sm:grid-cols-2">
        <div><dt className="text-xs text-ink-3">게시 시각</dt><dd>{(doc.published_precision === "date" ? dateOnly : dateTime).format(new Date(doc.published_at))}</dd></div>
        <div><dt className="text-xs text-ink-3">에이전트 이용 가능 시각</dt><dd>{dateTime.format(new Date(doc.available_at))}</dd></div>
      </dl>
      <p className="whitespace-pre-line break-words text-sm leading-relaxed text-ink-2">{doc.summary || "등록된 요약이 없어요."}</p>
      {doc.related_assets.length > 0 && (
        <ul aria-label="관련 자산" className="mt-4 flex flex-wrap gap-2 text-xs text-ink-2">
          {doc.related_assets.map((asset) => <li key={asset} className="rounded-md border border-line px-2 py-1">{asset}</li>)}
        </ul>
      )}
      <a href={doc.url} target="_blank" rel="noreferrer" className="mt-5 inline-block text-sm underline underline-offset-4">원문 열기 ↗</a>
    </>
  );
}

function ResearchQuestion({ openCitation }: { openCitation: (citation: Citation) => void }) {
  const [question, setQuestion] = useState("");
  const [report, setReport] = useState<Report | null>(null);
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const request = useRef<AbortController | null>(null);
  useEffect(() => () => request.current?.abort(), []);

  async function ask(event: FormEvent) {
    event.preventDefault();
    if (!question.trim() || request.current) return;
    const controller = new AbortController();
    request.current = controller;
    const { signal } = controller;
    setReport(null);
    setBusy(true);
    setMessage("질문을 접수하는 중이에요.");

    try {
      const reply = await call<Report | Job>("research", {
        method: "POST", signal,
        body: JSON.stringify({ question: question.trim(), as_of: new Date().toISOString(), detailed: true }),
      });
      if (!reply.ok) {
        if (!signal.aborted) setMessage("리서치 서비스에 연결할 수 없어요. 다시 시도해 주세요.");
        return;
      }
      if (!("job_id" in reply.value)) {
        setReport(reply.value);
        setMessage("");
        return;
      }

      const deadline = Date.now() + 90_000;
      while (!signal.aborted && Date.now() < deadline) {
        await new Promise((resolve) => setTimeout(resolve, 1000));
        if (signal.aborted) return;
        const job = await call<Job>(`research/jobs/${encodeURIComponent(reply.value.job_id)}`, { signal });
        if (signal.aborted) return;
        if (!job.ok) {
          setMessage(job.status === 404 ? "리서치 요청이 만료됐어요. 다시 질문해 주세요." : "리서치 진행 상태를 확인할 수 없어요.");
          return;
        }
        if (job.value.status === "completed" || job.value.status === "failed") {
          setReport(job.value.result ?? null);
          setMessage(job.value.result ? "" : "검증된 근거를 모으지 못했어요. 질문의 범위를 좁혀 다시 시도해 주세요.");
          return;
        }
        setMessage(job.value.status === "queued" ? "리서치가 대기 중이에요." : "문서를 검색하고 출처를 검증하는 중이에요.");
      }
      if (!signal.aborted) setMessage("응답 대기 시간이 지났어요. 다시 질문해 주세요.");
    } finally {
      request.current = null;
      if (!signal.aborted) setBusy(false);
    }
  }

  return (
    <section className="glass space-y-4 rounded-2xl p-4 sm:p-5">
      <h2 className="text-base font-medium">에이전트에게 묻기</h2>
      <form onSubmit={ask} className="flex gap-2">
        <input aria-label="리서치 질문" value={question} onChange={(event) => setQuestion(event.target.value)} maxLength={1000} placeholder="예: 최근 SPY의 위험 요인은?" className={`${input} flex-1`} required />
        <button disabled={busy || !question.trim()} className={button}>질문하기</button>
      </form>
      {message && <p role="status" className="text-sm text-ink-2">{message}</p>}
      {report && (
        <div className="space-y-4">
          {report.status === "failed" && <p role="status" className="text-sm text-ink-2">질문에 답할 만큼 검증된 출처를 찾지 못했어요.</p>}
          {report.result_kind === "evidence_excerpt" && <p className="text-sm text-ink-2">검색한 원문에서 발췌한 근거예요.</p>}
          <ul className="space-y-3">
            {report.claims.map((claim, i) => (
              <li key={i} className="border-t border-line pt-3 text-sm leading-relaxed">
                <p>{claim.text}</p>
                <div className="mt-1 flex flex-wrap gap-2">
                  {claim.citations.map((citation, index) => (
                    <button key={citation.doc_id} type="button" onClick={() => openCitation(citation)} className="break-all text-xs text-ink-2 underline underline-offset-4" title={citation.url}>
                      출처 {index + 1} · {new URL(citation.url).hostname}
                    </button>
                  ))}
                </div>
              </li>
            ))}
          </ul>
          {report.trace.length > 0 && (
            <details className="rounded-xl border border-line p-3 text-sm">
              <summary className="cursor-pointer">에이전트 실행 기록</summary>
              <ol className="mt-2 space-y-2">
                {report.trace.map(({ step, query, elapsed_ms }, i) => (
                  <li key={i} className="break-words text-ink-2">{steps[step]} · {query} <span className="text-xs text-ink-3">({Math.round(elapsed_ms)}ms)</span></li>
                ))}
              </ol>
            </details>
          )}
        </div>
      )}
    </section>
  );
}

export function ResearchWorkspace() {
  const [filters, setFilters] = useState<Filters>(initial);
  const [search, setSearch] = useState({ q: "", asset: "" });
  const [page, setPage] = useState<Page | null>(null);
  const [picked, setPicked] = useState<Document | null>(null);
  const [external, setExternal] = useState<Citation | null>(null);
  const [pending, setPending] = useState(true);
  const [error, setError] = useState("");
  const [reload, setReload] = useState(0);
  const listRequest = useRef<AbortController | null>(null);
  const citationRequest = useRef<AbortController | null>(null);
  const detail = useRef<HTMLElement>(null);

  useEffect(() => {
    const controller = new AbortController();
    listRequest.current = controller;
    void getDocuments(filters, 0, controller.signal).then((result) => {
      if (controller.signal.aborted) return;
      if (result.ok) setPage(result.value);
      else setError("문서 목록을 불러오지 못했어요.");
      setPending(false);
    });
    return () => controller.abort();
  }, [filters, reload]);
  useEffect(() => () => citationRequest.current?.abort(), []);

  function selectFilters(next: Filters) {
    listRequest.current?.abort();
    citationRequest.current?.abort();
    setPicked(null);
    setExternal(null);
    setPage(null);
    setError("");
    setPending(true);
    setFilters(next);
  }

  async function more() {
    if (!page || pending) return;
    const controller = listRequest.current;
    setError("");
    setPending(true);
    const result = await getDocuments(filters, page.items.length, controller?.signal);
    if (controller?.signal.aborted) return;
    if (result.ok) setPage({ ...result.value, items: [...page.items, ...result.value.items] });
    else setError("추가 문서를 불러오지 못했어요.");
    setPending(false);
  }

  function select(doc: Document | null, citation: Citation | null) {
    setPicked(doc);
    setExternal(citation);
    detail.current?.focus({ preventScroll: true });
    detail.current?.scrollIntoView({ block: "nearest" });
  }

  async function openCitation(citation: Citation) {
    citationRequest.current?.abort();
    const controller = new AbortController();
    citationRequest.current = controller;
    const loaded = page?.items.find((doc) => doc.doc_id === citation.doc_id);
    if (loaded) {
      select(loaded, null);
      return;
    }
    const result = await getDocuments({ doc_id: citation.doc_id }, 0, controller.signal);
    if (controller.signal.aborted) return;
    const doc = result.ok ? result.value.items[0] ?? null : null;
    select(doc, doc ? null : citation);
  }

  const listed = page?.items ?? [];
  const selected = external ? null : picked ?? listed[0];
  const docs = picked && !listed.some((doc) => doc.doc_id === picked.doc_id) ? [picked, ...listed] : listed;

  return (
    <div className="space-y-5">
      <h1 className="text-2xl font-medium tracking-tight">뉴스·공시</h1>
      <div className="grid items-stretch gap-4 lg:grid-cols-[minmax(260px,0.85fr)_minmax(0,1.15fr)]">
        <section aria-label="수집 문서" className="glass min-w-0 rounded-2xl p-4 sm:p-5">
          <div className="flex flex-wrap gap-2" aria-label="출처 필터">
            <button type="button" aria-pressed={!filters.source} className={`${button} aria-pressed:bg-tint/[0.08] aria-pressed:text-ink`} onClick={() => selectFilters({ ...filters, source: "" })}>전체</button>
            {(Object.keys(sources) as Source[]).map((source) => (
              <button key={source} type="button" aria-pressed={filters.source === source} className={`${button} aria-pressed:bg-tint/[0.08] aria-pressed:text-ink`} onClick={() => selectFilters({ ...filters, source })}>
                {sources[source]}{page ? ` ${page.counts[source] ?? 0}` : ""}
              </button>
            ))}
          </div>
          <form className="my-4 flex flex-wrap gap-2" onSubmit={(event) => {
            event.preventDefault();
            selectFilters({ ...filters, q: search.q.trim(), asset: search.asset.trim().toUpperCase() });
          }}>
            <input aria-label="문서 검색" placeholder="제목·요약 검색" maxLength={100} value={search.q} onChange={(event) => setSearch({ ...search, q: event.target.value })} className={`${input} min-w-[8rem] flex-1`} />
            <input aria-label="관련 자산" placeholder="자산 티커" maxLength={32} value={search.asset} onChange={(event) => setSearch({ ...search, asset: event.target.value })} className={`${input} w-24`} />
            <button className={button}>검색</button>
          </form>
          {page && <p className="mb-2 text-xs text-ink-3">검색 결과 {page.total.toLocaleString("ko-KR")}건</p>}
          <ul className="max-h-[29rem] divide-y divide-line overflow-auto">
            {docs.map((doc) => (
              <li key={doc.doc_id}>
                <button type="button" aria-current={doc.doc_id === selected?.doc_id ? "true" : undefined} onClick={() => { citationRequest.current?.abort(); select(doc, null); }} className="block w-full rounded-lg px-3 py-3 text-left hover:bg-tint/[0.04] aria-current:bg-tint/[0.08]">
                  <span className="block text-xs text-ink-3">{sources[doc.source]} · {dateOnly.format(new Date(doc.published_at))}</span>
                  <span className="mt-1 line-clamp-2 break-words text-sm">{doc.title}</span>
                </button>
              </li>
            ))}
          </ul>
          {pending && <p role="status" className="mt-3 text-sm text-ink-3">문서를 불러오는 중이에요.</p>}
          {error && <p role="alert" className="mt-3 text-sm text-ink-2">{error}</p>}
          {!page && error && <button className={`${button} mt-3`} onClick={() => { setError(""); setPending(true); setReload((value) => value + 1); }}>다시 시도</button>}
          {page?.total === 0 && <p className="py-2 text-sm text-ink-3">검색 조건에 맞는 문서가 없어요.</p>}
          {page && listed.length < page.total && <button className={`${button} mt-4`} disabled={pending} onClick={() => void more()}>더 보기</button>}
        </section>
        <article ref={detail} tabIndex={-1} aria-label="문서 상세" className="glass min-w-0 scroll-mt-20 rounded-2xl p-4 sm:p-6">
          {selected ? <Detail doc={selected} /> : external ? (
            <a href={external.url} target="_blank" rel="noreferrer" className="text-sm underline underline-offset-4">목록에서 찾을 수 없는 인용 문서의 원문 열기 ↗</a>
          ) : <p className="text-sm text-ink-3">문서를 선택하면 상세 내용을 볼 수 있어요.</p>}
        </article>
      </div>
      <ResearchQuestion openCitation={(citation) => void openCitation(citation)} />
    </div>
  );
}
