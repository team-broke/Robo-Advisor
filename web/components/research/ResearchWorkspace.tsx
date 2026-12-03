"use client";

import { type FormEvent, useEffect, useRef, useState } from "react";

import { waitingMessage } from "@/lib/research";

import { ViewTabs } from "@/components/ViewTabs";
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
type Page = { offset: number; limit: number; items: Document[]; counts: Partial<Record<Source, number>>; total: number };
type Citation = { doc_id: string; url: string };
const steps = { plan: "계획", retrieve: "검색", verify: "검증", rewrite: "질의 수정", synthesize: "종합" };
type Report = {
  status: "completed" | "failed";
  result_kind: "agent_report" | "evidence_excerpt";
  claims: { text: string; citations: Citation[] }[];
  trace: { step: keyof typeof steps; query: string; elapsed_ms: number }[];
};
type Job = {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed";
  stage?: "searching" | "refining" | null;
  result?: Report | null;
};

const views = [
  { id: "documents", label: "문서 탐색" },
  { id: "agent", label: "에이전트에게 묻기" },
] as const;
const ROW_HEIGHT = 74;
const DEFAULT_PAGE_SIZE = 5;
const suggestions = [
  "최근 SPY에 영향을 준 뉴스는?",
  "최근 금 가격에 영향을 준 요인은?",
  "최근 삼성전자 공시의 주요 내용은?",
];

const initial: Filters = { source: "", q: "", asset: "" };
const input = "min-w-0 rounded-lg border border-line bg-transparent px-3 py-2 text-sm placeholder:text-ink-3";
const button = "rounded-lg border border-line px-3 py-2 text-sm text-ink-2 hover:text-ink disabled:opacity-50";
const dateTime = new Intl.DateTimeFormat("ko-KR", { timeZone: "Asia/Seoul", dateStyle: "medium", timeStyle: "short" });
const dateOnly = new Intl.DateTimeFormat("ko-KR", { timeZone: "Asia/Seoul", dateStyle: "medium" });

function getDocuments(filters: Partial<Filters> & { doc_id?: string }, offset: number, limit: number, signal?: AbortSignal) {
  const query = new URLSearchParams({ offset: String(offset), limit: String(limit) });
  for (const [name, value] of Object.entries(filters)) if (value) query.set(name, value);
  return call<Page>(`research/documents?${query}`, { signal });
}

function Detail({ doc, filterAsset }: { doc: Document; filterAsset: (asset: string) => void }) {
  const source = sources[doc.source];
  const publisher = [doc.source, source.toLowerCase(), "dart", "rss", "naver"].includes(doc.source_name.toLowerCase()) ? "" : doc.source_name;
  return (
    <div className="space-y-5">
      <header className="space-y-2.5">
        <p className="text-sm text-ink-2">{source}{publisher && ` · ${publisher}`}</p>
        <h2 className="break-words text-xl font-medium leading-snug tracking-tight sm:text-2xl">{doc.title}</h2>
      </header>
      <dl className="grid gap-3 rounded-xl border border-line px-4 py-3 text-sm sm:grid-cols-2">
        <div><dt className="text-ink-3">게시</dt><dd className="mt-0.5 tabular-nums text-ink">{(doc.published_precision === "date" ? dateOnly : dateTime).format(new Date(doc.published_at))}</dd></div>
        <div><dt className="text-ink-3">리서치 이용 가능 시각</dt><dd className="mt-0.5 tabular-nums text-ink">{dateTime.format(new Date(doc.available_at))}</dd></div>
      </dl>
      <section aria-label="요약" className="space-y-2">
        <h3 className="text-sm font-medium">요약</h3>
        <p className="max-w-prose whitespace-pre-line break-words text-base leading-relaxed text-ink-2">{doc.summary || "등록된 요약이 없어요."}</p>
      </section>
      {doc.related_assets.length > 0 && (
        <div>
          <h3 className="mb-2 text-sm font-medium">관련 자산</h3>
          <ul className="flex flex-wrap gap-2">
            {doc.related_assets.map((asset) => <li key={asset}><button type="button" onClick={() => filterAsset(asset)} className="rounded-full border border-line px-3 py-1.5 text-sm text-ink-2 hover:bg-tint/[0.06] hover:text-ink">{asset}</button></li>)}
          </ul>
        </div>
      )}
      <a href={doc.url} target="_blank" rel="noreferrer" className="inline-flex min-h-10 items-center rounded-lg border border-line px-3 text-sm hover:bg-tint/[0.05]">원문 열기 ↗</a>
    </div>
  );
}

function ResearchQuestion({ openCitation }: { openCitation: (citation: Citation) => void }) {
  const [question, setQuestion] = useState("");
  const [asked, setAsked] = useState("");
  const [report, setReport] = useState<Report | null>(null);
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const request = useRef<AbortController | null>(null);
  const composer = useRef<HTMLTextAreaElement>(null);
  useEffect(() => () => request.current?.abort(), []);

  async function ask(event: FormEvent) {
    event.preventDefault();
    const text = question.trim();
    if (!text || request.current) return;
    setAsked(text);
    setQuestion("");
    const controller = new AbortController();
    request.current = controller;
    const { signal } = controller;
    setReport(null);
    setBusy(true);
    setMessage("질문을 접수하는 중이에요.");

    try {
      const reply = await call<Report | Job>("research", {
        method: "POST", signal,
        body: JSON.stringify({ question: text, as_of: new Date().toISOString(), detailed: true }),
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
        setMessage(waitingMessage(job.value));
      }
      if (!signal.aborted) setMessage("응답 대기 시간이 지났어요. 다시 질문해 주세요.");
    } finally {
      request.current = null;
      if (!signal.aborted) setBusy(false);
    }
  }

  return (
    <section className="glass flex h-full min-h-0 flex-col overflow-hidden rounded-2xl" aria-label="에이전트 질문">
      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
      <div className="mx-auto max-w-3xl space-y-5 px-4 py-5 sm:px-6 sm:py-7">
      {!asked ? (
        <div className="space-y-3 sm:pt-[clamp(1rem,8dvh,5rem)]">
          <h2 className="text-xl font-medium tracking-tight sm:text-2xl">뉴스·공시에서 무엇을 찾아볼까요?</h2>
          <p className="text-base leading-relaxed text-ink-2">수집한 뉴스와 공시를 찾아 답하고, 각 답변에 원문 출처를 붙여요.</p>
          <div className="flex flex-wrap gap-2 pt-2">
            {suggestions.map((text) => (
              <button key={text} type="button" onClick={() => { setQuestion(text); composer.current?.focus(); }}
                className="rounded-full border border-line px-3 py-2 text-left text-sm text-ink-2 hover:bg-tint/[0.06] hover:text-ink">
                {text}
              </button>
            ))}
          </div>
        </div>
      ) : (
        <div className="flex justify-end">
          <p className="max-w-[88%] whitespace-pre-wrap break-words rounded-2xl rounded-br-md bg-ink px-4 py-2.5 text-base leading-relaxed text-bg">{asked}</p>
        </div>
      )}
      {message && (
        <div className="flex flex-wrap items-center gap-2 rounded-xl border border-line px-4 py-3 text-sm text-ink-2">
          {busy && <span aria-hidden className="size-2 shrink-0 animate-pulse rounded-full bg-ink-2 motion-reduce:animate-none" />}
          <p role="status" className="min-w-[8rem] flex-1">{message}</p>
          {!busy && <button type="button" onClick={() => { setQuestion(asked); composer.current?.focus(); }}
            className="shrink-0 underline underline-offset-4 hover:text-ink">질문 다시 쓰기</button>}
        </div>
      )}
      {report && (
        <div className="space-y-4">
          <h2 className="text-lg font-medium">리서치 답변</h2>
          {report.status === "failed" && <p role="status" className="text-sm text-ink-2">질문에 답할 만큼 검증된 출처를 찾지 못했어요.</p>}
          {report.result_kind === "evidence_excerpt" && <p className="text-sm text-ink-2">검색한 원문에서 발췌한 근거예요.</p>}
          <ul className="space-y-3">
            {report.claims.map((claim, i) => (
              <li key={i} className="space-y-2 rounded-xl border border-line px-4 py-3 text-base leading-relaxed">
                <p className="break-words text-ink-2">{claim.text}</p>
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
      </div>
      </div>
      <div className="shrink-0 border-t border-line px-3 py-2.5 sm:px-5">
        <form onSubmit={ask} className="mx-auto flex max-w-3xl items-end gap-2">
          <textarea ref={composer} aria-label="리서치 질문" rows={1} value={question} maxLength={1000}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                event.currentTarget.form?.requestSubmit();
              }
            }}
            placeholder="뉴스나 공시에 관해 질문해 주세요"
            className="max-h-28 min-h-11 min-w-0 flex-1 resize-none rounded-xl border border-line bg-transparent px-3 py-2.5 text-base placeholder:text-ink-3" />
          <button type="submit" disabled={busy || !question.trim()} className="min-h-11 shrink-0 rounded-xl bg-ink px-4 text-sm font-medium text-bg hover:bg-ink-hover disabled:opacity-40">
            질문하기
          </button>
        </form>
      </div>
    </section>
  );
}

export function ResearchWorkspace() {
  const [view, setView] = useState<"documents" | "agent">("documents");
  const [mobileDetail, setMobileDetail] = useState(false);
  const [filters, setFilters] = useState<Filters>(initial);
  const [search, setSearch] = useState({ q: "", asset: "" });
  const [page, setPage] = useState<Page | null>(null);
  const [offset, setOffset] = useState(0);
  const [pageSize, setPageSize] = useState(DEFAULT_PAGE_SIZE);
  const [picked, setPicked] = useState<Document | null>(null);
  const [external, setExternal] = useState<Citation | null>(null);
  const [pending, setPending] = useState(true);
  const [error, setError] = useState("");
  const [reload, setReload] = useState(0);
  const listRequest = useRef<AbortController | null>(null);
  const citationRequest = useRef<AbortController | null>(null);
  const detail = useRef<HTMLElement>(null);
  const list = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const container = list.current;
    if (!container || view !== "documents") return;
    const measure = () => {
      if (!container.clientHeight) return;
      const size = Math.max(1, Math.min(20, Math.floor(container.clientHeight / ROW_HEIGHT)));
      setPageSize(size);
      setOffset((previous) => Math.floor(previous / size) * size);
    };
    const observer = new ResizeObserver(measure);
    observer.observe(container);
    measure();
    return () => observer.disconnect();
  }, [view, mobileDetail]);

  useEffect(() => {
    const controller = new AbortController();
    listRequest.current = controller;
    void getDocuments(filters, offset, pageSize, controller.signal).then((result) => {
      if (controller.signal.aborted) return;
      if (result.ok) setPage(result.value);
      else setError("문서 목록을 불러오지 못했어요.");
      setPending(false);
    });
    return () => controller.abort();
  }, [filters, offset, pageSize, reload]);
  useEffect(() => () => citationRequest.current?.abort(), []);

  function resetSelection() {
    listRequest.current?.abort();
    citationRequest.current?.abort();
    setPicked(null);
    setExternal(null);
    setMobileDetail(false);
    setError("");
    setPending(true);
  }

  function selectFilters(next: Filters) {
    resetSelection();
    setOffset(0);
    setFilters(next);
  }

  function changePage(next: number) {
    resetSelection();
    setOffset(next);
  }

  function select(doc: Document | null, citation: Citation | null) {
    setPicked(doc);
    setExternal(citation);
    setView("documents");
    setMobileDetail(true);
    requestAnimationFrame(() => {
      detail.current?.focus({ preventScroll: true });
      if (detail.current) detail.current.scrollTop = 0;
    });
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
    const result = await getDocuments({ doc_id: citation.doc_id }, 0, 1, controller.signal);
    if (controller.signal.aborted) return;
    const doc = result.ok ? result.value.items[0] ?? null : null;
    select(doc, doc ? null : citation);
  }

  const loading = pending || (!error && (page?.offset !== offset || page?.limit !== pageSize));
  const listed = loading || error ? [] : page?.items ?? [];
  const selected = external ? null : picked ?? listed[0];
  const count = (source: Source) => (page?.counts[source] ?? 0).toLocaleString("ko-KR");

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 sm:gap-4">
      <header className="flex shrink-0 flex-wrap items-center justify-between gap-2.5">
        <h1 className="text-xl font-medium tracking-tight sm:text-2xl">뉴스·공시</h1>
        <ViewTabs label="뉴스·공시 보기" views={views} selected={view} select={setView} />
      </header>
      {view === "documents" && (
        <div className="grid min-h-0 flex-1 grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-[minmax(310px,0.92fr)_minmax(0,1.08fr)]">
          <section aria-label="수집 문서" className={`glass min-h-0 min-w-0 flex-col rounded-2xl p-3 sm:p-4 ${mobileDetail ? "hidden lg:flex" : "flex"}`}>
            <div className="flex shrink-0 flex-wrap gap-1.5" role="group" aria-label="출처 필터">
              <button type="button" aria-pressed={!filters.source} className={`${button} aria-pressed:bg-tint/[0.08] aria-pressed:text-ink`} onClick={() => selectFilters({ ...filters, source: "" })}>전체</button>
              {(Object.keys(sources) as Source[]).map((source) => (
                <button key={source} type="button" aria-pressed={filters.source === source} className={`${button} aria-pressed:bg-tint/[0.08] aria-pressed:text-ink`} onClick={() => selectFilters({ ...filters, source })}>
                  {sources[source]}{page && <span className="ml-1 tabular-nums text-ink-3">{` ${count(source)}`}</span>}
                </button>
              ))}
            </div>
            <form className="my-3 flex shrink-0 flex-wrap gap-2" onSubmit={(event) => {
              event.preventDefault();
              selectFilters({ ...filters, q: search.q.trim(), asset: search.asset.trim().toUpperCase() });
            }}>
              <input aria-label="문서 검색" placeholder="제목·요약 검색" maxLength={100} value={search.q} onChange={(event) => setSearch({ ...search, q: event.target.value })} className={`${input} min-w-[7.25rem] flex-1`} />
              <input aria-label="관련 자산" placeholder="자산 티커" maxLength={32} value={search.asset} onChange={(event) => setSearch({ ...search, asset: event.target.value })} className={`${input} w-[6.75rem]`} />
              <button className={button}>검색</button>
            </form>
            <div ref={list} className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
              <ul className="divide-y divide-line">
                {listed.map((doc) => (
                  <li key={doc.doc_id} style={{ height: ROW_HEIGHT }}>
                    <button type="button" aria-current={doc.doc_id === selected?.doc_id ? "true" : undefined} onClick={() => { citationRequest.current?.abort(); select(doc, null); }} className="block h-full w-full rounded-lg px-3 py-2 text-left hover:bg-tint/[0.04] aria-current:bg-tint/[0.08]">
                      <span className="block text-xs text-ink-3">{sources[doc.source]} · {dateOnly.format(new Date(doc.published_at))}</span>
                      <span className="mt-1 line-clamp-2 break-words text-[15px] leading-snug">{doc.title}</span>
                    </button>
                  </li>
                ))}
              </ul>
              {loading && <p role="status" className="my-3 text-sm text-ink-3">문서를 불러오는 중이에요.</p>}
              {error && <p role="alert" className="my-3 text-sm text-ink-2">{error}</p>}
              {error && <button className={button} onClick={() => { setError(""); setPending(true); setReload((value) => value + 1); }}>다시 시도</button>}
              {!loading && !error && page?.total === 0 && <p className="py-3 text-sm text-ink-3">검색 조건에 맞는 문서가 없어요.</p>}
            </div>
              <footer aria-label="문서 페이지" className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-t border-line pt-3">
                <p className="text-xs tabular-nums text-ink-2">{page && (page.total > 0
                  ? `${(page.offset + 1).toLocaleString("ko-KR")}–${(page.offset + page.items.length).toLocaleString("ko-KR")} / ${page.total.toLocaleString("ko-KR")}건`
                  : "0건")}</p>
                <div className="flex gap-1.5">
                  <button type="button" className={button} disabled={loading || !!error || offset === 0} onClick={() => changePage(offset - pageSize)}>이전</button>
                  <button type="button" className={button} disabled={loading || !!error || offset + pageSize >= (page?.total ?? 0)} onClick={() => changePage(offset + pageSize)}>다음</button>
                </div>
              </footer>
          </section>
          <article ref={detail} tabIndex={-1} aria-label="문서 상세" className={`glass min-h-0 min-w-0 overflow-y-auto overscroll-contain rounded-2xl p-4 outline-none sm:p-6 ${mobileDetail ? "block" : "hidden lg:block"}`}>
            <button type="button" onClick={() => setMobileDetail(false)} className={`${button} mb-4 lg:hidden`}>← 문서 목록</button>
            {picked && !listed.some((doc) => doc.doc_id === picked.doc_id) && (
              <p className="mb-3 text-sm font-medium">인용 문서</p>
            )}
            {selected ? <Detail doc={selected} filterAsset={(asset) => {
              setSearch({ ...search, asset });
              selectFilters({ ...filters, asset });
            }} /> : external ? (
              <a href={external.url} target="_blank" rel="noreferrer" className="text-sm underline underline-offset-4">인용 문서의 원문 열기 ↗</a>
            ) : <p className="text-sm text-ink-3">문서를 선택하면 상세 내용을 볼 수 있어요.</p>}
          </article>
        </div>
      )}
      <div hidden={view !== "agent"} className="min-h-0 flex-1">
        <ResearchQuestion openCitation={(citation) => void openCitation(citation)} />
      </div>
    </div>
  );
}
