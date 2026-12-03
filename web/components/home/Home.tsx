"use client";

import Link from "next/link";
import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useMemo, useState } from "react";

import {
  AllocationCard,
  CompareCard,
  DigestCard,
  PortfolioCard,
  RiskCard,
  SignalsCard,
  StrategyCard,
  Tag,
  TrendCard,
} from "@/components/dashboard/cards";
import { ViewTabs } from "@/components/ViewTabs";
import { ChatFab } from "@/components/home/ChatFab";
import {
  DetailOverlay,
  Expandable,
  useDetail,
} from "@/components/home/DetailOverlay";
import { Comparison, Table } from "@/components/home/Comparison";
import { Guide } from "@/components/home/Guide";
import { BlurIn, EASE } from "@/components/motion/primitives";
import {
  type Answers,
  type Row,
  compare,
  displayName,
  drift,
  fromProfile,
  nextQuestion,
  pp,
  verdict,
} from "@/lib/advisor";
import { type DashboardData, loadDashboard } from "@/lib/dashboard";
import { type Holdings, apiSource } from "@/lib/source";

const ENGINE = "PPO 자산배분 엔진";
const STALE_DAYS = 45; // 월말 리밸런싱 기준으로 한 달 반이 지나면 오래된 자료로 본다.

const views = [
  { id: "summary", label: "요약" },
  { id: "proposal", label: "비중 제안" },
  { id: "performance", label: "성과" },
  { id: "evidence", label: "근거와 위험" },
] as const;
type View = (typeof views)[number]["id"];
const performanceViews = [
  { id: "returns", label: "수익 곡선" },
  { id: "strategies", label: "전략 비교" },
] as const;

type Profile = { answers?: Record<string, number>; risk_type?: string } | null;

export function Home({ profile, holdings, userId }: { profile: Profile; holdings: Holdings | null; userId: string }) {
  const source = apiSource;
  const [view, setView] = useState<View>("summary");
  const [performanceView, setPerformanceView] = useState<"returns" | "strategies">("returns");
  const [data, setData] = useState<DashboardData | null>(null);
  const storageKey = "ra-guide:api";
  const [answers, setAnswers] = useState<Answers>(() => fromProfile(profile));
  const [last, setLast] = useState<string | null>(null);
  const [showCompare, setShowCompare] = useState(false);
  const [kept, setKept] = useState(false);
  const detail = useDetail();

  useEffect(() => {
    let alive = true;
    loadDashboard(source, holdings).then((loaded) => {
      if (alive) setData(loaded);
    });
    return () => {
      alive = false;
    };
  }, [source, holdings]);

  // 새로고침해도 같은 질문을 다시 묻지 않게 세션에만 보관한다(비중 계산과 무관).
  useEffect(() => {
    try {
      const saved = sessionStorage.getItem(storageKey);
      if (saved) setAnswers((a) => ({ ...a, ...JSON.parse(saved) }));
    } catch {
      /* 저장소를 쓸 수 없으면 무시 */
    }
  }, [storageKey]);
  useEffect(() => {
    try {
      sessionStorage.setItem(storageKey, JSON.stringify(answers));
    } catch {
      /* 무시 */
    }
  }, [answers, storageKey]);

  const rows: Row[] | null = useMemo(
    () =>
      data?.proposal && data.proposalKind !== "historical_research"
        ? compare(data.current ?? {}, data.proposal)
        : null,
    [data],
  );
  const drifted = rows ? drift(rows) : null;
  const question = data
    ? nextQuestion(answers, { hasProposal: !!rows, drifted })
    : null;

  const openCompare = useCallback(() => {
    setView("summary");
    setShowCompare(true);
    setKept(false);
    requestAnimationFrame(() =>
      document
        .getElementById("compare")
        ?.scrollIntoView({ behavior: "smooth", block: "start" }),
    );
  }, []);
  const keep = useCallback(() => {
    setKept(true);
    setShowCompare(false);
  }, []);

  const record = useCallback(
    (key: string, value: string) => {
      setAnswers((a) => ({ ...a, [key]: value }));
      setLast(key);
      if (
        (key === "compare" && value === "compare") ||
        (key === "drift" && value === "look")
      )
        openCompare();
      if (key === "compare" && value === "keep") setKept(true);
    },
    [openCompare],
  );
  const undo = useCallback((key: string) => {
    setAnswers((a) => {
      const next = { ...a };
      delete next[key];
      return next;
    });
    setLast(null);
  }, []);

  const tag = (asOf: string | null) => (asOf ? <Tag>기준 {asOf.slice(0, 10)}</Tag> : null);

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 sm:gap-4">
      <header className="flex shrink-0 flex-wrap items-center justify-between gap-2.5">
        <h1 className="text-xl font-medium tracking-tight sm:text-2xl">개요</h1>
        <ViewTabs label="개요 보기" views={views} selected={view} select={setView} />
      </header>
      <div key={view} className="min-h-0 flex-1 space-y-4 overflow-y-auto overscroll-contain p-0.5">
      {view === "summary" && <>
      <Onboarding data={data} profile={profile} />

      {rows && drifted && !showCompare && (
        <DriftAlert row={drifted} onOpen={openCompare} />
      )}

      </>}
      {data === null ? (
        <Skeleton />
      ) : (
        <>
          {view === "summary" && <>
          <div className="grid gap-4 lg:grid-cols-[1.35fr_1fr]">
            <VerdictCard
              data={data}
              rows={rows}
              kept={kept}
              showCompare={showCompare}
              onCompare={openCompare}
              onKeep={keep}
            />
            <Expandable
              id="portfolio"
              onOpen={detail.show}
              hidden={detail.open === "portfolio"} returning={detail.returning === "portfolio"} onSettled={detail.settled}
            >
              <PortfolioCard
                title={
                  data.currentSource === "mine"
                    ? "내 포트폴리오"
                    : data.proposalKind === "historical_research" ? "과거 평가 보유 비중" : "현재 포트폴리오"
                }
                weights={data.current}
                total={data.holdingsTotal}
                tag={tag(data.currentAsOf)}
                action={
                  <Link
                    href="/app/portfolio"
                    className="text-[12px] text-ink-2 underline-offset-4 hover:text-ink hover:underline"
                  >
                    {data.currentSource === "mine" ? "수정" : "내 자산 입력"}
                  </Link>
                }
              />
            </Expandable>
          </div>

          <Guide
            question={question}
            answers={answers}
            last={last}
            onAnswer={record}
            onUndo={undo}
          />

          <div id="compare" className="scroll-mt-6">
            <AnimatePresence mode="popLayout">
              {showCompare && rows && (
                <Comparison
                  key="compare"
                  rows={rows}
                  answers={answers}
                  focus={
                    answers.drift === "look" ? (drifted?.asset ?? null) : null
                  }
                  onKeep={keep}
                  onClose={() => setShowCompare(false)}
                />
              )}
            </AnimatePresence>
          </div>

          </>}
          {view !== "summary" && (!data.proposal &&
          !data.cumulative &&
          !data.strategies &&
          !data.signals &&
          !data.risk ? (
            <EngineEmpty />
          ) : (
            <>
              {view === "proposal" && <DashboardGroup id="overview-proposal" title="제안 살펴보기" note="엔진이 제안한 비중과 지금 비중의 차이" className="md:grid-cols-2 xl:grid-cols-3">
              <Expandable
                id="allocation"
                onOpen={detail.show}
                hidden={detail.open === "allocation"} returning={detail.returning === "allocation"} onSettled={detail.settled}
              >
                <AllocationCard
                  proposal={data.proposal}
                  rows={rows}
                  asOf={data.proposalAsOf}
                  tag={data.proposalKind === "historical_research" ? <Tag>연구용 기록</Tag> : tag(data.proposalAsOf)}
                />
              </Expandable>
              <Expandable
                id="compare"
                onOpen={detail.show}
                hidden={detail.open === "compare"} returning={detail.returning === "compare"} onSettled={detail.settled}
              >
                <CompareCard
                  current={data.current}
                  proposal={data.proposal}
                  tag={tag(data.proposalAsOf)}
                />
              </Expandable>
              <Expandable
                id="digest"
                onOpen={detail.show}
                hidden={detail.open === "digest"} returning={detail.returning === "digest"} onSettled={detail.settled}
              >
                <DigestCard
                  rows={rows}
                  tag={tag(data.proposalAsOf)}
                  action={
                    rows ? (
                      <button
                        type="button"
                        onClick={openCompare}
                        className="text-[12px] text-ink-2 underline-offset-4 hover:text-ink hover:underline"
                      >
                        자세히
                      </button>
                    ) : undefined
                  }
                />
              </Expandable>
              </DashboardGroup>}
              {view === "performance" && <DashboardGroup id="overview-performance" title="성과" note="같은 기간 다른 전략과 견준 결과" className="lg:grid-cols-[minmax(0,1.7fr)_minmax(240px,1fr)] lg:[&>div>div]:h-full">
              <ViewTabs label="성과 보기" views={performanceViews} selected={performanceView} select={setPerformanceView} className="lg:hidden" />
              <div className={performanceView === "returns" ? "min-w-0" : "hidden min-w-0 lg:block"}>
              <Expandable
                id="trend"
                onOpen={detail.show}
                hidden={detail.open === "trend"} returning={detail.returning === "trend"} onSettled={detail.settled}
              >
                <TrendCard
                  points={data.cumulative}
                  tag={tag(data.cumulativeAsOf)}
                />
              </Expandable>
              </div>
              <div className={performanceView === "strategies" ? "min-w-0" : "hidden min-w-0 lg:block"}>
              <Expandable
                id="strategy"
                onOpen={detail.show}
                hidden={detail.open === "strategy"} returning={detail.returning === "strategy"} onSettled={detail.settled}
              >
                <StrategyCard strategies={data.strategies} />
              </Expandable>
              </div>
              </DashboardGroup>}
              {view === "evidence" && <DashboardGroup id="overview-risk" title="근거와 위험" note="왜 이렇게 제안했는지, 얼마나 흔들릴 수 있는지" className="md:grid-cols-2 xl:grid-cols-3">
              <Expandable
                id="signals"
                onOpen={detail.show}
                hidden={detail.open === "signals"} returning={detail.returning === "signals"} onSettled={detail.settled}
              >
                <SignalsCard
                  signals={data.signals}
                  output={data.signalOutput}
                />
              </Expandable>
              <Expandable
                id="risk"
                onOpen={detail.show}
                hidden={detail.open === "risk"} returning={detail.returning === "risk"} onSettled={detail.settled}
              >
                <RiskCard risk={data.risk} />
              </Expandable>
              {data.anova && (
                <Expandable
                  id="anova"
                  onOpen={detail.show}
                  hidden={detail.open === "anova"} returning={detail.returning === "anova"} onSettled={detail.settled}
                >
                  <AnovaCard anova={data.anova} />
                </Expandable>
              )}
              </DashboardGroup>}
            </>
          ))}

          {view === "summary" && <p className="text-[12px] leading-relaxed text-ink-4">
            근거 {ENGINE}
            {data.modelId
              ? ` · 모델 ${data.modelId.slice(0, 12)}`
              : ""}
            . 비중은 시장 데이터로만 계산하며 가이드 답변과 투자 성향은 반영되지
            않아요. 투자 권유가 아니며 매매를 실행하지 않아요.
          </p>}
        </>
      )}

      </div>
      {data && (
        <DetailOverlay
          open={detail.open}
          onClose={detail.close}
          data={data}
          rows={rows}
          answers={answers}
        />
      )}
      <ChatFab
        userId={userId}
        enabled
        loggedIn
        guide={answers}
      />
    </div>
  );
}

// ---------------------------------------------------------------- 조각

function Skeleton() {
  return (
    <div
      className="grid gap-5 lg:grid-cols-[1.35fr_1fr]"
      aria-busy="true"
      aria-label="불러오는 중"
    >
      {[0, 1].map((i) => (
        <div key={i} className="glass animate-pulse rounded-2xl p-7">
          <div className="h-7 w-2/3 rounded bg-tint/10" />
          <div className="mt-3 h-4 w-1/2 rounded bg-tint/5" />
          <div className="mt-8 h-32 rounded-xl bg-tint/5" />
        </div>
      ))}
    </div>
  );
}

function daysSince(iso: string) {
  return Math.floor((Date.now() - new Date(iso).getTime()) / 86_400_000);
}

const primary =
  "inline-block rounded-md bg-ink px-5 py-3 text-[14px] font-medium text-bg hover:bg-ink-hover";
const secondary =
  "inline-block rounded-md border border-line-strong px-4 py-2.5 text-[13px] hover:bg-tint/5";

/** 판단 한 줄과 주 버튼 하나 */
function VerdictCard({
  data,
  rows,
  kept,
  showCompare,
  onCompare,
  onKeep,
}: {
  data: DashboardData;
  rows: Row[] | null;
  kept: boolean;
  showCompare: boolean;
  onCompare: () => void;
  onKeep: () => void;
}) {
  const age = data.proposalAsOf ? daysSince(data.proposalAsOf) : null;
  const stale = age !== null && age > STALE_DAYS ? age : null;
  const unexpected = data.failures.find(
    (f) => f.code !== "service_unavailable" && f.status !== 404,
  );

  let title: string;
  let detail: string;
  let cta: React.ReactNode = null;
  if (data.proposalKind === "historical_research") {
    title = "연구용 과거 자산배분";
    detail = "동결된 평가 기간의 목표 비중과 성과를 보여드려요. 개인 포트폴리오 조정 기능은 이 모드에서 제공하지 않아요.";
  } else if (!rows) {
    title = data.current
      ? "엔진 제안을 준비하고 있어요"
      : "지금 비중을 판단할 데이터를 준비하고 있어요";
    detail = data.current
      ? "엔진 결과가 연결되면 지금 포트폴리오와 비교해 바꿔야 할지 알려드려요."
      : "자산배분 엔진의 결과가 연결되면, 바꿔야 할지와 그 이유를 여기에서 알려드려요.";
  } else {
    const [kind, , moved] = verdict(rows);
    const top = rows[0];
    if (kept) {
      title = "지금 비중을 유지하기로 했어요";
      detail =
        "아무것도 바뀌지 않았어요. 생각이 바뀌면 언제든 다시 비교할 수 있어요.";
      cta = (
        <button type="button" onClick={onCompare} className={secondary}>
          다시 비교하기
        </button>
      );
    } else if (kind === "keep") {
      title = "지금 비중을 유지해도 괜찮아요";
      detail = "엔진 제안과 비교해 모든 자산이 3%p 안에서만 달라져요.";
      cta = (
        <button type="button" onClick={onKeep} className={primary}>
          비중 유지하기
        </button>
      );
    } else {
      title = "비중을 조금 조정하는 걸 제안해요";
      detail = `${moved}개 자산이 3%p 이상 달라지고, 가장 큰 변화는 ${displayName(top.asset)} ${pp(top.change)}예요.`;
      cta = showCompare ? null : (
        <button type="button" onClick={onCompare} className={primary}>
          조정안 비교하기
        </button>
      );
    }
  }

  const tags: string[] = [];
  if (data.currentAsOf) {
    tags.push(
      data.currentSource === "mine"
        ? `내 자산 입력 ${data.currentAsOf.slice(0, 10)}`
        : `현재 비중 기준 ${data.currentAsOf.slice(0, 10)}`,
    );
  }
  if (data.proposalAsOf)
    tags.push(`제안 기준 ${data.proposalAsOf.slice(0, 10)}`);

  return (
    <section className="glass flex flex-col justify-between gap-6 rounded-2xl p-6 sm:p-7">
      <div>
        <BlurIn
          as="h1"
          className="text-[clamp(24px,2.4vw,32px)] font-medium leading-tight tracking-tight"
        >
          {title}
        </BlurIn>
        <BlurIn
          as="p"
          delay={0.12}
          className="mt-2.5 text-[14px] leading-relaxed text-ink-2"
        >
          {detail}
        </BlurIn>
        {stale !== null && (
          <p
            role="status"
            className="mt-4 rounded-md border border-line-strong px-3 py-2 text-[13px] text-ink-2"
          >
            제안 기준일이 {stale}일 전이에요. 최신 시장 상황과 다를 수 있어요.
          </p>
        )}
        {unexpected && (
          <p
            role="status"
            className="mt-4 rounded-md border border-line-strong px-3 py-2 text-[12px] text-ink-2"
          >
            API 응답: {unexpected.code} ({unexpected.status || "연결 실패"})
            {unexpected.correlationId
              ? ` · 추적 ID ${unexpected.correlationId}`
              : ""}
          </p>
        )}
      </div>
      <div className="space-y-4">
        {cta}
        {tags.length > 0 && (
          <ul className="flex flex-wrap gap-1.5" aria-label="기준">
            {tags.map((t) => (
              <li
                key={t}
                className="rounded border border-line px-2 py-1 text-[11px] text-ink-3"
              >
                {t}
              </li>
            ))}
          </ul>
        )}
        {!rows && data.current && (
          <details className="text-[13px] text-ink-2">
            <summary className="cursor-pointer py-1 hover:text-ink">
              자산별 비중 보기
            </summary>
            <Table
              rows={compare(data.current, data.current).sort(
                (a, b) => b.current - a.current,
              )}
              currentOnly
            />
          </details>
        )}
      </div>
    </section>
  );
}

/** 비중이 벗어나면 먼저 알려드려요 */
function DriftAlert({ row, onOpen }: { row: Row; onOpen: () => void }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: -8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: EASE }}
      role="status"
      className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-line-strong bg-tint/[0.04] px-4 py-3 text-[13px]"
    >
      <p>
        <span className="mr-2 rounded bg-ink px-1.5 py-0.5 text-[11px] font-medium text-bg">
          알림
        </span>
        {displayName(row.asset)} 비중이 제안보다{" "}
        <b className="font-medium">{Math.abs(row.change * 100).toFixed(1)}%p</b>{" "}
        높아요.
      </p>
      <button
        type="button"
        onClick={onOpen}
        className="font-medium underline-offset-4 hover:underline"
      >
        비교해 보기
      </button>
    </motion.div>
  );
}

const ONBOARDING_KEY = "ra-onboarding";

/**
 * 처음 쓰는 사용자를 위한 두 단계(내 자산 입력·투자 성향 진단).
 * 남은 단계가 있으면 다음 할 일 하나를 앞세워 보여 주고, 다 끝나면 '준비 끝' 상태를 잠깐 보여 준 뒤 접히며 사라진다.
 * 이미 끝난 사용자에게는 처음부터 보이지 않는다.
 */
function Onboarding({ data, profile }: { data: DashboardData | null; profile: Profile }) {
  const [phase, setPhase] = useState<"pending" | "celebrate" | "hidden">("hidden");

  const steps = data
    ? [
        { done: data.currentSource === "mine", label: "내 자산 입력", href: "/app/portfolio" },
        { done: !!profile?.risk_type, label: "투자 성향 진단", href: "/app/account" },
      ]
    : null;
  const remaining = steps?.filter((s) => !s.done).length ?? null;

  useEffect(() => {
    if (remaining === null) return;
    let seen: string | null = null;
    try {
      seen = localStorage.getItem(ONBOARDING_KEY);
    } catch {
      /* 저장소를 못 쓰면 매번 상태만 보고 판단한다. */
    }
    const remember = (value: string) => {
      try {
        localStorage.setItem(ONBOARDING_KEY, value);
      } catch {
        /* 무시 */
      }
    };
    if (remaining > 0) {
      setPhase(seen === "dismissed" ? "hidden" : "pending");
      if (seen !== "dismissed") remember("pending");
      return;
    }
    remember("done");
    if (seen === "pending") {
      setPhase("celebrate");
      const timer = window.setTimeout(() => setPhase("hidden"), 2200);
      return () => window.clearTimeout(timer);
    }
    setPhase("hidden");
  }, [remaining]);

  const dismiss = () => {
    try {
      localStorage.setItem(ONBOARDING_KEY, "dismissed");
    } catch {
      /* 무시 */
    }
    setPhase("hidden");
  };

  const next = steps?.find((s) => !s.done) ?? null;
  const doneCount = steps ? steps.length - (remaining ?? 0) : 0;

  return (
    <AnimatePresence initial={false}>
      {phase !== "hidden" && steps && (
        <motion.section
          key="onboarding"
          aria-label="시작하기"
          initial={{ opacity: 0, height: 0, marginBottom: -20 }}
          animate={{ opacity: 1, height: "auto", marginBottom: 0 }}
          exit={{ opacity: 0, height: 0, marginBottom: -20, filter: "blur(4px)" }}
          transition={{ duration: 0.6, ease: EASE }}
          className="overflow-hidden"
        >
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 rounded-xl border border-line px-4 py-2.5 text-[13px]">
            {phase === "celebrate" ? (
              <p role="status" className="flex items-center gap-2 text-ink-2">
                <span aria-hidden className="grid size-5 place-items-center rounded-full bg-ink text-[11px] text-bg">
                  ✓
                </span>
                준비가 끝났어요. 이제 내 기준으로 비교해 드릴게요.
              </p>
            ) : (
              <>
                <span className="flex items-center gap-2 text-ink-3">
                  시작하기
                  <span className="tabular text-[12px]">
                    {doneCount}/{steps.length}
                  </span>
                </span>
                <ol className="flex flex-wrap items-center gap-x-4 gap-y-1">
                  {steps.map((s, i) => (
                    <li key={s.label} className={`flex items-center gap-2 ${s.done ? "text-ink-3" : "text-ink"}`}>
                      <span
                        aria-hidden
                        className={`grid size-5 place-items-center rounded-full border text-[11px] ${
                          s.done ? "border-ink-3 bg-ink-3 text-bg" : "border-line-strong"
                        }`}
                      >
                        {s.done ? "✓" : i + 1}
                      </span>
                      <span className={s.done ? "line-through decoration-ink-4" : undefined}>{s.label}</span>
                      <span className="sr-only">{s.done ? "완료" : "남음"}</span>
                    </li>
                  ))}
                </ol>
                <span className="ml-auto flex items-center gap-3">
                  {next && (
                    <Link
                      href={next.href}
                      className="rounded-md bg-ink px-3 py-1.5 text-[12px] font-medium text-bg hover:bg-ink-hover"
                    >
                      {next.label} 하러 가기
                    </Link>
                  )}
                  <button
                    type="button"
                    onClick={dismiss}
                    aria-label="시작하기 안내 닫기"
                    className="grid size-7 place-items-center rounded-md text-ink-3 hover:bg-tint/5 hover:text-ink"
                  >
                    <svg viewBox="0 0 16 16" className="size-3.5" aria-hidden>
                      <path d="M4 4l8 8M12 4l-8 8" stroke="currentColor" strokeWidth="1.5" />
                    </svg>
                  </button>
                </span>
              </>
            )}
          </div>
        </motion.section>
      )}
    </AnimatePresence>
  );
}

/** 대시보드 카드를 목적별로 묶고 짧은 제목을 붙여 훑어보기 쉽게 한다. */
function DashboardGroup({
  id,
  title,
  note,
  className,
  children,
}: {
  id: string;
  title: string;
  note: string;
  className: string;
  children: React.ReactNode;
}) {
  return (
    <section id={id} aria-label={title} className="scroll-mt-20 lg:scroll-mt-6">
      <header className="mb-3 flex flex-wrap items-baseline gap-x-3 gap-y-1 px-1">
        <h2 className="text-[15px] font-medium">{title}</h2>
        <p className="text-[12px] text-ink-3">{note}</p>
      </header>
      <div className={`grid gap-3 ${className}`}>{children}</div>
    </section>
  );
}

function AnovaCard({ anova }: { anova: NonNullable<DashboardData["anova"]> }) {
  return (
    <section className="glass rounded-2xl p-5">
      <header className="flex items-center justify-between">
        <h3 className="label">통계적으로 의미 있는 차이인가요</h3>
      </header>
      <ul className="mt-4 space-y-3 text-[13px]">
        {anova.rows.map((r) => {
          const significant = r.p !== null && r.p < anova.alpha;
          return (
            <li
              key={r.id}
              className="flex items-center justify-between gap-3"
            >
              <span className="min-w-0 text-ink-2">
                <span className="mr-1.5 text-[11px] text-ink-4">검정 {r.test}</span>
                {r.label}
              </span>
              <span className="flex items-center gap-2">
                <span className="tabular text-[12px] text-ink-3">
                  p={r.p !== null ? r.p.toFixed(3) : "–"}
                </span>
                <span
                  className={`rounded px-1.5 py-0.5 text-[11px] ${
                    significant
                      ? "bg-ink text-bg"
                      : "border border-line-strong text-ink-3"
                  }`}
                >
                  {significant ? "의미 있음" : "불확실"}
                </span>
              </span>
            </li>
          );
        })}
      </ul>
      <p className="mt-3 text-[11px] text-ink-4">
        ANOVA · {anova.metric ?? "주 지표"} · 유의수준 {anova.alpha}
      </p>
    </section>
  );
}

/** 엔진 결과가 하나도 없을 때: 같은 '준비 중' 카드를 여러 장 늘어놓는 대신 무엇이 채워질지 한 번에 알려준다. */
function EngineEmpty() {
  const upcoming = [
    "엔진 제안 비중과 기준일",
    "PPO 백테스트 누적 수익 곡선",
    "현재 → 제안 자산군 비교",
    "이번 점검 요약(3%p 이상 바뀌는 자산)",
    "PPO·MVO·동일가중 비교",
    "왜 이렇게 제안했나요(SHAP 신호)",
    "위험 지표(VaR·CVaR·Safe-Guard)",
  ];
  return (
    <section
      aria-label="엔진 결과 준비 중"
      className="rounded-2xl border border-dashed border-line-strong p-6 sm:p-7"
    >
      <p className="w-fit rounded bg-tint/5 px-1.5 py-0.5 text-[11px] text-ink-3">
        준비 중
      </p>
      <h2 className="mt-3 text-[18px] font-medium">
        엔진 결과가 연결되면 이 영역이 채워져요
      </h2>
      <ul className="mt-4 grid gap-2 text-[13px] text-ink-2 sm:grid-cols-2">
        {upcoming.map((item) => (
          <li key={item} className="flex gap-2">
            <span
              aria-hidden
              className="mt-[8px] size-1 shrink-0 rounded-full bg-ink-3"
            />
            {item}
          </li>
        ))}
      </ul>
    </section>
  );
}
