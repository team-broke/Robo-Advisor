"use client";

import Link from "next/link";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { useCallback, useEffect, useMemo, useState } from "react";

import { Guide } from "@/components/home/Guide";
import { Why } from "@/components/home/Why";
import { BlurIn, EASE } from "@/components/motion/primitives";
import {
  Answers,
  CASH,
  Row,
  Weights,
  compare,
  displayName,
  drift,
  fromProfile,
  percent,
  pp,
  reasons,
  tradeoffs,
  verdict,
  weightsDict,
} from "@/lib/advisor";
import { Chat } from "@/components/home/Chat";
import { apiSource, demoSource } from "@/lib/source";
import type { Failure, Holdings } from "@/lib/source";

const ENGINE = "PPO 자산배분 엔진";
const STALE_DAYS = 45; // 월말 리밸런싱 기준으로 한 달 반이 지나면 오래된 자료로 본다.

type Loaded = {
  current: Weights | null;
  currentAsOf: string | null;
  /** mine: 사용자가 입력한 보유 자산, engine: 엔진 산출물의 기준 포트폴리오 */
  currentSource: "mine" | "engine" | null;
  proposal: Weights | null;
  proposalAsOf: string | null;
  modelId: string | null;
  failures: Failure[];
};

type Profile = { answers?: Record<string, number> } | null;

export function Home({
  demo,
  profile,
  holdings,
  loggedIn,
}: {
  demo: boolean;
  profile: Profile;
  holdings: Holdings | null;
  loggedIn: boolean;
}) {
  const source = demo ? demoSource : apiSource;
  const [panel, setPanel] = useState<"guide" | "chat">("guide");
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const storageKey = `ra-guide:${source.demo ? "demo" : "api"}`;
  const [answers, setAnswers] = useState<Answers>(() => fromProfile(profile));
  const [notes, setNotes] = useState<Record<string, string>>({});
  const [last, setLast] = useState<string | null>(null);
  const [showCompare, setShowCompare] = useState(false);
  const [kept, setKept] = useState(false);

  useEffect(() => {
    let alive = true;
    (async () => {
      const [portfolio, optimized] = await Promise.all([source.section("portfolio"), source.optimize()]);
      if (!alive) return;
      const failures: Failure[] = [];
      let current: Weights | null = null;
      let currentAsOf: string | null = null;
      let currentSource: Loaded["currentSource"] = null;
      if (!demo && holdings) {
        // 로그인 사용자가 입력한 보유 자산이 있으면 그것이 '현재 비중'이다.
        current = weightsDict({
          asset_weights: holdings.positions.map((p) => ({ asset: p.asset, weight: p.weight })),
          cash_weight: holdings.cash_weight,
        });
        currentAsOf = holdings.updated_at;
        currentSource = "mine";
      } else if (portfolio.ok) {
        const w = portfolio.value.data.weights as Parameters<typeof weightsDict>[0] | null | undefined;
        if (w) {
          current = weightsDict(w);
          currentAsOf = portfolio.value.as_of;
          currentSource = "engine";
        }
      } else failures.push(portfolio);
      let proposal: Weights | null = null;
      let proposalAsOf: string | null = null;
      let modelId: string | null = null;
      if (optimized.ok) {
        proposal = weightsDict(optimized.value.weights);
        proposalAsOf = optimized.value.as_of;
        modelId = optimized.value.model_id;
      } else failures.push(optimized);
      setLoaded({ current, currentAsOf, currentSource, proposal, proposalAsOf, modelId, failures });
    })();
    return () => {
      alive = false;
    };
  }, [source, demo, holdings]);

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

  const rows: Row[] | null = useMemo(() => {
    if (!loaded?.proposal) return null;
    return compare(loaded.current ?? {}, loaded.proposal);
  }, [loaded]);

  const record = useCallback((key: string, value: string, note?: string) => {
    setAnswers((a) => ({ ...a, [key]: value }));
    setLast(key);
    if (note) setNotes((n) => ({ ...n, [key]: note }));
    if ((key === "compare" && value === "compare") || (key === "drift" && value === "look")) {
      setShowCompare(true);
      setKept(false);
    }
    if (key === "compare" && value === "keep") setKept(true);
  }, []);

  const undo = useCallback((key: string) => {
    setAnswers((a) => {
      const next = { ...a };
      delete next[key];
      return next;
    });
    setLast(null);
  }, []);

  return (
    <div className="grid gap-5 lg:grid-cols-[1.6fr_1fr] lg:items-start">
      <div className="order-2 min-w-0 space-y-5 lg:order-1">
        {!demo && loggedIn && !holdings && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-line-strong px-4 py-3 text-[13px]">
            <p className="text-ink-2">내 자산을 입력하면 엔진 제안과 내 포트폴리오를 바로 비교해 드려요.</p>
            <Link href="/app/portfolio" className="font-medium text-ink underline-offset-4 hover:underline">
              내 자산 입력하기
            </Link>
          </div>
        )}
        {loaded === null ? (
          <Skeleton />
        ) : (
          <Portfolio
            loaded={loaded}
            rows={rows}
            demo={source.demo}
            answers={answers}
            showCompare={showCompare}
            kept={kept}
            onCompare={() => {
              setShowCompare(true);
              setKept(false);
            }}
            onKeep={() => {
              setKept(true);
              setShowCompare(false);
            }}
            onClose={() => setShowCompare(false)}
          />
        )}
        <Why source={source} focusAsset={rows?.[0]?.asset ?? null} />
      </div>
      <aside className="order-1 space-y-3 lg:sticky lg:top-6 lg:order-2" aria-label="가이드와 대화">
        <div role="tablist" aria-label="도움 방식" className="flex gap-1 rounded-xl border border-line p-1 text-[13px]">
          {(
            [
              ["guide", "가이드 질문"],
              ["chat", "로보어드바이저와 대화"],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={panel === key}
              onClick={() => setPanel(key)}
              className={`flex-1 rounded-lg px-3 py-2 transition-colors ${
                panel === key ? "bg-white/[0.08] text-ink" : "text-ink-2 hover:text-ink"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        {panel === "guide" ? (
          <Guide
            answers={answers}
            notes={notes}
            last={last}
            rows={rows}
            ready={loaded !== null}
            onAnswer={record}
            onUndo={undo}
          />
        ) : (
          <Chat enabled={!demo && loggedIn} loggedIn={loggedIn} guide={answers} />
        )}
      </aside>
    </div>
  );
}

function Skeleton() {
  return (
    <div className="glass animate-pulse rounded-2xl p-7" aria-busy="true" aria-label="불러오는 중">
      <div className="h-7 w-2/3 rounded bg-white/10" />
      <div className="mt-3 h-4 w-1/2 rounded bg-white/5" />
      <div className="mt-8 h-40 rounded-xl bg-white/5" />
    </div>
  );
}

function date(iso: string | null) {
  return iso ? iso.slice(0, 10) : null;
}

function daysSince(iso: string) {
  return Math.floor((Date.now() - new Date(iso).getTime()) / 86_400_000);
}

function Basis({ loaded, demo }: { loaded: Loaded; demo: boolean }) {
  const tags: string[] = [];
  if (demo) tags.push("데모");
  if (loaded.currentAsOf) {
    tags.push(
      loaded.currentSource === "mine"
        ? `내 자산 입력일 ${date(loaded.currentAsOf)}`
        : `현재 비중 기준일 ${date(loaded.currentAsOf)} · 엔진 기준 포트폴리오`,
    );
  }
  if (loaded.proposalAsOf) tags.push(`제안 기준일 ${date(loaded.proposalAsOf)}`);
  tags.push(`근거 ${ENGINE}`);
  if (loaded.modelId && !demo) tags.push(`모델 ${loaded.modelId.slice(0, 12)}`);
  return (
    <ul className="flex flex-wrap gap-1.5" aria-label="기준">
      {tags.map((tag) => (
        <li key={tag} className="rounded border border-line px-2 py-1 text-[11px] text-ink-2">
          {tag}
        </li>
      ))}
    </ul>
  );
}

function Verdict({ title, detail }: { title: string; detail: string }) {
  return (
    <div>
      <BlurIn as="h1" className="text-[clamp(24px,2.4vw,32px)] font-medium tracking-tight">
        {title}
      </BlurIn>
      <BlurIn as="p" delay={0.12} className="mt-2 text-[14px] leading-relaxed text-ink-2">
        {detail}
      </BlurIn>
    </div>
  );
}

function Portfolio(props: {
  loaded: Loaded;
  rows: Row[] | null;
  demo: boolean;
  answers: Answers;
  showCompare: boolean;
  kept: boolean;
  onCompare: () => void;
  onKeep: () => void;
  onClose: () => void;
}) {
  const { loaded, rows, demo, answers, showCompare, kept } = props;

  if (!loaded.current && !loaded.proposal) {
    return <NoData demo={demo} failures={loaded.failures} />;
  }

  const stale =
    !demo && loaded.proposalAsOf && daysSince(loaded.proposalAsOf) > STALE_DAYS ? daysSince(loaded.proposalAsOf) : null;

  if (!rows) {
    const only = compare(loaded.current ?? {}, loaded.current ?? {}).sort((a, b) => b.current - a.current);
    return (
      <section className="glass space-y-6 rounded-2xl p-6 sm:p-7">
        <Verdict
          title="현재 비중을 보여드릴게요"
          detail="조정안은 데이터 준비 중이에요. 엔진 결과가 연결되면 비교해 드릴게요."
        />
        <Basis loaded={loaded} demo={demo} />
        <Table rows={only} currentOnly />
      </section>
    );
  }

  const [kind, , moved] = verdict(rows);
  const top = rows[0];
  const ordered = [...rows].sort((a, b) => b.current - a.current);
  const focus = answers.drift === "look" ? drift(rows)?.asset ?? null : null;

  return (
    <>
      <section className="glass space-y-6 rounded-2xl p-6 sm:p-7">
        {kind === "keep" ? (
          <Verdict
            title="지금 비중을 유지해도 괜찮아요"
            detail="엔진 제안과 비교해 모든 자산이 3%p 안에서만 달라져요."
          />
        ) : (
          <Verdict
            title="비중을 조금 조정하는 걸 제안해요"
            detail={`${moved}개 자산이 3%p 이상 달라지고, 가장 큰 변화는 ${displayName(top.asset)} ${pp(top.change)}예요.`}
          />
        )}
        <Basis loaded={loaded} demo={demo} />
        {stale !== null && (
          <p role="status" className="rounded-md border border-line-strong px-3 py-2 text-[13px] text-ink-2">
            제안 기준일이 {stale}일 전이에요. 최신 시장 상황과 다를 수 있어요.
          </p>
        )}
        {!showCompare && !kept && (
          <>
            <button
              type="button"
              onClick={kind === "adjust" ? props.onCompare : props.onKeep}
              className="rounded-md bg-ink px-5 py-3 text-[14px] font-medium text-bg transition-colors hover:bg-white"
            >
              {kind === "adjust" ? "조정안 비교하기" : "비중 유지하기"}
            </button>
            <div>
              <p className="label mb-3">현재 포트폴리오</p>
              <Table rows={ordered.slice(0, 6)} currentOnly />
              {ordered.length > 6 && (
                <details className="mt-2 text-[13px] text-ink-2">
                  <summary className="cursor-pointer py-2 hover:text-ink">나머지 {ordered.length - 6}개 자산</summary>
                  <Table rows={ordered.slice(6)} currentOnly />
                </details>
              )}
            </div>
          </>
        )}
      </section>

      <AnimatePresence mode="popLayout">
        {kept && (
          <motion.section
            key="kept"
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.5, ease: EASE }}
            className="glass rounded-2xl p-6"
          >
            <p className="text-[16px] font-medium">현재 비중을 유지하기로 했어요</p>
            <p className="mt-2 text-[13px] text-ink-2">
              아무것도 바뀌지 않았어요. 생각이 바뀌면 언제든 다시 비교할 수 있어요.
            </p>
            <button type="button" onClick={props.onCompare} className="mt-4 text-[13px] text-ink underline-offset-4 hover:underline">
              다시 비교하기
            </button>
          </motion.section>
        )}
        {showCompare && (
          <motion.section
            key="compare"
            initial={{ opacity: 0, y: 16, filter: "blur(6px)" }}
            animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.6, ease: EASE }}
            className="glass rounded-2xl p-6 sm:p-7"
            aria-label="현재 비중과 제안 비중 비교"
          >
            <p className="text-[16px] font-medium">현재 비중 → 제안 비중</p>
            <Bars rows={rows} focus={focus} />
            <div className="mt-6">
              <Table rows={rows} focus={focus} />
            </div>
            <div className="mt-7 grid gap-6 sm:grid-cols-2">
              <div>
                <p className="text-[14px] font-medium">왜 바꾸나요</p>
                <Bullets lines={reasons(rows)} />
              </div>
              <div>
                <p className="text-[14px] font-medium">바꾸면 감수할 점</p>
                <Bullets lines={tradeoffs(rows, answers)} />
              </div>
            </div>
            <p className="mt-6 text-[12px] leading-relaxed text-ink-3">
              비중은 시장 데이터로 계산한 엔진 결과예요. 가이드 답변은 비중 계산에 반영되지 않고, 감수할 점을
              설명하는 데만 쓰였어요. 이 화면은 매매를 실행하지 않아요.
            </p>
            <div className="mt-5 flex flex-wrap gap-3">
              <button
                type="button"
                onClick={props.onKeep}
                className="rounded-md border border-line-strong px-4 py-2.5 text-[13px] hover:bg-white/5"
              >
                비중 유지하기
              </button>
              <button type="button" onClick={props.onClose} className="px-2 py-2.5 text-[13px] text-ink-2 hover:text-ink">
                비교 닫기
              </button>
            </div>
          </motion.section>
        )}
      </AnimatePresence>
    </>
  );
}

function NoData({ demo, failures }: { demo: boolean; failures: Failure[] }) {
  const unexpected = failures.find((f) => f.code !== "service_unavailable" && f.status !== 404);
  return (
    <section className="glass space-y-5 rounded-2xl p-6 sm:p-7">
      <Verdict
        title="지금 비중을 판단할 데이터를 준비하고 있어요"
        detail="자산배분 엔진의 결과가 연결되면, 바꿔야 할지와 그 이유를 여기에서 알려드려요."
      />
      {unexpected && (
        <p role="status" className="rounded-md border border-line-strong px-3 py-2 text-[12px] text-ink-2">
          API 응답: {unexpected.code} ({unexpected.status || "연결 실패"})
          {unexpected.correlationId ? ` · 추적 ID ${unexpected.correlationId}` : ""}
        </p>
      )}
      {!demo && (
        <>
          <p className="text-[13px] text-ink-2">
            그동안 예시 데이터로 전체 흐름을 먼저 살펴볼 수 있어요. 예시 화면에는 모두 ‘데모’ 표시가 붙어요.
          </p>
          <Link
            href="/app?demo=1"
            className="inline-block rounded-md bg-ink px-5 py-3 text-[14px] font-medium text-bg hover:bg-white"
          >
            데모로 둘러보기
          </Link>
        </>
      )}
    </section>
  );
}

function Bullets({ lines }: { lines: string[] }) {
  return (
    <ul className="mt-3 space-y-2 text-[13px] leading-relaxed text-ink-2">
      {lines.map((line) => (
        <li key={line} className="flex gap-2">
          <span aria-hidden className="mt-[9px] size-1 shrink-0 rounded-full bg-ink-3" />
          {line}
        </li>
      ))}
    </ul>
  );
}

function Table({ rows, currentOnly = false, focus = null }: { rows: Row[]; currentOnly?: boolean; focus?: string | null }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-[13px]">
        <thead>
          <tr className="text-left text-[11px] text-ink-3">
            <th className="pb-2 font-normal">자산</th>
            <th className="pb-2 text-right font-normal">현재</th>
            {!currentOnly && (
              <>
                <th className="pb-2 text-right font-normal">제안</th>
                <th className="pb-2 text-right font-normal">변화</th>
              </>
            )}
          </tr>
        </thead>
        <tbody className="tabular">
          {rows.map((r) => (
            <tr key={r.asset} className={`border-t border-line ${r.asset === focus ? "bg-white/[0.06]" : ""}`}>
              <td className="py-2.5 pr-3">
                {displayName(r.asset)}
                {r.asset !== CASH && <span className="ml-1.5 text-[11px] text-ink-4">{r.asset}</span>}
              </td>
              <td className="py-2.5 text-right">{percent(r.current)}</td>
              {!currentOnly && (
                <>
                  <td className="py-2.5 text-right">{percent(r.proposed)}</td>
                  <td className={`py-2.5 text-right ${Math.abs(r.change) < 0.0005 ? "text-ink-4" : r.change > 0 ? "text-ink" : "text-ink-2"}`}>
                    {pp(r.change)}
                  </td>
                </>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** 자산별 현재(빗금) → 제안(흰색) 막대. 상위 8개만 그리고 나머지는 표로 본다. */
function Bars({ rows, focus }: { rows: Row[]; focus: string | null }) {
  const reduce = useReducedMotion();
  const shown = rows.slice(0, 8);
  const max = Math.max(...shown.flatMap((r) => [r.current, r.proposed]), 0.01);
  return (
    <div className="mt-5 space-y-3" role="list" aria-label="변화가 큰 자산 8개">
      {shown.map((r, i) => (
        <div
          key={r.asset}
          role="listitem"
          className={`grid grid-cols-[96px_1fr_64px] items-center gap-3 rounded-md px-1 ${r.asset === focus ? "bg-white/[0.05]" : ""}`}
        >
          <span className="truncate text-[12px] text-ink-2">{displayName(r.asset)}</span>
          <div className="space-y-1">
            {(["current", "proposed"] as const).map((kind) => (
              <motion.div
                key={kind}
                className={`h-2 rounded-sm ${kind === "current" ? "hatch" : "bg-ink"}`}
                style={{ width: `${(r[kind] / max) * 100}%`, transformOrigin: "left" }}
                initial={reduce ? false : { scaleX: 0 }}
                animate={{ scaleX: 1 }}
                transition={{ duration: 0.7, delay: (kind === "proposed" ? 0.25 : 0) + i * 0.05, ease: EASE }}
                aria-label={`${displayName(r.asset)} ${kind === "current" ? "현재" : "제안"} ${percent(r[kind])}`}
              />
            ))}
          </div>
          <span className="tabular text-right text-[12px]">{pp(r.change)}</span>
        </div>
      ))}
      <p className="flex gap-4 pt-1 text-[11px] text-ink-3">
        <span className="flex items-center gap-1.5">
          <span className="hatch inline-block h-2 w-4 rounded-sm" /> 현재
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-2 w-4 rounded-sm bg-ink" /> 제안
        </span>
      </p>
    </div>
  );
}
