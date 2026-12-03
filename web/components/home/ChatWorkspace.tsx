"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { ViewTabs } from "@/components/ViewTabs";
import { Chat } from "@/components/home/Chat";
import { type Weights, fromProfile } from "@/lib/advisor";
import { type DashboardData, loadDashboard } from "@/lib/dashboard";
import { type Holdings, apiSource } from "@/lib/source";

const views = [
  { id: "chat", label: "채팅" },
  { id: "evidence", label: "포트폴리오 근거" },
] as const;

function WeightsList({ title, weights, date }: { title: string; weights: Weights | null; date?: string | null }) {
  return (
    <section className="space-y-2">
      <h3 className="text-sm font-medium">{title}</h3>
      {date && <p className="text-xs text-ink-3">기준 {date.slice(0, 10)}</p>}
      {weights && Object.keys(weights).length > 0 ? (
        <dl className="divide-y divide-line rounded-xl border border-line px-3 text-sm">
          {Object.entries(weights).sort((a, b) => b[1] - a[1]).map(([asset, weight]) => (
            <div key={asset} className="flex justify-between gap-3 py-2">
              <dt className="text-ink-2">{asset}</dt>
              <dd className="tabular-nums">{(weight * 100).toFixed(1)}%</dd>
            </div>
          ))}
        </dl>
      ) : <p className="text-sm text-ink-3">표시할 비중이 없어요.</p>}
    </section>
  );
}

export function ChatWorkspace({ userId, profile, holdings, openHoldings }: {
  userId: string;
  profile: { answers?: Record<string, number> } | null;
  holdings: Holdings | null;
  openHoldings: boolean;
}) {
  const [view, setView] = useState<"chat" | "evidence">("chat");
  const [data, setData] = useState<DashboardData | null>(null);
  useEffect(() => {
    let active = true;
    void loadDashboard(apiSource, holdings).then((result) => { if (active) setData(result); });
    return () => { active = false; };
  }, [holdings]);

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 sm:gap-4">
      <header className="flex shrink-0 flex-wrap items-center justify-between gap-2.5">
        <h1 className="text-xl font-medium tracking-tight sm:text-2xl">로보어드바이저 채팅</h1>
        <ViewTabs label="채팅 보기" views={views} selected={view} select={setView} />
      </header>
      <div hidden={view !== "chat"} className="min-h-0 flex-1">
        <section aria-label="로보어드바이저 채팅" className="glass flex h-full min-h-0 flex-col overflow-hidden rounded-2xl">
          <Chat key={`${userId}:${openHoldings}`} openHoldings={openHoldings} userId={userId} data={data} guide={fromProfile(profile)} enabled loggedIn embedded />
        </section>
      </div>
      {view === "evidence" && (
        <section className="glass min-h-0 flex-1 overflow-y-auto overscroll-contain rounded-2xl p-4 sm:p-6">
          <div className="mx-auto max-w-4xl space-y-4">
            {!data ? <p role="status" className="text-base text-ink-3">비중을 불러오는 중이에요.</p> : (
              <div className="grid gap-5 md:grid-cols-2">
                <WeightsList title={data.currentSource === "mine" ? "내 자산 비중" : "엔진 기준 비중"} weights={data.current} date={data.currentAsOf} />
                <WeightsList title={data.proposalKind === "historical_research" ? "과거 평가 제안" : "엔진 제안"} weights={data.proposal} date={data.proposalAsOf} />
              </div>
            )}
            <Link href="/app/portfolio" className="inline-block text-sm text-ink-2 underline underline-offset-4">내 자산 관리</Link>
          </div>
        </section>
      )}
    </div>
  );
}
