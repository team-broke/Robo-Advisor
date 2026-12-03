"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { Chat } from "@/components/home/Chat";
import { type Weights, fromProfile } from "@/lib/advisor";
import { type DashboardData, loadDashboard } from "@/lib/dashboard";
import { type Holdings, apiSource } from "@/lib/source";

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
  const [data, setData] = useState<DashboardData | null>(null);
  useEffect(() => {
    let active = true;
    void loadDashboard(apiSource, holdings).then((result) => { if (active) setData(result); });
    return () => { active = false; };
  }, [holdings]);

  return (
    <div className="space-y-5">
      <h1 className="text-2xl font-medium tracking-tight">대화</h1>
      <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(240px,0.46fr)]">
        <section aria-label="로보어드바이저 대화" className="glass flex h-[min(650px,calc(100dvh-175px))] min-h-[360px] flex-col rounded-2xl">
          <Chat key={`${userId}:${openHoldings}`} openHoldings={openHoldings} userId={userId} guide={fromProfile(profile)} enabled loggedIn embedded />
        </section>
        <aside className="glass space-y-4 rounded-2xl p-4 sm:p-5">
          <h2 className="text-base font-medium">대화 근거</h2>
          {!data ? <p role="status" className="text-sm text-ink-3">비중을 불러오는 중이에요.</p> : (
            <>
              <WeightsList title={data.currentSource === "mine" ? "내 자산 비중" : "엔진 기준 비중"} weights={data.current} date={data.currentAsOf} />
              <WeightsList title={data.proposalKind === "historical_research" ? "과거 평가 제안" : "엔진 제안"} weights={data.proposal} date={data.proposalAsOf} />
            </>
          )}
          <Link href="/app/portfolio" className="inline-block text-sm text-ink-2 underline underline-offset-4">내 자산 관리</Link>
        </aside>
      </div>
    </div>
  );
}
