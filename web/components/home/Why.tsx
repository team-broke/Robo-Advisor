"use client";

import { useState } from "react";

import { displayName, percent } from "@/lib/advisor";
import type { Result, Section, SectionResponse, Source } from "@/lib/source";

const PANELS: { section: Section; title: string; description: string }[] = [
  { section: "shap", title: "결정에 영향을 준 신호", description: "SHAP으로 어떤 지표가 비중을 움직였는지 봐요." },
  {
    section: "rl_performance",
    title: "과거 성과 비교",
    description: "같은 기간·비용에서 다른 전략과 비교한 백테스트 지표예요.",
  },
  { section: "risk_monitor", title: "위험 지표", description: "VaR·CVaR, 낙폭 한도와 Safe-Guard 발동 기록이에요." },
  {
    section: "anova",
    title: "통계적으로 의미 있는 차이인가요?",
    description: "전략·보상 간 차이를 ANOVA로 검정했어요.",
  },
];

/** "왜 이렇게 제안했나요?": 펼칠 때 해당 섹션을 한 번만 불러온다. */
export function Why({ source, focusAsset }: { source: Source; focusAsset: string | null }) {
  return (
    <section aria-labelledby="why-title" className="pt-4">
      <h2 id="why-title" className="text-[20px] font-medium tracking-tight">
        왜 이렇게 제안했나요?
      </h2>
      <p className="mt-1 text-[13px] text-ink-2">필요할 때 하나씩 펼쳐 보세요.</p>
      <div className="mt-4 divide-y divide-line overflow-hidden rounded-2xl border border-line">
        {PANELS.map((panel) => (
          <Panel key={panel.section} source={source} focusAsset={focusAsset} {...panel} />
        ))}
        <details className="group">
          <summary className="flex cursor-pointer items-center justify-between px-5 py-4 text-[14px] hover:bg-white/[0.03]">
            관련 뉴스·공시
            <Chevron />
          </summary>
          <p className="px-5 pb-5 text-[13px] text-ink-2">
            평가 시점 이전에 공개된 문서만 인용하는 출처 기반 리서치예요. 웹 화면에서는 아직 요청할 수 없어요.
          </p>
        </details>
      </div>
    </section>
  );
}

function Chevron() {
  return (
    <svg aria-hidden viewBox="0 0 16 16" className="size-4 text-ink-3 transition-transform group-open:rotate-180">
      <path d="M4 6l4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.5" />
    </svg>
  );
}

function Panel({
  source,
  section,
  title,
  description,
  focusAsset,
}: {
  source: Source;
  section: Section;
  title: string;
  description: string;
  focusAsset: string | null;
}) {
  const [result, setResult] = useState<Result<SectionResponse> | null>(null);
  const [loading, setLoading] = useState(false);

  async function open(event: React.SyntheticEvent<HTMLDetailsElement>) {
    if (!event.currentTarget.open || result || loading) return;
    setLoading(true);
    setResult(await source.section(section));
    setLoading(false);
  }

  return (
    <details className="group" onToggle={open}>
      <summary className="flex cursor-pointer items-center justify-between gap-4 px-5 py-4 text-[14px] hover:bg-white/[0.03]">
        {title}
        <Chevron />
      </summary>
      <div className="px-5 pb-6">
        <p className="text-[12px] text-ink-3">{description}</p>
        <div className="mt-4">
          {loading || !result ? (
            <p className="text-[13px] text-ink-3">불러오는 중…</p>
          ) : !result.ok ? (
            <p className="text-[13px] text-ink-2">데이터 준비 중이에요.</p>
          ) : (
            <>
              <Meta response={result.value} demo={source.demo} />
              <Body response={result.value} focusAsset={focusAsset} />
              <Plots response={result.value} source={source} />
            </>
          )}
        </div>
      </div>
    </details>
  );
}

function Meta({ response, demo }: { response: SectionResponse; demo: boolean }) {
  return (
    <p className="mb-4 flex flex-wrap gap-1.5 text-[11px] text-ink-3">
      {demo && <span className="rounded border border-line-strong px-1.5 py-0.5">데모</span>}
      <span className="rounded border border-line px-1.5 py-0.5">기준일 {response.as_of.slice(0, 10)}</span>
      <span className="rounded border border-line px-1.5 py-0.5">산출물 {response.artifact_version.slice(0, 8)}</span>
    </p>
  );
}

function Plots({ response, source }: { response: SectionResponse; source: Source }) {
  if (!response.plots.length) return null;
  return (
    <div className="mt-5 grid gap-3 sm:grid-cols-2">
      {response.plots.map((plot) => {
        const url = source.plotUrl(response.section, plot.id);
        return url ? (
          <figure key={plot.id} className="overflow-hidden rounded-lg border border-line bg-white">
            {/* eslint-disable-next-line @next/next/no-img-element -- 사전 계산 PNG를 BFF로 그대로 받는다 */}
            <img src={url} alt={plot.title} loading="lazy" className="w-full" />
            <figcaption className="bg-surface-solid px-3 py-2 text-[12px] text-ink-2">{plot.title}</figcaption>
          </figure>
        ) : null;
      })}
    </div>
  );
}

const FEATURE_KIND: Record<string, string> = {
  rsi14: "RSI(14)",
  macd: "MACD",
  volatility20: "20일 변동성",
};

function feature(name: string) {
  const [kind, asset] = name.split("__");
  return asset ? `${displayName(asset)} ${FEATURE_KIND[kind] ?? kind}` : name;
}

type Num = number | null | undefined;
const num = (value: Num, digits = 2) => (typeof value === "number" ? value.toFixed(digits) : "–");
const pct = (value: Num) => (typeof value === "number" ? percent(value) : "–");

function Body({ response, focusAsset }: { response: SectionResponse; focusAsset: string | null }) {
  const data = response.data as Record<string, unknown>;
  switch (response.section) {
    case "shap": {
      const summary = ((data.summary as { feature: string; mean_abs_shap: number }[]) ?? []).slice(0, 8);
      if (!summary.length) return <p className="text-[13px] text-ink-2">데이터 준비 중이에요.</p>;
      const max = Math.max(...summary.map((s) => s.mean_abs_shap));
      return (
        <>
          <p className="mb-3 text-[12px] text-ink-3">
            출력 {String(data.output ?? focusAsset ?? "미지정")} · 단위 {String(data.unit ?? "미지정")}
          </p>
          <ul className="space-y-2.5">
            {summary.map((s) => (
              <li key={s.feature}>
                <div className="flex justify-between text-[12px] text-ink-2">
                  <span>{feature(s.feature)}</span>
                  <span className="tabular">{s.mean_abs_shap.toFixed(3)}</span>
                </div>
                <div className="mt-1 h-1.5 rounded-sm bg-white/5">
                  <div className="h-full rounded-sm bg-ink" style={{ width: `${(s.mean_abs_shap / max) * 100}%` }} />
                </div>
              </li>
            ))}
          </ul>
        </>
      );
    }
    case "rl_performance": {
      const rows = (data.metrics as { strategy: string; metrics: Record<string, Num> }[]) ?? [];
      if (!rows.length) return <p className="text-[13px] text-ink-2">데이터 준비 중이에요.</p>;
      return (
        <div className="overflow-x-auto">
          <table className="w-full text-[13px]">
            <thead>
              <tr className="text-left text-[11px] text-ink-3">
                <th className="pb-2 font-normal">전략</th>
                <th className="pb-2 text-right font-normal">누적 수익</th>
                <th className="pb-2 text-right font-normal">변동성</th>
                <th className="pb-2 text-right font-normal">최대 낙폭</th>
                <th className="pb-2 text-right font-normal">샤프</th>
              </tr>
            </thead>
            <tbody className="tabular">
              {rows.map((r) => (
                <tr key={r.strategy} className="border-t border-line">
                  <td className="py-2.5">{r.strategy}</td>
                  <td className="py-2.5 text-right">{pct(r.metrics.cumulative_return)}</td>
                  <td className="py-2.5 text-right">{pct(r.metrics.volatility)}</td>
                  <td className="py-2.5 text-right">{pct(r.metrics.mdd)}</td>
                  <td className="py-2.5 text-right">{num(r.metrics.sharpe)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
    }
    case "risk_monitor": {
      const gauges: [string, Num, Num][] = [
        ["VaR 95%", data.var_95 as Num, data.var_limit as Num],
        ["CVaR 95%", data.cvar_95 as Num, data.cvar_limit as Num],
      ];
      const events = (data.safeguard_events as unknown[]) ?? [];
      const tags = (data.tags as { asset: string; event_type: string; severity: number }[]) ?? [];
      return (
        <div className="space-y-5">
          {gauges.map(([label, value, limit]) => (
            <div key={label}>
              <div className="flex justify-between text-[12px] text-ink-2">
                <span>{label}</span>
                <span className="tabular">
                  {pct(value)} / 한도 {pct(limit)}
                </span>
              </div>
              {typeof value === "number" && typeof limit === "number" && limit > 0 && (
                <div className="mt-1.5 h-1.5 rounded-sm bg-white/5">
                  <div
                    className={`h-full rounded-sm ${value > limit ? "hatch" : "bg-ink"}`}
                    style={{ width: `${Math.min(value / limit, 1) * 100}%` }}
                  />
                </div>
              )}
            </div>
          ))}
          <p className="text-[13px] text-ink-2">
            낙폭 한도 {pct(data.mdd_limit as Num)} · Safe-Guard 발동 {events.length}회
          </p>
          {tags.length > 0 && (
            <ul className="space-y-1 text-[12px] text-ink-2">
              {tags.slice(0, 5).map((t, i) => (
                <li key={i}>
                  {displayName(t.asset)} · {t.event_type === "sharp_move" ? "급변동" : t.event_type} · 강도{" "}
                  {num(t.severity)}
                </li>
              ))}
            </ul>
          )}
        </div>
      );
    }
    case "anova": {
      const alpha = (data.alpha as number) ?? 0.05;
      const rows = (data.results as { effect: string; F: Num; p: Num; eta_squared: Num }[]) ?? [];
      if (!rows.length) return <p className="text-[13px] text-ink-2">데이터 준비 중이에요.</p>;
      return (
        <>
          <p className="mb-3 text-[12px] text-ink-3">
            주 지표 {String(data.metric ?? "미지정")} · 유의수준 {alpha}
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-[13px]">
              <thead>
                <tr className="text-left text-[11px] text-ink-3">
                  <th className="pb-2 font-normal">요인</th>
                  <th className="pb-2 text-right font-normal">F</th>
                  <th className="pb-2 text-right font-normal">p</th>
                  <th className="pb-2 text-right font-normal">η²</th>
                  <th className="pb-2 text-right font-normal">판정</th>
                </tr>
              </thead>
              <tbody className="tabular">
                {rows.map((r) => (
                  <tr key={r.effect} className="border-t border-line">
                    <td className="py-2.5">{r.effect}</td>
                    <td className="py-2.5 text-right">{num(r.F)}</td>
                    <td className="py-2.5 text-right">{num(r.p, 3)}</td>
                    <td className="py-2.5 text-right">{num(r.eta_squared)}</td>
                    <td className="py-2.5 text-right">
                      {typeof r.p === "number" && r.p < alpha ? "의미 있음" : "차이 불확실"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      );
    }
    default:
      return null;
  }
}
