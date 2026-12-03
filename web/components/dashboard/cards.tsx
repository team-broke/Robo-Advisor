"use client";

import { motion } from "motion/react";
import { ReactNode, useId } from "react";

import { useReducedMotionSafe } from "@/lib/motion";
import { CountUp, EASE, Sparkline } from "@/components/motion/primitives";
import { type Row, type Weights, displayName, percent, pp } from "@/lib/advisor";
import { readableWon } from "@/lib/amount";
import {
  type AssetClass,
  CLASSES,
  type Point,
  type Risk,
  type Signal,
  type StrategyRow,
  classTotals,
  featureLabel,
} from "@/lib/dashboard";

// ---------------------------------------------------------------- 공통

export function Card({
  title,
  tag,
  action,
  children,
  className = "",
}: {
  title: string;
  tag?: ReactNode;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`glass rounded-2xl p-5 ${className}`}>
      <header className="flex items-center justify-between gap-3">
        <h3 className="label">{title}</h3>
        <div className="flex items-center gap-2">
          {action}
          {tag}
        </div>
      </header>
      <div className="mt-4">{children}</div>
    </section>
  );
}

export function Tag({ children }: { children: ReactNode }) {
  return (
    <span className="whitespace-nowrap rounded border border-line-strong px-1.5 py-0.5 text-[10px] tracking-wider text-ink-3">
      {children}
    </span>
  );
}

export function Pending({ text = "엔진 결과가 연결되면 보여드려요." }: { text?: string }) {
  return (
    <div className="flex min-h-24 flex-col justify-center gap-2 rounded-xl border border-dashed border-line-strong px-4 py-5">
      <span className="w-fit rounded bg-tint/5 px-1.5 py-0.5 text-[10px] text-ink-3">준비 중</span>
      <p className="text-[13px] text-ink-2">{text}</p>
    </div>
  );
}

const SHADE: Record<AssetClass, string> = { 주식: "var(--series-1)", 채권: "var(--series-2)", 대체: "var(--series-3)", 현금: "var(--series-4)" };

function ClassSwatch({ name }: { name: AssetClass }) {
  return name === "현금" ? (
    <span className="hatch inline-block size-2.5 rounded-sm" />
  ) : (
    <span className="inline-block size-2.5 rounded-sm" style={{ background: SHADE[name] }} />
  );
}

// ---------------------------------------------------------------- 도넛

export function Donut({ weights, size = 148, label, sub }: { weights: Weights; size?: number; label: ReactNode; sub?: string }) {
  const reduce = useReducedMotionSafe();
  const hatchId = useId();
  const totals = classTotals(weights);
  const r = 15.9155; // 둘레 100
  let offset = 25;
  return (
    <div className="relative shrink-0" style={{ width: size, height: size }}>
      <svg viewBox="0 0 42 42" className="size-full -rotate-0" role="img" aria-label="자산군 비중 도넛 차트">
        <defs>
          <pattern id={hatchId} width="1.6" height="1.6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="1.6" height="1.6" fill="var(--surface-solid)" />
            <line x1="0" y1="0" x2="0" y2="1.6" stroke="var(--ink-3)" strokeWidth="0.5" />
          </pattern>
        </defs>
        <circle cx="21" cy="21" r={r} fill="none" stroke="color-mix(in srgb, var(--tint) 6%, transparent)" strokeWidth="4.2" />
        {CLASSES.map((name, i) => {
          const value = Math.max(totals[name], 0) * 100;
          if (value <= 0) return null;
          const dash = `${Math.max(value - 0.6, 0.1)} ${100 - Math.max(value - 0.6, 0.1)}`;
          const circle = (
            <motion.circle
              key={name}
              cx="21"
              cy="21"
              r={r}
              fill="none"
              stroke={name === "현금" ? `url(#${hatchId})` : SHADE[name]}
              strokeWidth="4.2"
              strokeDasharray={dash}
              strokeDashoffset={offset}
              initial={reduce ? false : { opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.5, delay: i * 0.08, ease: EASE }}
            />
          );
          offset -= value;
          return circle;
        })}
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
        <div className="tabular text-[18px] font-light leading-tight">{label}</div>
        {sub && <div className="mt-0.5 text-[10px] text-ink-3">{sub}</div>}
      </div>
    </div>
  );
}

export function ClassLegend({ weights, compareTo }: { weights: Weights; compareTo?: Weights | null }) {
  const totals = classTotals(weights);
  const other = compareTo ? classTotals(compareTo) : null;
  return (
    <ul className="space-y-2 text-[13px]">
      {CLASSES.map((name) => (
        <li key={name} className="flex items-center justify-between gap-3">
          <span className="flex items-center gap-2 text-ink-2">
            <ClassSwatch name={name} />
            {name}
          </span>
          <span className="tabular">
            {percent(totals[name])}
            {other && <span className="ml-2 text-[11px] text-ink-3">{pp(other[name] - totals[name])}</span>}
          </span>
        </li>
      ))}
    </ul>
  );
}

// ---------------------------------------------------------------- 카드

/** 내 포트폴리오: 도넛 + 자산군 범례 + 상위 자산 */
export function PortfolioCard({
  weights,
  total,
  title,
  tag,
  action,
}: {
  weights: Weights | null;
  total: number | null;
  title: string;
  tag?: ReactNode;
  action?: ReactNode;
}) {
  return (
    <Card title={title} tag={tag} action={action}>
      {weights ? (
        <div className="flex flex-col items-center gap-3 min-[360px]:flex-row">
          <Donut
            weights={weights}
            size={122}
            label={total !== null ? readableWon(total).replace(" 원", "원") : `${Object.keys(weights).length}개`}
            sub={total !== null ? "평가금액" : "자산"}
          />
          <div className="min-w-0 flex-1">
            <ClassLegend weights={weights} />
            <p className="mt-2 text-[12px] text-ink-3">
              가장 큰 자산 ·{" "}
              {Object.entries(weights)
                .sort((a, b) => b[1] - a[1])
                .slice(0, 2)
                .map(([asset, w]) => `${displayName(asset)} ${percent(w, 0)}`)
                .join(", ")}
            </p>
          </div>
        </div>
      ) : (
        <Pending text="보유 자산을 입력하면 비중을 차트로 보여드려요." />
      )}
    </Card>
  );
}

/** 엔진 제안 비중: 주식/채권 + 가장 큰 변화 + 기준일 타임라인 */
export function AllocationCard({
  proposal,
  rows,
  asOf,
  tag,
  delay = 0,
}: {
  proposal: Weights | null;
  rows: Row[] | null;
  asOf: string | null;
  tag?: ReactNode;
  delay?: number;
}) {
  if (!proposal) {
    return (
      <Card title="엔진 제안 비중" tag={tag}>
        <Pending />
      </Card>
    );
  }
  const totals = classTotals(proposal);
  const top = rows?.[0];
  const adjust = rows ? rows.some((r) => Math.abs(r.change) >= 0.03) : false;
  return (
    <Card title="엔진 제안 비중" tag={tag}>
      <ol className="relative space-y-4 border-l border-dashed border-line-strong pl-5">
        <li className="relative">
          <Dot active />
          <div className="flex items-end gap-3">
            <div>
              <CountUp value={totals["주식"]} format={(v) => percent(v, 0)} delay={delay} className="text-3xl font-light" />
              <p className="mt-1 text-xs text-ink-2">주식</p>
            </div>
            <span className="pb-6 text-2xl font-extralight text-ink-4">/</span>
            <div>
              <CountUp value={totals["채권"]} format={(v) => percent(v, 0)} delay={delay + 0.1} className="text-3xl font-light" />
              <p className="mt-1 text-xs text-ink-2">채권</p>
            </div>
          </div>
          {rows && (
            <>
              <p className="mt-4 inline-block rounded bg-tint/10 px-2 py-1 text-[11px] tracking-wide">
                {adjust ? "조정 제안" : "유지 가능"}
              </p>
              {top && Math.abs(top.change) >= 0.0005 && (
                <p className="mt-1.5 text-xs text-ink-3">
                  {displayName(top.asset)} 비중 {pp(top.change)}
                </p>
              )}
            </>
          )}
        </li>
        {asOf && (
          <li className="relative text-xs text-ink-2">
            <Dot active />
            기준일 {asOf.slice(0, 10)}
          </li>
        )}
        <li className="relative text-xs text-ink-4">
          <Dot />
          다음 점검 · 월말 리밸런싱
        </li>
      </ol>
    </Card>
  );
}

function Dot({ active = false }: { active?: boolean }) {
  return (
    <span
      aria-hidden
      className={`absolute -left-[25px] top-1 grid size-[9px] place-items-center rounded-full border bg-bg ${
        active ? "border-ink-2" : "border-ink-4"
      }`}
    >
      {active && <span className="size-[3px] rounded-full bg-ink" />}
    </span>
  );
}

/** 누적 수익 스파크라인 */
export function TrendCard({ points, tag, delay = 0, compact = false }: { points: Point[] | null; tag?: ReactNode; delay?: number; compact?: boolean }) {
  if (!points?.length) {
    return (
      <Card title="PPO 백테스트 누적 수익" tag={tag}>
        <Pending text="백테스트 결과가 연결되면 수익 곡선을 보여드려요." />
      </Card>
    );
  }
  const last = points[points.length - 1].value;
  return (
    <Card title="PPO 백테스트 누적 수익" tag={tag}>
      <p className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <CountUp
          value={last}
          format={(v) => `${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)}%`}
          delay={delay}
          className={compact ? "text-3xl font-light" : "text-4xl font-light sm:text-5xl"}
        />
        <span className="text-xs text-ink-2">
          {points[0].timestamp.slice(0, 10)} – {points[points.length - 1].timestamp.slice(0, 10)}
        </span>
      </p>
      <div className={compact ? "mt-3" : "mt-3 pb-4"}>
        <Sparkline values={points.map((p) => p.value)} stretch className={compact ? "block h-20 w-full" : "block h-[clamp(9rem,32dvh,17rem)] w-full md:h-[clamp(8rem,25dvh,18rem)]"} delay={delay} />
      </div>
    </Card>
  );
}

/** 자산군별 현재(빗금) → 제안(흰색) 막대 */
export function CompareCard({ current, proposal, tag }: { current: Weights | null; proposal: Weights | null; tag?: ReactNode }) {
  const reduce = useReducedMotionSafe();
  if (!current || !proposal) {
    return (
      <Card title="현재 → 제안" tag={tag}>
        <Pending text={current ? "엔진 제안이 나오면 자산군별로 비교해 드려요." : "현재 비중이 있어야 비교할 수 있어요."} />
      </Card>
    );
  }
  const now = classTotals(current);
  const next = classTotals(proposal);
  const max = Math.max(...CLASSES.flatMap((c) => [now[c], next[c]]), 0.01);
  return (
    <Card title="현재 → 제안" tag={tag}>
      <div className="grid grid-cols-4 gap-3">
        {CLASSES.map((name) => (
          <div key={name}>
            <p className="tabular text-xl font-light">{percent(next[name], 0)}</p>
            <p className="text-[11px] text-ink-3">
              {name} <span className="tabular">{pp(next[name] - now[name]).replace("변화 없음", "–")}</span>
            </p>
          </div>
        ))}
      </div>
      <div className="mt-5 space-y-2.5" role="list" aria-label="자산군별 현재와 제안 비중">
        {CLASSES.map((name, i) => (
          <div key={name} role="listitem" className="grid grid-cols-[34px_1fr] items-center gap-2">
            <span className="text-[11px] text-ink-3">{name}</span>
            <div className="space-y-1">
              {([["hatch", now[name], "현재"], ["bg-ink", next[name], "제안"]] as const).map(([cls, value, label], j) => (
                <motion.div
                  key={label}
                  className={`h-2 rounded-sm ${cls}`}
                  style={{ width: `${(value / max) * 100}%`, transformOrigin: "left" }}
                  initial={reduce ? false : { scaleX: 0 }}
                  whileInView={{ scaleX: 1 }}
                  viewport={{ once: true }}
                  transition={{ duration: 0.8, delay: j * 0.3 + i * 0.08, ease: EASE }}
                  aria-label={`${name} ${label} ${percent(value)}`}
                />
              ))}
            </div>
          </div>
        ))}
      </div>
      <p className="mt-4 flex gap-4 text-[11px] text-ink-3">
        <span className="flex items-center gap-1.5">
          <span className="hatch inline-block h-2 w-4 rounded-sm" /> 현재
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-2 w-4 rounded-sm bg-ink" /> 제안
        </span>
      </p>
    </Card>
  );
}

/** 이번 점검 요약: 3%p 이상 바뀌는 자산 수와 상위 변화 */
export function DigestCard({ rows, tag, action }: { rows: Row[] | null; tag?: ReactNode; action?: ReactNode }) {
  if (!rows) {
    return (
      <Card title="이번 점검 요약" tag={tag}>
        <Pending />
      </Card>
    );
  }
  const moved = rows.filter((r) => Math.abs(r.change) >= 0.03).length;
  return (
    <Card title="이번 점검 요약" tag={tag} action={action}>
      <p className="inline-block rounded bg-tint/10 px-2 py-1 text-[11px] tracking-wide">
        {moved ? "조정 제안" : "유지 가능"}
      </p>
      <p className="mt-1.5 text-xs text-ink-3">3%p 이상 바뀌는 자산 {moved}개</p>
      <ul className="mt-4 space-y-2 text-[13px] text-ink-2">
        {rows.slice(0, 4).map((r) => (
          <li key={r.asset} className="flex justify-between gap-3">
            <span>{displayName(r.asset)}</span>
            <span className="tabular">{pp(r.change)}</span>
          </li>
        ))}
      </ul>
    </Card>
  );
}

/** 전략별 누적 수익 막대 */
export function StrategyCard({ strategies, tag, compact = false }: { strategies: StrategyRow[] | null; tag?: ReactNode; compact?: boolean }) {
  const rows = strategies?.flatMap(({ name, cumulative }) => cumulative === null ? [] : [{ name, value: cumulative }]) ?? [];
  if (!rows.length) {
    return (
      <Card title="전략 비교" tag={tag}>
        <Pending text="PPO·MVO·동일가중 비교 결과가 연결되면 보여드려요." />
      </Card>
    );
  }
  const maximum = Math.max(0, ...rows.map(({ value }) => value));
  const minimum = Math.min(0, ...rows.map(({ value }) => value));
  const range = maximum - minimum || 1;
  const zero = 100 * maximum / range;
  return (
    <Card title="전략 비교" tag={tag}>
      <div role="group" aria-label="전략별 누적 수익" className="relative">
        <span aria-hidden className="absolute inset-x-0 border-t border-line-strong" style={{ top: `calc((100% - 3.5rem) * ${zero / 100})` }} />
        <div className="flex gap-2 sm:gap-3">
          {rows.map(({ name, value }) => (
            <div key={name} className="min-w-0 flex-1 text-center">
              <div className={`relative mx-auto w-4/5 max-w-[84px] ${compact ? "h-24" : "h-[clamp(9rem,27dvh,16rem)] md:h-[clamp(7rem,23dvh,16rem)]"}`}>
                <span
                  aria-hidden
                  className={`absolute inset-x-0 min-h-0.5 rounded-md ${name.toUpperCase() === "PPO" ? "bg-ink/85" : "hatch"}`}
                  style={{ top: `${value >= 0 ? zero - 100 * value / range : zero}%`, height: `${100 * Math.abs(value) / range}%` }}
                />
              </div>
              <div className="flex h-14 flex-col items-center justify-center">
                <span className="tabular text-base font-medium">{(value * 100).toFixed(1)}%</span>
                <span className="text-xs text-ink-2">{name}</span>
              </div>
            </div>
          ))}
        </div>
      </div>
      <p className="text-xs text-ink-3">누적 수익 · 같은 기간·비용 기준</p>
    </Card>
  );
}

/** 왜 이렇게 제안했나요: SHAP 기여도 상위 */
export function SignalsCard({ signals, output, tag, limit }: { signals: Signal[] | null; output: string | null; tag?: ReactNode; limit?: number }) {
  if (!signals?.length) {
    return (
      <Card title="왜 이렇게 제안했나요" tag={tag}>
        <Pending text="SHAP 설명이 연결되면 비중을 움직인 신호를 보여드려요." />
      </Card>
    );
  }
  const top = Math.max(...signals.map((s) => Math.abs(s.value)));
  return (
    <Card title="왜 이렇게 제안했나요" tag={tag}>
      <ul className="space-y-3">
        {(limit ? signals.slice(0, limit) : signals).map((s) => (
          <li key={s.feature}>
            <div className="flex justify-between gap-3 text-[12px] text-ink-2">
              <span>{featureLabel(s.feature, displayName)}</span>
              <span className="tabular">
                {s.signed ? (s.value > 0 ? "▲ " : "▼ ") : ""}
                {Math.abs(s.value).toFixed(3)}
              </span>
            </div>
            <div className="mt-1 h-1.5 rounded-sm bg-tint/5">
              <div
                className={`h-full rounded-sm ${!s.signed || s.value > 0 ? "bg-ink" : "hatch"}`}
                style={{ width: `${(Math.abs(s.value) / top) * 100}%` }}
              />
            </div>
          </li>
        ))}
      </ul>
      <p className="mt-3 text-[11px] text-ink-4">
        SHAP {signals[0].signed ? "기여도(▲ 비중을 늘림, ▼ 줄임)" : "평균 영향도"}
        {output ? ` · ${displayName(output)} 기준` : ""}
      </p>
    </Card>
  );
}

/** 위험 지표: VaR·CVaR 게이지와 Safe-Guard */
export function RiskCard({ risk, tag }: { risk: Risk | null; tag?: ReactNode }) {
  if (!risk) {
    return (
      <Card title="위험 지표" tag={tag}>
        <Pending text="위험 지표가 연결되면 VaR·CVaR와 한도를 보여드려요." />
      </Card>
    );
  }
  const gauges: [string, number | null, number | null][] = [
    ["VaR 95%", risk.var95, risk.varLimit],
    ["CVaR 95%", risk.cvar95, risk.cvarLimit],
  ];
  return (
    <Card title="위험 지표" tag={tag}>
      <div className="space-y-4">
        {gauges.map(([label, value, limit]) => (
          <div key={label}>
            <div className="flex justify-between text-[12px] text-ink-2">
              <span>{label}</span>
              <span className="tabular">
                {value !== null ? percent(value) : "–"} / 한도 {limit !== null ? percent(limit) : "–"}
              </span>
            </div>
            {value !== null && limit ? (
              <div className="mt-1.5 h-1.5 rounded-sm bg-tint/5">
                <div
                  className={`h-full rounded-sm ${value > limit ? "hatch" : "bg-ink"}`}
                  style={{ width: `${Math.min(value / limit, 1) * 100}%` }}
                />
              </div>
            ) : null}
          </div>
        ))}
      </div>
      <p className="mt-4 text-[12px] text-ink-2">
        낙폭 한도 {risk.mddLimit !== null ? percent(risk.mddLimit, 0) : "–"} · 낙폭 경보 {risk.events}회
      </p>
      {risk.tags.length > 0 && (
        <ul className="mt-3 space-y-1 text-[12px] text-ink-3">
          {risk.tags.slice(0, 3).map((t, i) => (
            <li key={i}>
              {displayName(t.asset)} · {t.kind === "sharp_move" ? "급변동" : t.kind}
              {t.severity !== null ? ` · 강도 ${t.severity.toFixed(2)}` : ""}
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}
