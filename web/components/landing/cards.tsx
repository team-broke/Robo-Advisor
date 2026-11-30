"use client";

import { motion, useReducedMotion } from "motion/react";

import { CountUp, EASE, Sparkline } from "@/components/motion/primitives";
import {
  CLASSES,
  CONTRIBUTIONS,
  CURRENT,
  CURRENT_CASH,
  DEMO_AS_OF,
  PROPOSED,
  PROPOSED_CASH,
  STRATEGIES,
  byClass,
  changes,
  pct,
  shortDate,
} from "@/lib/demo";
import { pp } from "@/lib/advisor";

const current = byClass(CURRENT, CURRENT_CASH);
const proposed = byClass(PROPOSED, PROPOSED_CASH);
const moves = changes();
const largest = moves[0];
const ppo = STRATEGIES[0].curve;

function Card({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return <div className={`glass rounded-2xl p-5 ${className}`}>{children}</div>;
}

function DemoTag() {
  return (
    <span className="rounded border border-line-strong px-1.5 py-0.5 text-[10px] tracking-wider text-ink-3">데모</span>
  );
}

/** 타임라인 + 제안 비중. 영상의 TARGET ALLOCATION 카드에 해당. */
export function AllocationCard({ delay = 0 }: { delay?: number }) {
  return (
    <Card>
      <ol className="relative space-y-4 border-l border-dashed border-line-strong pl-5">
        <li className="relative">
          <Dot active />
          <div className="flex items-center justify-between">
            <p className="label">제안 비중</p>
            <DemoTag />
          </div>
          <div className="mt-3 flex items-end gap-3">
            <div>
              <CountUp value={proposed["주식"]} format={(v) => pct(v)} delay={delay} className="text-3xl font-light" />
              <p className="mt-1 text-xs text-ink-2">주식</p>
            </div>
            <span className="pb-6 text-2xl font-extralight text-ink-4">/</span>
            <div>
              <CountUp
                value={proposed["채권"]}
                format={(v) => pct(v)}
                delay={delay + 0.1}
                className="text-3xl font-light"
              />
              <p className="mt-1 text-xs text-ink-2">채권</p>
            </div>
          </div>
          <p className="mt-4 inline-block rounded bg-white/10 px-2 py-1 text-[11px] tracking-wide text-ink">조정 제안</p>
          <p className="mt-1.5 text-xs text-ink-3">
            {largest.asset} 비중 {pp(largest.change)}
          </p>
        </li>
        <li className="relative text-xs text-ink-2">
          <Dot active />
          기준일 {shortDate(DEMO_AS_OF)}
        </li>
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
      className={`absolute -left-[25px] top-1 grid size-[9px] place-items-center rounded-full border ${
        active ? "border-ink-2 bg-bg" : "border-ink-4 bg-bg"
      }`}
    >
      {active && <span className="size-[3px] rounded-full bg-ink" />}
    </span>
  );
}

/** 누적 수익 스파크라인. 영상의 가족 신탁 카드 자리. */
export function TrendCard({ delay = 0 }: { delay?: number }) {
  const last = ppo[ppo.length - 1];
  return (
    <Card>
      <div className="flex items-center justify-between">
        <p className="label">PPO 백테스트 누적 수익</p>
        <DemoTag />
      </div>
      <p className="mt-3 flex items-baseline gap-2">
        <CountUp value={last} format={(v) => `${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)}%`} delay={delay} className="text-3xl font-light" />
        <span className="text-xs text-ink-2">최근 250 거래일</span>
      </p>
      <Sparkline values={ppo} className="mt-4 h-16 w-full" delay={delay} />
    </Card>
  );
}

/** 자산군별 현재(빗금) → 제안(흰색) 막대. */
export function CompareCard() {
  const reduce = useReducedMotion();
  return (
    <Card>
      <div className="flex items-center justify-between">
        <p className="label">현재 → 제안</p>
        <DemoTag />
      </div>
      <div className="mt-4 grid grid-cols-4 gap-3">
        {CLASSES.map((name) => (
          <div key={name}>
            <p className="tabular text-xl font-light">{pct(proposed[name])}</p>
            <p className="text-[11px] text-ink-3">{name}</p>
          </div>
        ))}
      </div>
      <div className="mt-5 space-y-2.5" role="list" aria-label="자산군별 현재와 제안 비중">
        {CLASSES.map((name, i) => (
          <div key={name} role="listitem" className="grid grid-cols-[34px_1fr] items-center gap-2">
            <span className="text-[11px] text-ink-3">{name}</span>
            <div className="space-y-1">
              <motion.div
                className="hatch h-2 rounded-sm"
                style={{ width: `${current[name] * 160}%`, transformOrigin: "left" }}
                initial={reduce ? false : { scaleX: 0 }}
                whileInView={{ scaleX: 1 }}
                viewport={{ once: true }}
                transition={{ duration: 0.8, delay: i * 0.08, ease: EASE }}
                aria-label={`${name} 현재 ${pct(current[name])}`}
              />
              <motion.div
                className="h-2 rounded-sm bg-ink"
                style={{ width: `${proposed[name] * 160}%`, transformOrigin: "left" }}
                initial={reduce ? false : { scaleX: 0 }}
                whileInView={{ scaleX: 1 }}
                viewport={{ once: true }}
                transition={{ duration: 0.8, delay: 0.3 + i * 0.08, ease: EASE }}
                aria-label={`${name} 제안 ${pct(proposed[name])}`}
              />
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

/** 이번 점검 요약. */
export function DigestCard() {
  return (
    <Card>
      <div className="flex items-center justify-between">
        <p className="label">이번 점검 요약</p>
        <DemoTag />
      </div>
      <p className="mt-4 inline-block rounded bg-white/10 px-2 py-1 text-[11px] tracking-wide">조정 제안</p>
      <p className="mt-1.5 text-xs text-ink-3">3%p 이상 바뀌는 자산 {moves.filter((m) => Math.abs(m.change) >= 0.03).length}개</p>
      <ul className="mt-5 space-y-1.5 text-[13px] text-ink-2">
        {moves.slice(0, 3).map((m) => (
          <li key={m.asset} className="flex justify-between">
            <span>{m.asset}</span>
            <span className="tabular">{pp(m.change)}</span>
          </li>
        ))}
      </ul>
    </Card>
  );
}

/** 전략별 누적 수익 막대. */
export function StrategyCard() {
  const reduce = useReducedMotion();
  const finals = STRATEGIES.map((s) => ({ name: s.name, value: s.curve[s.curve.length - 1] }));
  const top = Math.max(...finals.map((f) => Math.abs(f.value)), 0.01);
  return (
    <Card>
      <div className="flex items-center justify-between">
        <p className="label">전략 비교</p>
        <DemoTag />
      </div>
      <div className="mt-4 flex h-36 items-end justify-between gap-3">
        {finals.map((f, i) => (
          <div key={f.name} className="flex flex-1 flex-col items-center gap-2">
            <span className="tabular text-sm">{(f.value * 100).toFixed(0)}%</span>
            <motion.div
              className={`w-full rounded-xl ${i === 0 ? "bg-ink/85" : "hatch"}`}
              style={{ height: `${(Math.abs(f.value) / top) * 88}px`, transformOrigin: "bottom" }}
              initial={reduce ? false : { scaleY: 0 }}
              whileInView={{ scaleY: 1 }}
              viewport={{ once: true }}
              transition={{ duration: 0.8, delay: i * 0.08, ease: EASE }}
            />
            <span className="text-[11px] text-ink-3">{f.name}</span>
          </div>
        ))}
      </div>
    </Card>
  );
}

/** SHAP 기여도 상위. */
export function ContributionCard() {
  const top = Math.max(...CONTRIBUTIONS.map((c) => Math.abs(c.value)));
  return (
    <Card>
      <div className="flex items-center justify-between">
        <p className="label">왜 이렇게 제안했나요</p>
        <DemoTag />
      </div>
      <ul className="mt-4 space-y-3">
        {CONTRIBUTIONS.map((c) => (
          <li key={c.feature}>
            <div className="flex justify-between text-[12px] text-ink-2">
              <span>{c.feature}</span>
              <span className="tabular">
                {c.value > 0 ? "▲" : "▼"} {Math.abs(c.value).toFixed(3)}
              </span>
            </div>
            <div className="mt-1 h-1.5 rounded-sm bg-white/5">
              <div
                className={`h-full rounded-sm ${c.value > 0 ? "bg-ink" : "hatch"}`}
                style={{ width: `${(Math.abs(c.value) / top) * 100}%` }}
              />
            </div>
          </li>
        ))}
      </ul>
      <p className="mt-3 text-[11px] text-ink-4">SHAP 기여도 · SPY 제안 비중 기준</p>
    </Card>
  );
}
