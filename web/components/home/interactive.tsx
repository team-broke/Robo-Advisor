"use client";

import { AnimatePresence, motion } from "motion/react";
import { KeyboardEvent, useMemo, useState } from "react";

import { EASE } from "@/components/motion/primitives";
import { type Answers, CASH, type Row, type Weights, displayName, percent, pp, reasons, tradeoffs } from "@/lib/advisor";
import { type Anova, type AssetClass, CLASSES, type Point, type Signal, type StrategyRow, assetClass, classTotals, featureLabel, anovaTestLabel } from "@/lib/dashboard";

// ---------------------------------------------------------------- 공통

export function Segmented<T extends string>({
  options,
  value,
  onChange,
  label,
}: {
  options: readonly (readonly [T, string])[];
  value: T;
  onChange: (value: T) => void;
  label: string;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-lg border border-line p-0.5 text-[12px]">
      {options.map(([key, text]) => (
        <button
          key={key}
          type="button"
          role="radio"
          aria-checked={value === key}
          onClick={() => onChange(key)}
          className={`relative rounded-md px-3 py-1.5 transition-colors ${value === key ? "text-bg" : "text-ink-2 hover:text-ink"}`}
        >
          {value === key && (
            <motion.span layoutId={`seg-${label}`} className="absolute inset-0 rounded-md bg-ink" transition={{ duration: 0.25, ease: EASE }} />
          )}
          <span className="relative">{text}</span>
        </button>
      ))}
    </div>
  );
}

const SHADE: Record<AssetClass, string> = { 주식: "var(--series-1)", 채권: "var(--series-2)", 대체: "var(--series-3)", 현금: "var(--series-4)" };

// ---------------------------------------------------------------- 도넛 + 자산 표

/** 자산군 조각에 마우스를 올리면 강조하고, 누르면 그 자산군의 자산만 표에 남긴다. */
export function WeightsExplorer({
  weights,
  compareTo,
  centerLabel,
  centerSub,
}: {
  weights: Weights;
  compareTo?: Weights | null;
  centerLabel: string;
  centerSub?: string;
}) {
  const [hover, setHover] = useState<AssetClass | null>(null);
  const [selected, setSelected] = useState<AssetClass | null>(null);
  const totals = classTotals(weights);
  const other = compareTo ? classTotals(compareTo) : null;
  const focus = hover ?? selected;
  const r = 15.9155;
  let offset = 25;
  const toggle = (c: AssetClass) => setSelected((s) => (s === c ? null : c));
  const rows = Object.entries(weights)
    .filter(([asset]) => !selected || assetClass(asset) === selected)
    .sort((a, b) => b[1] - a[1]);

  return (
    <div className="grid gap-8 lg:grid-cols-[auto_1fr]">
      <div className="flex flex-col items-center gap-6">
        <div className="relative size-56">
          <svg viewBox="0 0 42 42" className="size-full" role="img" aria-label="자산군 비중 도넛 차트">
            <circle cx="21" cy="21" r={r} fill="none" stroke="color-mix(in srgb, var(--tint) 6%, transparent)" strokeWidth="4.2" />
            {CLASSES.map((name) => {
              const value = Math.max(totals[name], 0) * 100;
              if (value <= 0) return null;
              const len = Math.max(value - 0.6, 0.1);
              const seg = (
                <circle
                  key={name}
                  cx="21"
                  cy="21"
                  r={r}
                  fill="none"
                  stroke={SHADE[name]}
                  strokeWidth={focus === name ? 5.6 : 4.2}
                  strokeDasharray={`${len} ${100 - len}`}
                  strokeDashoffset={offset}
                  opacity={focus && focus !== name ? 0.3 : 1}
                  className="cursor-pointer transition-all duration-200"
                  onPointerEnter={() => setHover(name)}
                  onPointerLeave={() => setHover(null)}
                  onClick={() => toggle(name)}
                >
                  <title>{`${name} ${percent(totals[name])}`}</title>
                </circle>
              );
              offset -= value;
              return seg;
            })}
          </svg>
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center">
            <div className="tabular text-[20px] font-light">{focus ? percent(totals[focus]) : centerLabel}</div>
            <div className="mt-0.5 text-[11px] text-ink-3">{focus ?? centerSub}</div>
          </div>
        </div>
        <ul className="w-60 space-y-1 text-[13px]">
          {CLASSES.map((name) => (
            <li key={name}>
              <button
                type="button"
                aria-pressed={selected === name}
                onPointerEnter={() => setHover(name)}
                onPointerLeave={() => setHover(null)}
                onClick={() => toggle(name)}
                className={`flex w-full items-center justify-between gap-3 rounded-md px-2 py-1.5 transition-colors ${
                  selected === name ? "bg-tint/[0.08]" : "hover:bg-tint/[0.04]"
                }`}
              >
                <span className="flex items-center gap-2 text-ink-2">
                  <span
                    className={`inline-block size-2.5 rounded-sm ${name === "현금" ? "hatch" : ""}`}
                    style={name === "현금" ? undefined : { background: SHADE[name] }}
                  />
                  {name}
                </span>
                <span className="tabular">
                  {percent(totals[name])}
                  {other && <span className="ml-2 text-[11px] text-ink-3">{pp(other[name] - totals[name])}</span>}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </div>
      <div>
        <div className="mb-3 flex items-center justify-between gap-3 text-[12px] text-ink-3">
          <span>{selected ? `${selected} 자산 ${rows.length}개` : `전체 자산 ${rows.length}개`}</span>
          {selected && (
            <button type="button" onClick={() => setSelected(null)} className="text-ink-2 hover:text-ink">
              전체 보기
            </button>
          )}
        </div>
        <table className="w-full text-[13px]">
          <tbody className="tabular">
            <AnimatePresence initial={false}>
              {rows.map(([asset, w]) => (
                <motion.tr
                  key={asset}
                  layout
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className={`border-t border-line ${hover && assetClass(asset) === hover ? "bg-tint/[0.05]" : ""}`}
                >
                  <td className="py-2.5 pr-3">
                    {displayName(asset)}
                    {asset !== CASH && <span className="ml-1.5 text-[11px] text-ink-4">{asset}</span>}
                  </td>
                  <td className="w-1/3 py-2.5">
                    <div className="h-1.5 rounded-sm bg-tint/5">
                      <div className="h-full rounded-sm bg-ink/80" style={{ width: `${Math.min(w * 100 * 2, 100)}%` }} />
                    </div>
                  </td>
                  <td className="py-2.5 pl-3 text-right">{percent(w)}</td>
                  {compareTo && (
                    <td className="py-2.5 pl-3 text-right text-[12px] text-ink-3">{pp((compareTo[asset] ?? 0) - w)}</td>
                  )}
                </motion.tr>
              ))}
            </AnimatePresence>
          </tbody>
        </table>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- 누적 수익

const RANGES = [
  ["1m", "1개월"],
  ["3m", "3개월"],
  ["6m", "6개월"],
  ["all", "전체"],
] as const;
const RANGE_DAYS: Record<string, number> = { "1m": 21, "3m": 63, "6m": 126 };

function curveStats(values: number[]) {
  const base = 1 + values[0];
  const rel = values.map((v) => (1 + v) / base - 1);
  let peak = -Infinity;
  let mdd = 0;
  const drawdown = rel.map((v) => {
    peak = Math.max(peak, 1 + v);
    const dd = 1 - (1 + v) / peak;
    mdd = Math.max(mdd, dd);
    return -dd;
  });
  const daily = rel.slice(1).map((v, i) => (1 + v) / (1 + rel[i]) - 1);
  const mean = daily.reduce((a, b) => a + b, 0) / Math.max(daily.length, 1);
  const vol = Math.sqrt(daily.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(daily.length, 1)) * Math.sqrt(252);
  return { rel, drawdown, total: rel[rel.length - 1], mdd, vol };
}

/** 기간을 고르면 그 기간 기준으로 다시 계산한다. 마우스·키보드(←→)로 날짜별 값을 본다. */
export function TrendExplorer({ points }: { points: Point[] }) {
  const [range, setRange] = useState<(typeof RANGES)[number][0]>("all");
  const [showDrawdown, setShowDrawdown] = useState(false);
  const [hover, setHover] = useState<number | null>(null);
  const slice = useMemo(
    () => (range === "all" ? points : points.slice(-Math.min(RANGE_DAYS[range] + 1, points.length))),
    [points, range],
  );
  const stats = useMemo(() => curveStats(slice.map((p) => p.value)), [slice]);
  const w = 800;
  const h = 240;
  const min = Math.min(...stats.rel, 0);
  const max = Math.max(...stats.rel, 0);
  const x = (i: number) => (i / (slice.length - 1)) * w;
  const y = (v: number) => h - 10 - ((v - min) / (max - min || 1)) * (h - 20);
  const d = stats.rel.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const ddMin = Math.min(...stats.drawdown, -0.0001);
  const dy = (v: number) => (v / ddMin) * 70;
  const dd = stats.drawdown.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${dy(v).toFixed(1)}`).join(" ");
  const i = hover ?? slice.length - 1;

  function onKey(e: KeyboardEvent) {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      const step = e.shiftKey ? 10 : 1;
      setHover((h0) => Math.min(Math.max((h0 ?? slice.length - 1) + (e.key === "ArrowLeft" ? -step : step), 0), slice.length - 1));
    }
  }

  return (
    <div>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Segmented options={RANGES} value={range} onChange={(v) => { setRange(v); setHover(null); }} label="기간" />
        <label className="flex cursor-pointer items-center gap-2 text-[12px] text-ink-2">
          <input type="checkbox" checked={showDrawdown} onChange={(e) => setShowDrawdown(e.target.checked)} className="size-3.5 accent-white" />
          낙폭 함께 보기
        </label>
      </div>
      <div className="mt-5 grid gap-3 sm:grid-cols-3">
        {[
          ["기간 수익", `${stats.total >= 0 ? "+" : ""}${percent(stats.total)}`],
          ["최대 낙폭", percent(stats.mdd)],
          ["연환산 변동성", percent(stats.vol)],
        ].map(([label, value]) => (
          <div key={label} className="rounded-xl border border-line p-4">
            <p className="text-[11px] text-ink-3">{label}</p>
            <motion.p key={`${range}-${label}`} initial={{ opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }} className="tabular mt-1.5 text-[22px] font-light">
              {value}
            </motion.p>
          </div>
        ))}
      </div>
      <div
        className="relative mt-6 outline-none"
        tabIndex={0}
        role="group"
        aria-label="누적 수익 곡선. 좌우 화살표로 날짜 이동"
        onKeyDown={onKey}
      >
        <svg
          viewBox={`0 0 ${w} ${h}`}
          preserveAspectRatio="none"
          className="block h-[clamp(11rem,40dvh,28rem)] w-full touch-pan-y"
          role="img"
          aria-label="누적 수익 곡선"
          onPointerMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            setHover(Math.min(Math.max(Math.round(((e.clientX - box.left) / box.width) * (slice.length - 1)), 0), slice.length - 1));
          }}
          onPointerLeave={() => setHover(null)}
        >
          <line x1="0" x2={w} y1={y(0)} y2={y(0)} stroke="color-mix(in srgb, var(--tint) 14%, transparent)" strokeDasharray="4 4" vectorEffect="non-scaling-stroke" />
          <motion.path key={`a-${range}`} d={`${d} L${w},${h} L0,${h} Z`} fill="color-mix(in srgb, var(--tint) 6%, transparent)" initial={{ opacity: 0 }} animate={{ opacity: 1 }} />
          <path d={d} fill="none" stroke="var(--ink)" strokeWidth="1.8" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
          <line x1={x(i)} x2={x(i)} y1="0" y2={h} stroke="color-mix(in srgb, var(--tint) 25%, transparent)" vectorEffect="non-scaling-stroke" />
        </svg>
        <span
          aria-hidden
          className="pointer-events-none absolute size-2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-ink"
          style={{ left: `${x(i) / w * 100}%`, top: `${y(stats.rel[i]) / h * 100}%` }}
        />
        <div
          className="pointer-events-none absolute top-1 rounded-md border border-line-strong bg-surface-solid px-2.5 py-1.5 text-[12px] shadow-lg"
          style={{ left: `clamp(0px, calc(${(i / (slice.length - 1)) * 100}% - 60px), calc(100% - 120px))` }}
        >
          <p className="text-ink-3">{slice[i].timestamp.slice(0, 10)}</p>
          <p className="tabular font-medium">
            {stats.rel[i] >= 0 ? "+" : ""}
            {percent(stats.rel[i])}
          </p>
        </div>
      </div>
      <AnimatePresence>
        {showDrawdown && (
          <motion.div initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: "auto" }} exit={{ opacity: 0, height: 0 }} className="overflow-hidden">
            <p className="mt-4 text-[11px] text-ink-3">고점 대비 낙폭 · {percent(stats.drawdown[i])}</p>
            <svg viewBox={`0 0 ${w} 72`} preserveAspectRatio="none" className="mt-1 h-16 w-full">
              <path d={`${dd} L${w},0 L0,0 Z`} fill="color-mix(in srgb, var(--tint) 10%, transparent)" />
              <path d={dd} fill="none" stroke="var(--ink-2)" strokeWidth="1.2" vectorEffect="non-scaling-stroke" />
              <line x1={x(i)} x2={x(i)} y1="0" y2="72" stroke="color-mix(in srgb, var(--tint) 25%, transparent)" vectorEffect="non-scaling-stroke" />
            </svg>
          </motion.div>
        )}
      </AnimatePresence>
      <div className="mt-1 flex justify-between text-[11px] text-ink-4">
        <span>{slice[0].timestamp.slice(0, 10)}</span>
        <span>선택한 기간 시작 = 0%</span>
        <span>{slice[slice.length - 1].timestamp.slice(0, 10)}</span>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- 조정안 변화

const DIRECTIONS = [
  ["all", "전체"],
  ["up", "늘리기"],
  ["down", "줄이기"],
] as const;

/** 막대에 마우스를 올리면 현재→제안을, 누르면 표의 같은 자산을 강조한다. */
export function ChangeExplorer({
  rows,
  answers,
  onKeep,
  onClose,
}: {
  rows: Row[];
  answers: Answers;
  onKeep: () => void;
  onClose: () => void;
}) {
  const [dir, setDir] = useState<(typeof DIRECTIONS)[number][0]>("all");
  const [hover, setHover] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const moved = rows.filter((r) => Math.abs(r.change) >= 0.0005);
  const shown = moved.filter((r) => dir === "all" || (dir === "up" ? r.change > 0 : r.change < 0));
  const max = Math.max(...moved.map((r) => Math.abs(r.change)), 0.01);
  const active = hover ?? selected;

  return (
    <div>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Segmented options={DIRECTIONS} value={dir} onChange={setDir} label="변화 방향" />
        <p className="text-[12px] text-ink-3">
          {active ? (() => {
            const r = rows.find((x) => x.asset === active)!;
            return `${displayName(r.asset)} ${percent(r.current)} → ${percent(r.proposed)} (${pp(r.change)})`;
          })() : "막대를 누르면 표에서 강조돼요"}
        </p>
      </div>
      <div className="mt-5 space-y-1" role="group" aria-label="자산별 비중 변화">
        <AnimatePresence initial={false}>
          {shown.map((r) => (
            <motion.button
              key={r.asset}
              layout
              type="button"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onPointerEnter={() => setHover(r.asset)}
              onPointerLeave={() => setHover(null)}
              onFocus={() => setHover(r.asset)}
              onBlur={() => setHover(null)}
              onClick={() => setSelected((s) => (s === r.asset ? null : r.asset))}
              aria-pressed={selected === r.asset}
              className={`grid w-full grid-cols-[minmax(84px,120px)_1fr_64px] items-center gap-3 rounded-md px-1.5 py-1 text-left transition-colors ${
                active === r.asset ? "bg-tint/[0.07]" : "hover:bg-tint/[0.03]"
              }`}
            >
              <span className="truncate text-[12px] text-ink-2">{displayName(r.asset)}</span>
              <span className="relative h-3">
                <span aria-hidden className="absolute inset-y-[-3px] left-1/2 w-px bg-line-strong" />
                <motion.span
                  className={`absolute top-0 h-3 rounded-sm ${r.change > 0 ? "left-1/2 bg-ink" : "right-1/2 hatch"}`}
                  style={{ width: `${(Math.abs(r.change) / max) * 50}%`, transformOrigin: r.change > 0 ? "left" : "right" }}
                  initial={{ scaleX: 0 }}
                  animate={{ scaleX: 1 }}
                  transition={{ duration: 0.5, ease: EASE }}
                />
              </span>
              <span className="tabular text-right text-[12px]">{pp(r.change)}</span>
            </motion.button>
          ))}
        </AnimatePresence>
      </div>
      <div className="mt-7 grid gap-6 sm:grid-cols-2">
        {[
          ["왜 바꾸나요", reasons(rows).filter((l) => !l.includes("'왜 이렇게 제안했나요?'"))],
          ["바꾸면 감수할 점", tradeoffs(rows, answers)],
        ].map(([title, lines]) => (
          <div key={title as string}>
            <p className="text-[14px] font-medium">{title as string}</p>
            <ul className="mt-3 space-y-2 text-[13px] leading-relaxed text-ink-2">
              {(lines as string[]).map((line) => (
                <li key={line} className="flex gap-2">
                  <span aria-hidden className="mt-[9px] size-1 shrink-0 rounded-full bg-ink-3" />
                  {line}
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
      <table className="mt-7 w-full text-[13px]">
        <thead>
          <tr className="text-left text-[11px] text-ink-3">
            <th className="pb-2 font-normal">자산</th>
            <th className="pb-2 text-right font-normal">현재</th>
            <th className="pb-2 text-right font-normal">제안</th>
            <th className="pb-2 text-right font-normal">변화</th>
          </tr>
        </thead>
        <tbody className="tabular">
          {rows.map((r) => (
            <tr
              key={r.asset}
              onPointerEnter={() => setHover(r.asset)}
              onPointerLeave={() => setHover(null)}
              className={`border-t border-line transition-colors ${active === r.asset ? "bg-tint/[0.07]" : ""}`}
            >
              <td className="py-2.5 pr-3">
                {displayName(r.asset)}
                {r.asset !== CASH && <span className="ml-1.5 text-[11px] text-ink-4">{r.asset}</span>}
              </td>
              <td className="py-2.5 text-right">{percent(r.current)}</td>
              <td className="py-2.5 text-right">{percent(r.proposed)}</td>
              <td className={`py-2.5 text-right ${Math.abs(r.change) < 0.0005 ? "text-ink-4" : ""}`}>{pp(r.change)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-6 text-[12px] leading-relaxed text-ink-3">
        비중은 시장 데이터로 계산한 엔진 결과예요. 가이드 답변은 비중 계산에 반영되지 않고, 감수할 점을 설명하는 데만
        쓰였어요. 이 화면은 매매를 실행하지 않아요.
      </p>
      <div className="mt-5 flex flex-wrap gap-3">
        <button type="button" onClick={onKeep} className="rounded-md border border-line-strong px-4 py-2.5 text-[13px] hover:bg-tint/5">
          지금 비중 유지하기
        </button>
        <button type="button" onClick={onClose} className="px-2 py-2.5 text-[13px] text-ink-2 hover:text-ink">
          닫기
        </button>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- 전략 비교

const METRICS = [
  ["cumulative", "누적 수익"],
  ["sharpe", "샤프"],
  ["mdd", "최대 낙폭"],
] as const;

/** 지표를 바꾸면 막대가 다시 그려지고, 막대·행에 마우스를 올리면 함께 강조된다. */
export function StrategyExplorer({ strategies }: { strategies: StrategyRow[] }) {
  const [metric, setMetric] = useState<(typeof METRICS)[number][0]>("cumulative");
  const [hover, setHover] = useState<string | null>(null);
  const values = strategies.map((s) => s[metric]);
  const top = Math.max(...values.map((v) => Math.abs(v ?? 0)), 0.0001);
  const fmt = (v: number | null) => (v === null ? "–" : metric === "sharpe" ? v.toFixed(2) : percent(v));
  const best = metric === "mdd" ? Math.min(...values.map((v) => v ?? Infinity)) : Math.max(...values.map((v) => v ?? -Infinity));

  return (
    <div>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Segmented options={METRICS} value={metric} onChange={setMetric} label="비교 지표" />
        <p className="text-[12px] text-ink-3">{metric === "mdd" ? "낮을수록 좋아요" : "높을수록 좋아요"}</p>
      </div>
      <div className="mt-6 flex h-52 items-end justify-around gap-4">
        {strategies.map((s) => {
          const v = s[metric];
          return (
            <button
              key={s.name}
              type="button"
              onPointerEnter={() => setHover(s.name)}
              onPointerLeave={() => setHover(null)}
              onFocus={() => setHover(s.name)}
              onBlur={() => setHover(null)}
              className="flex h-full flex-1 flex-col items-center justify-end gap-2"
              aria-label={`${s.name} ${METRICS.find((m) => m[0] === metric)![1]} ${fmt(v)}`}
            >
              <span className={`tabular text-sm ${hover === s.name ? "text-ink" : "text-ink-2"}`}>{fmt(v)}</span>
              <motion.span
                key={`${metric}-${s.name}`}
                className={`w-full max-w-24 rounded-xl ${v === best ? "bg-ink/85" : "hatch"} ${hover && hover !== s.name ? "opacity-40" : ""}`}
                style={{ height: `${(Math.abs(v ?? 0) / top) * 150}px`, transformOrigin: "bottom" }}
                initial={{ scaleY: 0 }}
                animate={{ scaleY: 1 }}
                transition={{ duration: 0.5, ease: EASE }}
              />
              <span className="text-[12px] text-ink-3">{s.name}</span>
            </button>
          );
        })}
      </div>
      <table className="mt-7 w-full text-[13px]">
        <thead>
          <tr className="text-left text-[11px] text-ink-3">
            <th className="pb-2 font-normal">전략</th>
            {METRICS.map(([key, label]) => (
              <th key={key} className={`pb-2 text-right font-normal ${metric === key ? "text-ink" : ""}`}>
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="tabular">
          {strategies.map((s) => (
            <tr
              key={s.name}
              onPointerEnter={() => setHover(s.name)}
              onPointerLeave={() => setHover(null)}
              className={`border-t border-line ${hover === s.name ? "bg-tint/[0.06]" : ""}`}
            >
              <td className="py-2.5">{s.name}</td>
              <td className="py-2.5 text-right">{s.cumulative !== null ? percent(s.cumulative) : "–"}</td>
              <td className="py-2.5 text-right">{s.sharpe !== null ? s.sharpe.toFixed(2) : "–"}</td>
              <td className="py-2.5 text-right">{s.mdd !== null ? percent(s.mdd) : "–"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ---------------------------------------------------------------- SHAP

const SIGNAL_FILTERS = [
  ["all", "전체"],
  ["up", "▲ 늘림"],
  ["down", "▼ 줄임"],
] as const;

export function SignalExplorer({ signals, output }: { signals: Signal[]; output: string | null }) {
  const signed = signals.some((s) => s.signed);
  const [filter, setFilter] = useState<(typeof SIGNAL_FILTERS)[number][0]>("all");
  const [hover, setHover] = useState<string | null>(null);
  const shown = signals.filter((s) => filter === "all" || (filter === "up" ? s.value > 0 : s.value < 0));
  const top = Math.max(...signals.map((s) => Math.abs(s.value)));
  const total = signals.reduce((a, s) => a + Math.abs(s.value), 0);

  return (
    <div>
      {signed && <Segmented options={SIGNAL_FILTERS} value={filter} onChange={setFilter} label="기여 방향" />}
      <ul className="mt-5 space-y-2">
        <AnimatePresence initial={false}>
          {shown.map((s) => (
            <motion.li
              key={s.feature}
              layout
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onPointerEnter={() => setHover(s.feature)}
              onPointerLeave={() => setHover(null)}
              className={`rounded-md px-2 py-2 transition-colors ${hover === s.feature ? "bg-tint/[0.06]" : ""}`}
            >
              <div className="flex justify-between gap-3 text-[14px]">
                <span>{featureLabel(s.feature, displayName)}</span>
                <span className="tabular text-ink-2">
                  {s.signed ? (s.value > 0 ? "▲ " : "▼ ") : ""}
                  {Math.abs(s.value).toFixed(3)}
                </span>
              </div>
              <div className="mt-1.5 h-2 rounded-sm bg-tint/5">
                <motion.div
                  className={`h-full rounded-sm ${!s.signed || s.value > 0 ? "bg-ink" : "hatch"}`}
                  initial={{ width: 0 }}
                  animate={{ width: `${(Math.abs(s.value) / top) * 100}%` }}
                  transition={{ duration: 0.5, ease: EASE }}
                />
              </div>
              {hover === s.feature && (
                <p className="mt-1.5 text-[12px] text-ink-3">
                  상위 신호 합에서 차지하는 비율 {percent(Math.abs(s.value) / total, 0)} ·{" "}
                  {s.signed
                    ? s.value > 0
                      ? `${output ? displayName(output) : "이 자산"} 비중을 늘리는 쪽으로 작용했어요`
                      : `${output ? displayName(output) : "이 자산"} 비중을 줄이는 쪽으로 작용했어요`
                    : "평균적인 영향의 크기예요"}
                </p>
              )}
            </motion.li>
          ))}
        </AnimatePresence>
      </ul>
    </div>
  );
}

// ---------------------------------------------------------------- ANOVA

export function AnovaExplorer({ anova }: { anova: Anova }) {
  const [hover, setHover] = useState<string | null>(null);
  const topEta = Math.max(...anova.rows.map((r) => r.eta ?? 0), 0.01);
  return (
    <ul className="space-y-3">
      {anova.rows.map((r) => {
        const significant = r.p !== null && r.p < anova.alpha;
        return (
          <li
            key={r.id}
            tabIndex={0}
            onPointerEnter={() => setHover(r.id)}
            onPointerLeave={() => setHover(null)}
            onFocus={() => setHover(r.id)}
            onBlur={() => setHover(null)}
            className={`rounded-xl border px-4 py-3 transition-colors ${hover === r.id ? "border-line-strong bg-tint/[0.04]" : "border-line"}`}
          >
            <div className="flex items-center justify-between gap-3">
              <span className="min-w-0">
                <span className="block text-[11px] text-ink-4">{anovaTestLabel(r.test, r.effect)}</span>
                <span className="text-[14px]">{r.label}</span>
              </span>
              <span className={`rounded px-1.5 py-0.5 text-[11px] ${significant ? "bg-ink text-bg" : "border border-line-strong text-ink-3"}`}>
                {significant ? "의미 있음" : "불확실"}
              </span>
            </div>
            <div className="mt-2 flex items-center gap-3">
              <span className="w-12 text-[11px] text-ink-3">η²</span>
              <div className="h-1.5 flex-1 rounded-sm bg-tint/5">
                <motion.div
                  className={`h-full rounded-sm ${significant ? "bg-ink" : "hatch"}`}
                  initial={{ width: 0 }}
                  animate={{ width: `${((r.eta ?? 0) / topEta) * 100}%` }}
                  transition={{ duration: 0.5, ease: EASE }}
                />
              </div>
              <span className="tabular w-12 text-right text-[12px]">{r.eta !== null ? r.eta.toFixed(2) : "–"}</span>
            </div>
            {hover === r.id && (
              <p className="tabular mt-2 text-[12px] text-ink-3">
                F={r.F !== null ? r.F.toFixed(2) : "–"} · p={r.p !== null ? r.p.toFixed(3) : "–"} (유의수준 {anova.alpha}) ·{" "}
                {significant
                  ? "실제 차이가 없다면 이만큼 벌어질 확률(p)이 유의수준보다 작아요"
                  : "실제 차이가 없어도 이 정도는 나올 수 있어요"}
              </p>
            )}
          </li>
        );
      })}
    </ul>
  );
}
