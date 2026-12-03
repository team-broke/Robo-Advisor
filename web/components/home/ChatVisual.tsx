import { Sparkline } from "@/components/motion/primitives";
import { percent } from "@/lib/advisor";
import type { ChatVisual as Visual } from "@/lib/chat-visual";

export function ChatVisual({ chart }: { chart: Visual }) {
  return (
    <figure aria-label={chart.title} className="max-w-md rounded-xl border border-line bg-tint/[0.025] p-3.5 sm:p-4">
      <figcaption className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-1">
        <span className="text-sm font-medium text-ink">{chart.title}</span>
        <span className="text-xs text-ink-3">{chart.caption}</span>
      </figcaption>
      {chart.kind === "trend" ? (
        <div className="mt-2.5">
          <p className="mb-1 text-lg font-medium tabular-nums text-ink">{chart.result > 0 ? "+" : ""}{percent(chart.result)}</p>
          <Sparkline stretch className="block h-20 w-full" values={chart.values} />
        </div>
      ) : <Bars chart={chart} />}
    </figure>
  );
}

function Bars({ chart }: { chart: Extract<Visual, { kind: "bars" }> }) {
  const max = Math.max(0.01, ...chart.rows.flatMap(({ value, comparison }) => [value, comparison ?? 0]));
  return (
    <>
      {chart.compare && <p className="mt-2 text-xs text-ink-2">현재 비중 · 엔진 제안 순서</p>}
      <dl className="mt-2.5 space-y-2">
        {chart.rows.map(({ label, value, comparison }) => (
          <div key={label} className="grid grid-cols-[minmax(4.25rem,0.95fr)_minmax(0,1.3fr)_auto] items-center gap-2 text-xs">
            <dt className="min-w-0 break-words text-ink-2">{label}</dt>
            <dd aria-hidden className="space-y-1">
              <div className="h-1.5 rounded-full bg-tint/[0.07]">
                <span className="block h-full rounded-full bg-ink/75" style={{ width: `${value / max * 100}%` }} />
              </div>
              {comparison !== undefined && <div className="h-1.5 rounded-full bg-tint/[0.07]">
                <span className="hatch block h-full rounded-full" style={{ width: `${comparison / max * 100}%` }} />
              </div>}
            </dd>
            <dd className="text-right tabular-nums text-ink">{percent(value)}{comparison !== undefined && ` → ${percent(comparison)}`}</dd>
          </div>
        ))}
      </dl>
    </>
  );
}
