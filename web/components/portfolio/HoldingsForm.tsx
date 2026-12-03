"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { AnimatePresence, motion } from "motion/react";
import { FormEvent, useEffect, useMemo, useRef, useState } from "react";

import { ClassLegend, Donut } from "@/components/dashboard/cards";
import { ViewTabs } from "@/components/ViewTabs";
import { EASE } from "@/components/motion/primitives";
import { CASH, type Weights, displayName, percent } from "@/lib/advisor";
import { MAX_AMOUNT, formatWon, parseAmount, readableWon } from "@/lib/amount";
import { ASSETS, type AssetClass, CLASSES, assetClass } from "@/lib/dashboard";
import { type Holdings, holdingsApi } from "@/lib/source";

const PICKABLE = [...ASSETS, CASH];
const QUICK = ["SPY", "KODEX_200TR", "IEF", CASH];

const views = [
  { id: "edit", label: "보유 내역" },
  { id: "preview", label: "구성 미리보기" },
] as const;

type Line = { asset: string; text: string };

function initialLines(initial: Holdings | null): Line[] {
  const lines: Line[] = (initial?.positions ?? []).map((p) => ({ asset: p.asset, text: formatWon(p.amount) }));
  if (initial && initial.cash > 0) lines.push({ asset: CASH, text: formatWon(initial.cash) });
  return lines;
}

/** 가진 자산만 추가해 금액을 적는다. 비중과 자산군 구성은 바로 계산해 보여준다. 저장은 금액이다. */
export function HoldingsForm({ initial }: { initial: Holdings | null }) {
  const router = useRouter();
  const [view, setView] = useState<"edit" | "preview">("edit");
  const [lines, setLines] = useState<Line[]>(() => initialLines(initial));
  const [picking, setPicking] = useState(initial === null);
  const [status, setStatus] = useState<{ kind: "ok" | "error"; text: string } | null>(null);
  const [pending, setPending] = useState(false);
  const [saved, setSaved] = useState(() => JSON.stringify(initialLines(initial)));
  const inputs = useRef<Record<string, HTMLInputElement | null>>({});
  const [focusAsset, setFocusAsset] = useState<string | null>(null);

  // 새로 추가한 자산의 금액 칸으로 바로 커서를 옮긴다.
  useEffect(() => {
    if (focusAsset) {
      inputs.current[focusAsset]?.focus();
      setFocusAsset(null);
    }
  }, [focusAsset, lines]);

  const parsed = useMemo(
    () => lines.map((l) => ({ ...l, amount: parseAmount(l.text) })),
    [lines],
  );
  const invalid = parsed.filter((l) => l.amount === null || l.amount > MAX_AMOUNT);
  const total = parsed.reduce((sum, l) => sum + (l.amount && l.amount <= MAX_AMOUNT ? l.amount : 0), 0);
  const weights: Weights | null = total > 0
    ? Object.fromEntries(parsed.filter((l) => (l.amount ?? 0) > 0).map((l) => [l.asset, (l.amount as number) / total]))
    : null;
  const dirty = JSON.stringify(lines) !== saved;
  const remaining = PICKABLE.filter((a) => !lines.some((l) => l.asset === a));

  function add(asset: string) {
    setLines((ls) => [...ls, { asset, text: "" }]);
    setStatus(null);
    setFocusAsset(asset);
  }

  async function save(event?: FormEvent) {
    event?.preventDefault();
    setStatus(null);
    if (invalid.length) {
      setStatus({ kind: "error", text: `${invalid.map((l) => displayName(l.asset)).join(", ")} 금액을 확인해 주세요. 예: 600만, 1억 2000만` });
      return;
    }
    if (total <= 0) {
      setStatus({ kind: "error", text: "자산을 하나 이상 추가하고 금액을 적어 주세요." });
      return;
    }
    setPending(true);
    const positions = parsed
      .filter((l) => l.asset !== CASH && (l.amount ?? 0) > 0)
      .map((l) => ({ asset: l.asset, amount: l.amount as number }));
    const cash = parsed.find((l) => l.asset === CASH)?.amount ?? 0;
    const result = await holdingsApi.save(positions, cash);
    setPending(false);
    if (result.ok) {
      const normalized = initialLines(result.value);
      setLines(normalized);
      setSaved(JSON.stringify(normalized));
      setStatus({ kind: "ok", text: "저장했어요. 홈에서 엔진 제안과 비교해 볼 수 있어요." });
      router.refresh();
    } else {
      setStatus({
        kind: "error",
        text:
          result.status === 401
            ? "로그인이 만료됐어요. 다시 로그인해 주세요."
            : result.code === "service_unavailable"
              ? "계정 서비스에 연결할 수 없어요. 잠시 후 다시 시도해 주세요."
              : "저장하지 못했어요. 입력값을 확인해 주세요.",
      });
    }
  }

  async function clear() {
    if (!confirm("입력한 보유 자산을 모두 지울까요?")) return;
    const result = await holdingsApi.remove();
    if (result.ok) {
      setLines([]);
      setSaved("[]");
      setPicking(true);
      setStatus({ kind: "ok", text: "보유 자산을 지웠어요." });
      router.refresh();
    }
  }

  return (
    <form onSubmit={save} className="flex min-h-0 flex-1 flex-col gap-3 sm:gap-4" noValidate>
      <header className="flex shrink-0 flex-wrap items-center justify-between gap-2.5">
        <h1 className="text-xl font-medium tracking-tight sm:text-2xl">내 자산</h1>
        <Link href="/app/chat?holdings=1" className="inline-flex min-h-10 items-center rounded-xl border border-line px-3 text-sm text-ink-2 hover:bg-tint/[0.06] hover:text-ink">
          채팅으로 보유 자산 입력
        </Link>
      </header>
      <ViewTabs label="내 자산 보기" views={views} selected={view} select={setView} className="shrink-0 lg:hidden" />
      <div className="grid min-h-0 flex-1 grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-[minmax(0,1.4fr)_minmax(250px,1fr)]">
        <section aria-label="보유 내역" className={`glass min-w-0 overflow-y-auto overscroll-contain rounded-2xl p-4 sm:p-5 ${view === "edit" ? "" : "hidden lg:block"}`}>
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-base font-medium">보유 내역</h2>
            {lines.length > 0 && <p className="text-sm text-ink-3">{lines.length}개 자산</p>}
          </div>
        {lines.length === 0 && (
          <div className="mt-6 rounded-xl border border-dashed border-line-strong p-5">
            <p className="text-[14px]">아직 추가한 자산이 없어요.</p>
            <p className="mt-1 text-[12px] text-ink-3">많이 담는 자산부터 빠르게 추가해 보세요.</p>
            <div className="mt-4 flex flex-wrap gap-2">
              {QUICK.map((asset) => (
                <button
                  key={asset}
                  type="button"
                  onClick={() => add(asset)}
                  className="rounded-full border border-line-strong px-3 py-1.5 text-[13px] hover:border-ink"
                >
                  + {displayName(asset)}
                </button>
              ))}
            </div>
          </div>
        )}

        <ul className="mt-5 divide-y divide-line">
          <AnimatePresence initial={false}>
            {parsed.map((line) => {
              const bad = line.amount === null || (line.amount ?? 0) > MAX_AMOUNT;
              const share = total > 0 && line.amount ? line.amount / total : 0;
              return (
                <motion.li
                  key={line.asset}
                  layout
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: "auto" }}
                  exit={{ opacity: 0, height: 0 }}
                  transition={{ duration: 0.3, ease: EASE }}
                  className="overflow-hidden"
                >
                  <div className="flex items-center gap-3 py-3">
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-[14px]">
                        {displayName(line.asset)}
                        {line.asset !== CASH && <span className="ml-1.5 text-[11px] text-ink-4">{line.asset}</span>}
                      </p>
                      <p className="mt-0.5 text-[11px] text-ink-3">
                        {assetClass(line.asset)} · {share ? percent(share) : "–"}
                      </p>
                    </div>
                    <div className="w-44 sm:w-56">
                      <input
                        ref={(el) => {
                          inputs.current[line.asset] = el;
                        }}
                        inputMode="text"
                        autoComplete="off"
                        aria-label={`${displayName(line.asset)} 평가금액`}
                        aria-invalid={bad || undefined}
                        value={line.text}
                        placeholder="예: 600만"
                        onChange={(e) =>
                          setLines((ls) => ls.map((l) => (l.asset === line.asset ? { ...l, text: e.target.value } : l)))
                        }
                        onBlur={() => {
                          if (line.amount !== null && line.amount > 0) {
                            setLines((ls) =>
                              ls.map((l) => (l.asset === line.asset ? { ...l, text: formatWon(line.amount as number) } : l)),
                            );
                          }
                        }}
                        className={`tabular w-full rounded-md border bg-shade/30 px-3 py-2 text-right text-[14px] outline-none focus:border-ink-2 ${
                          bad ? "border-ink" : "border-line-strong"
                        }`}
                      />
                      <p className="mt-1 text-right text-[11px] text-ink-3">
                        {bad ? "숫자나 600만·1억처럼 적어 주세요" : line.amount ? readableWon(line.amount) : " "}
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => setLines((ls) => ls.filter((l) => l.asset !== line.asset))}
                      aria-label={`${displayName(line.asset)} 빼기`}
                      className="grid size-8 shrink-0 place-items-center rounded-md text-ink-3 hover:bg-tint/5 hover:text-ink"
                    >
                      <svg viewBox="0 0 16 16" className="size-3.5" aria-hidden>
                        <path d="M4 4l8 8M12 4l-8 8" stroke="currentColor" strokeWidth="1.5" />
                      </svg>
                    </button>
                  </div>
                </motion.li>
              );
            })}
          </AnimatePresence>
        </ul>

        {remaining.length > 0 && (
          <div className="mt-4">
            <button
              type="button"
              onClick={() => setPicking((p) => !p)}
              aria-expanded={picking}
              className="flex w-full items-center justify-center gap-2 rounded-xl border border-dashed border-line-strong py-3 text-[13px] text-ink-2 hover:border-ink-2 hover:text-ink"
            >
              <span aria-hidden>{picking ? "–" : "+"}</span> 자산 추가
            </button>
            <AnimatePresence>
              {picking && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: "auto" }}
                  exit={{ opacity: 0, height: 0 }}
                  transition={{ duration: 0.3, ease: EASE }}
                  className="overflow-hidden"
                >
                  <div className="space-y-4 pt-4">
                    {CLASSES.map((cls: AssetClass) => {
                      const items = remaining.filter((a) => assetClass(a) === cls);
                      if (!items.length) return null;
                      return (
                        <div key={cls}>
                          <p className="label mb-2">{cls}</p>
                          <div className="flex flex-wrap gap-2">
                            {items.map((asset) => (
                              <button
                                key={asset}
                                type="button"
                                onClick={() => add(asset)}
                                className="rounded-full border border-line-strong px-3 py-1.5 text-[13px] transition-colors hover:border-ink hover:bg-tint/5"
                              >
                                {displayName(asset)}
                                {asset !== CASH && <span className="ml-1 text-[11px] text-ink-4">{asset}</span>}
                              </button>
                            ))}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        )}
        <p className="mt-5 text-[12px] leading-relaxed text-ink-3">
          엔진이 다루는 12개 자산과 현금만 입력할 수 있어요. 금액은 이 계정에만 저장되고 매매나 비중 계산에 쓰이지 않아요.
        </p>
      </section>

      <aside className={`glass min-w-0 overflow-y-auto overscroll-contain rounded-2xl p-4 sm:p-6 ${view === "preview" ? "" : "hidden lg:block"}`} aria-label="구성 미리보기">
        <p className="label">구성 미리보기</p>
        {weights ? (
          <div className="mt-5 flex flex-col items-center gap-6">
            <Donut weights={weights} size={176} label={readableWon(total).replace(" 원", "원")} sub="합계" />
            <div className="w-full">
              <ClassLegend weights={weights} />
            </div>
          </div>
        ) : (
          <p className="mt-6 text-[13px] text-ink-2">금액을 적으면 자산군 구성이 여기에 보여요.</p>
        )}
        {initial && (
          <p className="mt-6 text-[11px] text-ink-4">마지막 저장 {initial.updated_at.slice(0, 16).replace("T", " ")} (UTC)</p>
        )}
      </aside>
      </div>

      <div className="glass shrink-0 rounded-xl px-3 py-2 sm:px-4">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <div className="min-w-0 flex-1">
            {status ? (
              <p role={status.kind === "error" ? "alert" : "status"} className="truncate text-[13px]">
                {status.text}
              </p>
            ) : (
              <p className="text-[13px] text-ink-2">
                합계 <b className="tabular font-medium text-ink">{formatWon(total)}</b>
                {dirty && <span className="ml-2 text-[12px] text-ink-3">저장하지 않은 변경</span>}
              </p>
            )}
          </div>
          {initial && (
            <button type="button" onClick={clear} className="px-2 py-2 text-[12px] text-ink-3 hover:text-ink">
              모두 지우기
            </button>
          )}
          <button
            type="submit"
            disabled={pending || !dirty}
            className="rounded-md bg-ink px-5 py-2.5 text-[14px] font-medium text-bg hover:bg-ink-hover disabled:opacity-40"
          >
            {pending ? "저장 중…" : "저장하기"}
          </button>
        </div>
      </div>
    </form>
  );
}
