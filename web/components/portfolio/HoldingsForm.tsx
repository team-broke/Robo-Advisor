"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { motion, useReducedMotion } from "motion/react";
import { FormEvent, useMemo, useState } from "react";

import { EASE } from "@/components/motion/primitives";
import { CASH, displayName, percent } from "@/lib/advisor";
import { ASSETS } from "@/lib/demo";
import { type Holdings, holdingsApi } from "@/lib/source";

const won = new Intl.NumberFormat("ko-KR");
const MAX_AMOUNT = 1e13;

function parse(text: string): number | null {
  const digits = text.replace(/[^\d]/g, "");
  if (!digits) return 0;
  const value = Number(digits);
  return Number.isSafeInteger(value) ? value : null;
}

/** 12자산과 현금을 원화 평가금액으로 입력하면 비중을 바로 계산해 보여준다. 저장은 비중이 아니라 금액이다. */
export function HoldingsForm({ initial }: { initial: Holdings | null }) {
  const router = useRouter();
  const reduce = useReducedMotion();
  const start: Record<string, string> = {};
  for (const p of initial?.positions ?? []) start[p.asset] = won.format(p.amount);
  start[CASH] = initial?.cash ? won.format(initial.cash) : "";
  const [values, setValues] = useState<Record<string, string>>(start);
  const [status, setStatus] = useState<{ kind: "ok" | "error"; text: string } | null>(null);
  const [pending, setPending] = useState(false);

  const amounts = useMemo(() => {
    const result: Record<string, number | null> = {};
    for (const key of [...ASSETS, CASH]) result[key] = parse(values[key] ?? "");
    return result;
  }, [values]);
  const invalid = Object.entries(amounts).filter(([, v]) => v === null || v > MAX_AMOUNT).map(([k]) => k);
  const total = Object.values(amounts).reduce<number>((sum, v) => sum + (v ?? 0), 0);
  const shares = [...ASSETS, CASH]
    .map((asset) => ({ asset, amount: amounts[asset] ?? 0 }))
    .filter((row) => row.amount > 0)
    .sort((a, b) => b.amount - a.amount);

  async function save(event: FormEvent) {
    event.preventDefault();
    setStatus(null);
    if (invalid.length) {
      setStatus({ kind: "error", text: `${invalid.map(displayName).join(", ")} 금액을 확인해 주세요.` });
      return;
    }
    if (total <= 0) {
      setStatus({ kind: "error", text: "최소 한 자산의 금액을 입력해 주세요." });
      return;
    }
    setPending(true);
    const positions = ASSETS.filter((a) => (amounts[a] ?? 0) > 0).map((asset) => ({
      asset,
      amount: amounts[asset] as number,
    }));
    const result = await holdingsApi.save(positions, amounts[CASH] ?? 0);
    setPending(false);
    if (result.ok) {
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
      setValues({});
      setStatus({ kind: "ok", text: "보유 자산을 지웠어요." });
      router.refresh();
    }
  }

  return (
    <form onSubmit={save} className="grid gap-5 lg:grid-cols-[1.4fr_1fr] lg:items-start" noValidate>
      <section className="glass rounded-2xl p-6 sm:p-7">
        <h1 className="text-[clamp(22px,2.2vw,28px)] font-medium tracking-tight">내 보유 자산</h1>
        <p className="mt-2 text-[13px] leading-relaxed text-ink-2">
          자산별 현재 평가금액(원)을 입력하세요. 비중은 자동으로 계산해요. 엔진이 다루는 12개 자산만 입력할 수 있고,
          금액은 이 계정에만 저장되며 매매에 쓰이지 않아요.
        </p>
        <div className="mt-6 divide-y divide-line">
          {[...ASSETS, CASH].map((asset) => {
            const bad = invalid.includes(asset);
            return (
              <label key={asset} className="flex items-center justify-between gap-4 py-2.5">
                <span className="min-w-0 text-[14px]">
                  {displayName(asset)}
                  {asset !== CASH && <span className="ml-1.5 text-[11px] text-ink-4">{asset}</span>}
                </span>
                <span className="flex items-center gap-2">
                  <input
                    inputMode="numeric"
                    autoComplete="off"
                    aria-label={`${displayName(asset)} 평가금액(원)`}
                    aria-invalid={bad || undefined}
                    value={values[asset] ?? ""}
                    placeholder="0"
                    onChange={(e) => {
                      const n = parse(e.target.value);
                      setValues((v) => ({ ...v, [asset]: n === null || n === 0 ? e.target.value.replace(/[^\d]/g, "") : won.format(n) }));
                    }}
                    className={`tabular w-40 rounded-md border bg-black/30 px-3 py-2 text-right text-[14px] outline-none focus:border-ink-2 sm:w-48 ${
                      bad ? "border-ink" : "border-line-strong"
                    }`}
                  />
                  <span className="text-[12px] text-ink-3">원</span>
                </span>
              </label>
            );
          })}
        </div>
        {status && (
          <p
            role={status.kind === "error" ? "alert" : "status"}
            className="mt-5 rounded-md border border-line-strong bg-white/5 px-3 py-2.5 text-[13px]"
          >
            {status.text}
          </p>
        )}
        <div className="mt-6 flex flex-wrap items-center gap-3">
          <button
            type="submit"
            disabled={pending}
            className="rounded-md bg-ink px-5 py-3 text-[14px] font-medium text-bg hover:bg-white disabled:opacity-60"
          >
            {pending ? "저장 중…" : "저장하기"}
          </button>
          <Link href="/app" className="px-2 py-3 text-[13px] text-ink-2 hover:text-ink">
            홈으로
          </Link>
          {initial && (
            <button type="button" onClick={clear} className="ml-auto px-2 py-3 text-[12px] text-ink-3 hover:text-ink">
              모두 지우기
            </button>
          )}
        </div>
      </section>

      <aside className="glass rounded-2xl p-6 lg:sticky lg:top-6" aria-label="비중 미리보기">
        <p className="label">비중 미리보기</p>
        <p className="tabular mt-3 text-[26px] font-light">{won.format(total)}원</p>
        <p className="text-[12px] text-ink-3">합계</p>
        {shares.length === 0 ? (
          <p className="mt-6 text-[13px] text-ink-2">금액을 입력하면 비중이 여기에 보여요.</p>
        ) : (
          <ul className="mt-6 space-y-3">
            {shares.map((row) => (
              <li key={row.asset}>
                <div className="flex justify-between text-[12px] text-ink-2">
                  <span>{displayName(row.asset)}</span>
                  <span className="tabular">{percent(row.amount / total)}</span>
                </div>
                <div className="mt-1 h-1.5 rounded-sm bg-white/5">
                  <motion.div
                    className="h-full rounded-sm bg-ink"
                    initial={false}
                    animate={{ width: `${(row.amount / total) * 100}%` }}
                    transition={reduce ? { duration: 0 } : { duration: 0.4, ease: EASE }}
                  />
                </div>
              </li>
            ))}
          </ul>
        )}
        {initial && (
          <p className="mt-6 text-[11px] text-ink-4">마지막 저장 {initial.updated_at.slice(0, 16).replace("T", " ")} (UTC)</p>
        )}
      </aside>
    </form>
  );
}
