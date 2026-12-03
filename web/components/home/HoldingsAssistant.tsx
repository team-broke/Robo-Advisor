"use client";

import { type FormEvent, useEffect, useId, useState } from "react";
import { useRouter } from "next/navigation";

import { CASH, displayName } from "@/lib/advisor";
import { MAX_AMOUNT, formatWon, parseAmount } from "@/lib/amount";
import { ASSETS } from "@/lib/dashboard";
import { type Holdings, holdingsApi } from "@/lib/source";

const assets = [CASH, "SPY", "KODEX_200TR", "IEF", ...ASSETS.filter((asset) => !["SPY", "KODEX_200TR", "IEF"].includes(asset))];
const chip = "rounded-full border border-line px-3 py-1.5 text-sm text-ink-2 hover:bg-tint/[0.08] hover:text-ink disabled:opacity-50";
const primary = "rounded-lg bg-ink px-3 py-2 text-sm font-medium text-bg hover:bg-ink-hover disabled:opacity-50";
const assetLabel = (asset: string) => asset === CASH ? CASH : displayName(asset);

type Stage = "load" | "pick" | "amount" | "review";
function fromHoldings(holdings: Holdings | null): Record<string, number> {
  const amounts = Object.fromEntries((holdings?.positions ?? []).map(({ asset, amount }) => [asset, amount]));
  if (holdings && holdings.cash > 0) amounts[CASH] = holdings.cash;
  return amounts;
}

export function HoldingsAssistant({ onClose, onSaved }: { onClose: () => void; onSaved: () => void }) {
  const router = useRouter();
  const id = useId();
  const [stage, setStage] = useState<Stage>("load");
  const [original, setOriginal] = useState<Holdings | null>(null);
  const [amounts, setAmounts] = useState<Record<string, number>>({});
  const [asset, setAsset] = useState(CASH);
  const [amount, setAmount] = useState("");
  const [filter, setFilter] = useState("");
  const [busy, setBusy] = useState(true);
  const [reload, setReload] = useState(0);
  const [message, setMessage] = useState("");
  const picked = Object.entries(amounts).filter(([, value]) => value > 0);
  const total = picked.reduce((sum, [, value]) => sum + value, 0);
  const originalAmounts = fromHoldings(original);
  const changed = assets.some((name) => (amounts[name] ?? 0) !== (originalAmounts[name] ?? 0));
  const visible = assets.filter((name) => `${name} ${assetLabel(name)}`.toLowerCase().includes(filter.trim().toLowerCase()));

  useEffect(() => {
    const controller = new AbortController();
    void holdingsApi.get(controller.signal).then((result) => {
      if (controller.signal.aborted) return;
      setBusy(false);
      if (!result.ok) {
        setMessage(result.status === 401 ? "로그인이 만료됐어요. 다시 로그인해 주세요." : "기존 보유 자산을 불러오지 못했어요.");
        return;
      }
      setOriginal(result.value);
      setAmounts(fromHoldings(result.value));
      setStage("pick");
    });
    return () => controller.abort();
  }, [reload]);

  function choose(name: string) {
    setAsset(name);
    setAmount(amounts[name] ? formatWon(amounts[name]).replace(/원$/, "") : "");
    setMessage("");
    setStage("amount");
  }

  function add(event: FormEvent) {
    event.preventDefault();
    const value = parseAmount(amount);
    if (!/\d/.test(amount) || value === null || value > MAX_AMOUNT) {
      setMessage("0원부터 10조원까지 입력해 주세요. 예: 150만, 1,500,000");
      return;
    }
    setAmounts({ ...amounts, [asset]: value });
    setMessage("");
    setFilter("");
    setStage("pick");
  }

  async function save() {
    if (!changed || total <= 0 || busy) return;
    setMessage("");
    setBusy(true);
    const latest = await holdingsApi.get();
    if (!latest.ok || latest.value?.updated_at !== original?.updated_at) {
      setBusy(false);
      setMessage(latest.ok ? "다른 화면에서 보유 자산이 바뀌었어요. 최신 내역을 불러온 뒤 다시 입력해 주세요." : "저장 전 보유 내역을 확인할 수 없어요. 잠시 뒤 다시 시도해 주세요.");
      if (latest.ok) setStage("load");
      return;
    }
    const positions = picked.filter(([name]) => name !== CASH).map(([name, value]) => ({ asset: name, amount: value }));
    const result = await holdingsApi.save(positions, amounts[CASH] ?? 0);
    setBusy(false);
    if (result.ok) {
      router.refresh();
      onSaved();
    } else {
      setMessage(result.status === 401 ? "로그인이 만료됐어요. 다시 로그인해 주세요." : "보유 자산을 저장하지 못했어요. 금액을 확인하거나 다시 시도해 주세요.");
    }
  }

  return (
    <section aria-labelledby={id} className="space-y-3 rounded-xl border border-line bg-tint/[0.03] p-3.5 text-sm">
      <div className="flex items-center justify-between gap-2">
        <h3 id={id} className="font-medium">보유 자산 입력</h3>
        <button type="button" onClick={onClose} disabled={stage === "review" && busy} className={chip}>닫기</button>
      </div>

      {stage === "load" && (
        <>
          {busy ? <p role="status" className="text-ink-2">기존 보유 자산을 불러오는 중이에요.</p> : (
            <button type="button" className={primary} onClick={() => {
              setMessage("");
              setBusy(true);
              setReload((value) => value + 1);
            }}>다시 불러오기</button>
          )}
        </>
      )}

      {stage === "pick" && (
        <>
          <p className="text-ink-2">금액을 입력하거나 수정할 자산을 골라 주세요.</p>
          <input aria-label="자산 이름 또는 티커로 검색" placeholder="예: SPY, 현금" value={filter} onChange={(event) => setFilter(event.target.value)} className="w-full rounded-lg border border-line bg-transparent px-3 py-2 text-sm" />
          <div className="flex flex-wrap gap-2" aria-label="보유 자산 선택">
            {visible.map((name) => (
              <button key={name} type="button" className={chip} onClick={() => choose(name)}>
                {assetLabel(name)}{name !== CASH && name !== assetLabel(name) ? ` · ${name}` : ""}{amounts[name] > 0 ? " ✓" : ""}
              </button>
            ))}
          </div>
          {visible.length === 0 && <p className="text-xs text-ink-3">해당 자산을 찾지 못했어요.</p>}
          {total > 0 && <p className="text-xs text-ink-2">{picked.length}개 · 합계 {formatWon(total)}</p>}
          <button type="button" className={primary} disabled={!changed || !total} onClick={() => setStage("review")}>입력 내역 확인</button>
        </>
      )}

      {stage === "amount" && (
        <form onSubmit={add} className="space-y-3">
          <label htmlFor={`${id}-amount`} className="block text-ink-2">{assetLabel(asset)}의 현재 평가금액은 얼마인가요?</label>
          <input autoFocus id={`${id}-amount`} value={amount} onChange={(event) => setAmount(event.target.value)} placeholder="예: 150만 또는 1,500,000" className="w-full rounded-lg border border-line bg-transparent px-3 py-2" />
          <div className="flex flex-wrap gap-2">
            {[100_000, 1_000_000, 5_000_000].map((value) => (
              <button key={value} type="button" className={chip} onClick={() => setAmount(formatWon(value))}>{value / 10_000}만원</button>
            ))}
            {amounts[asset] > 0 && <button type="button" className={chip} onClick={() => setAmount("0")}>제외 · 0원</button>}
          </div>
          <div className="flex gap-2">
            <button type="button" className={chip} onClick={() => { setMessage(""); setStage("pick"); }}>이전</button>
            <button type="submit" className={primary} disabled={!amount.trim()}>금액 적용</button>
          </div>
        </form>
      )}

      {stage === "review" && (
        <>
          <p className="text-ink-2">이대로 저장할까요?</p>
          <dl className="divide-y divide-line rounded-lg border border-line px-3">
            {picked.map(([name, value]) => (
              <div key={name} className="flex justify-between gap-2 py-2">
                <dt>{assetLabel(name)}</dt><dd className="tabular-nums">{formatWon(value)}</dd>
              </div>
            ))}
            <div className="flex justify-between gap-2 py-2 font-medium"><dt>합계</dt><dd>{formatWon(total)}</dd></div>
          </dl>
          <div className="flex gap-2">
            <button type="button" className={chip} disabled={busy} onClick={() => { setMessage(""); setStage("pick"); }}>수정</button>
            <button type="button" className={primary} disabled={busy} onClick={() => void save()}>{busy ? "저장 중…" : "보유 자산 저장"}</button>
          </div>
        </>
      )}
      {message && <p role="alert" className="text-xs text-ink-2">{message}</p>}
    </section>
  );
}
