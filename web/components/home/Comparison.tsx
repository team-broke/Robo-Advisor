"use client";

import { motion } from "motion/react";
import { useState } from "react";

import { useReducedMotionSafe } from "@/lib/motion";
import { EASE } from "@/components/motion/primitives";
import { type Answers, CASH, type Row, displayName, percent, pp, reasons, tradeoffs } from "@/lib/advisor";

/** 조정안 비교: 자산별 변화 차트 → 왜 바꾸나요·감수할 점 → (펼치면) 표 */
export function Comparison({
  rows,
  answers,
  focus,
  onKeep,
  onClose,
  bare = false,
}: {
  rows: Row[];
  answers: Answers;
  focus: string | null;
  onKeep: () => void;
  onClose: () => void;
  /** 상세 화면 안에서 카드 테두리·제목 없이 그린다. */
  bare?: boolean;
}) {
  const [table, setTable] = useState(bare);
  return (
    <motion.section
      initial={bare ? false : { opacity: 0, y: 16, filter: "blur(6px)" }}
      animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
      exit={{ opacity: 0, y: -8 }}
      transition={{ duration: 0.6, ease: EASE }}
      className={bare ? "" : "glass rounded-2xl p-6 sm:p-7"}
      aria-label="현재 비중과 제안 비중 비교"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        {!bare && <h2 className="text-[18px] font-medium">조정안 비교</h2>}
        <p className="text-[12px] text-ink-3">변화가 큰 순서 · 막대는 %p 변화</p>
      </div>
      <Diverging rows={rows} focus={focus} />
      <div className="mt-7 grid gap-6 sm:grid-cols-2">
        <div>
          <p className="text-[14px] font-medium">왜 바꾸나요</p>
          <Bullets lines={reasons(rows).filter((l) => !l.includes("'왜 이렇게 제안했나요?'"))} />
        </div>
        <div>
          <p className="text-[14px] font-medium">바꾸면 감수할 점</p>
          <Bullets lines={tradeoffs(rows, answers)} />
        </div>
      </div>
      <button
        type="button"
        onClick={() => setTable((t) => !t)}
        aria-expanded={table}
        className="mt-6 text-[13px] text-ink-2 underline-offset-4 hover:text-ink hover:underline"
      >
        {table ? "자산별 표 접기" : "자산별 표로 보기"}
      </button>
      {table && <Table rows={rows} focus={focus} />}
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
    </motion.section>
  );
}

/** 0을 가운데 두고 줄어드는 자산은 왼쪽(빗금), 늘어나는 자산은 오른쪽(흰색)으로 그린다. */
function Diverging({ rows, focus }: { rows: Row[]; focus: string | null }) {
  const reduce = useReducedMotionSafe();
  const shown = rows.filter((r) => Math.abs(r.change) >= 0.0005).slice(0, 10);
  const max = Math.max(...shown.map((r) => Math.abs(r.change)), 0.01);
  if (!shown.length) return <p className="mt-5 text-[13px] text-ink-2">모든 자산이 지금 비중과 같아요.</p>;
  return (
    <div className="mt-5 space-y-2" role="list" aria-label="자산별 비중 변화">
      {shown.map((r, i) => {
        const width = `${(Math.abs(r.change) / max) * 50}%`;
        return (
          <div
            key={r.asset}
            role="listitem"
            className={`grid grid-cols-[minmax(84px,120px)_1fr_64px] items-center gap-3 rounded-md px-1 py-0.5 ${
              r.asset === focus ? "bg-tint/[0.06]" : ""
            }`}
          >
            <span className="truncate text-[12px] text-ink-2">{displayName(r.asset)}</span>
            <div className="relative h-3">
              <span aria-hidden className="absolute inset-y-[-3px] left-1/2 w-px bg-line-strong" />
              <motion.div
                className={`absolute top-0 h-3 rounded-sm ${r.change > 0 ? "left-1/2 bg-ink" : "right-1/2 hatch"}`}
                style={{ width, transformOrigin: r.change > 0 ? "left" : "right" }}
                initial={reduce ? false : { scaleX: 0 }}
                animate={{ scaleX: 1 }}
                transition={{ duration: 0.6, delay: i * 0.05, ease: EASE }}
                aria-label={`${displayName(r.asset)} ${percent(r.current)} → ${percent(r.proposed)}`}
              />
            </div>
            <span className="tabular text-right text-[12px]">{pp(r.change)}</span>
          </div>
        );
      })}
      <p className="flex justify-between px-1 pt-1 text-[11px] text-ink-4">
        <span>← 줄이기</span>
        <span>늘리기 →</span>
      </p>
    </div>
  );
}

function Bullets({ lines }: { lines: string[] }) {
  return (
    <ul className="mt-3 space-y-2 text-[13px] leading-relaxed text-ink-2">
      {lines.map((line) => (
        <li key={line} className="flex gap-2">
          <span aria-hidden className="mt-[9px] size-1 shrink-0 rounded-full bg-ink-3" />
          {line}
        </li>
      ))}
    </ul>
  );
}

export function Table({ rows, currentOnly = false, focus = null }: { rows: Row[]; currentOnly?: boolean; focus?: string | null }) {
  return (
    <div className="mt-4 overflow-x-auto">
      <table className="w-full text-[13px]">
        <thead>
          <tr className="text-left text-[11px] text-ink-3">
            <th className="pb-2 font-normal">자산</th>
            <th className="pb-2 text-right font-normal">현재</th>
            {!currentOnly && (
              <>
                <th className="pb-2 text-right font-normal">제안</th>
                <th className="pb-2 text-right font-normal">변화</th>
              </>
            )}
          </tr>
        </thead>
        <tbody className="tabular">
          {rows.map((r) => (
            <tr key={r.asset} className={`border-t border-line ${r.asset === focus ? "bg-tint/[0.06]" : ""}`}>
              <td className="py-2.5 pr-3">
                {displayName(r.asset)}
                {r.asset !== CASH && <span className="ml-1.5 text-[11px] text-ink-4">{r.asset}</span>}
              </td>
              <td className="py-2.5 text-right">{percent(r.current)}</td>
              {!currentOnly && (
                <>
                  <td className="py-2.5 text-right">{percent(r.proposed)}</td>
                  <td className={`py-2.5 text-right ${Math.abs(r.change) < 0.0005 ? "text-ink-4" : ""}`}>{pp(r.change)}</td>
                </>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
