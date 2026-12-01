"use client";

import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { MouseEvent, ReactNode, useCallback, useEffect, useRef, useState } from "react";

import { EASE } from "@/components/motion/primitives";
import { DETAIL_TITLES, DetailBody, type DetailId } from "@/components/home/details";
import type { Answers, Row } from "@/lib/advisor";
import type { DashboardData } from "@/lib/dashboard";

const HASH = "#detail-";
// 열 때는 조금 여유 있게, 닫을 때는 빠르게 제자리로 돌아온다.
const OPEN = { duration: 0.42, ease: EASE };
const CLOSE = { duration: 0.3, ease: EASE };
// 돌아오는 카드는 어두운 배경(z-60)과 다른 카드보다 위에서 움직여야 '뒤로 꺼지는' 느낌이 없다.
const RETURNING_Z = 70;

/** 카드 → 상세 전환 상태. 주소의 #detail-<id>와 맞춰 뒤로가기로 닫힌다. */
export function useDetail() {
  const [open, setOpen] = useState<DetailId | null>(null);
  // 닫힌 뒤 제자리로 돌아가는 중인 카드. 이동이 끝나면 비운다.
  const [returning, setReturning] = useState<DetailId | null>(null);

  useEffect(() => {
    const read = () => {
      const id = window.location.hash.startsWith(HASH) ? window.location.hash.slice(HASH.length) : null;
      const next = id && id in DETAIL_TITLES ? (id as DetailId) : null;
      setOpen((current) => {
        if (current && current !== next) setReturning(current);
        return next;
      });
    };
    read();
    window.addEventListener("popstate", read);
    return () => window.removeEventListener("popstate", read);
  }, []);

  const show = useCallback((id: DetailId) => {
    window.history.pushState(null, "", `${HASH}${id}`);
    setOpen(id);
  }, []);
  const close = useCallback(() => {
    if (window.location.hash.startsWith(HASH)) window.history.back();
    else
      setOpen((current) => {
        if (current) setReturning(current);
        return null;
      });
  }, []);
  const settled = useCallback((id: DetailId) => setReturning((r) => (r === id ? null : r)), []);
  return { open, returning, show, close, settled };
}

/** 누르면 상세로 커지는 카드. 카드 안의 버튼·링크는 그대로 동작한다. */
export function Expandable({
  id,
  onOpen,
  hidden,
  returning = false,
  onSettled,
  children,
}: {
  id: DetailId;
  onOpen: (id: DetailId) => void;
  hidden: boolean;
  /** 상세에서 제자리로 돌아오는 중이면 배경·다른 카드보다 위에 둔다. */
  returning?: boolean;
  onSettled?: (id: DetailId) => void;
  children: ReactNode;
}) {
  const reduce = useReducedMotion();
  // 카드 안의 링크·버튼(예: '수정', '자세히')은 원래 동작을 하고, 나머지 영역을 누르면 상세가 열린다.
  const activate = (event: MouseEvent) => {
    const interactive = (event.target as HTMLElement).closest("a,button,input,textarea,summary");
    if (interactive && interactive !== event.currentTarget) return;
    onOpen(id);
  };
  return (
    <motion.div
      layoutId={reduce ? undefined : `detail-${id}`}
      transition={CLOSE}
      onLayoutAnimationComplete={() => onSettled?.(id)}
      whileHover={reduce || returning ? undefined : { y: -2 }}
      data-expandable
      role="button"
      tabIndex={0}
      aria-label={`${DETAIL_TITLES[id]} 자세히 보기`}
      aria-haspopup="dialog"
      onClick={activate}
      onKeyDown={(e) => {
        if (e.target === e.currentTarget && (e.key === "Enter" || e.key === " ")) {
          e.preventDefault();
          onOpen(id);
        }
      }}
      style={{ visibility: hidden ? "hidden" : "visible", zIndex: returning ? RETURNING_Z : undefined }}
      className="group relative cursor-pointer rounded-2xl outline-none focus-visible:ring-2 focus-visible:ring-ink [&>section]:h-full"
    >
      {children}
      <span
        aria-hidden
        className="pointer-events-none absolute bottom-4 right-4 text-[11px] text-ink-4 opacity-0 transition-opacity group-hover:opacity-100"
      >
        자세히 ↗
      </span>
    </motion.div>
  );
}

export function DetailOverlay({
  open,
  onClose,
  data,
  rows,
  answers,
  demo,
}: {
  open: DetailId | null;
  onClose: () => void;
  data: DashboardData;
  rows: Row[] | null;
  answers: Answers;
  demo: boolean;
}) {
  const reduce = useReducedMotion();
  const panel = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement as HTMLElement | null;
    const onKey = (e: globalThis.KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    document.body.style.overflow = "hidden";
    requestAnimationFrame(() => panel.current?.focus());
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = "";
      previous?.focus?.();
    };
  }, [open, onClose]);

  return (
    <AnimatePresence>
      {open && (
        <div className="fixed inset-0 z-[60]" role="presentation">
          <motion.div
            className="absolute inset-0 bg-black/70 backdrop-blur-sm"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.25 }}
            exit={{ opacity: 0, transition: { duration: 0.18 } }}
            onClick={onClose}
          />
          <div className="pointer-events-none absolute inset-0 flex items-end justify-center sm:items-center sm:p-6">
            <motion.div
              ref={panel}
              layoutId={reduce ? undefined : `detail-${open}`}
              transition={OPEN}
              role="dialog"
              aria-modal="true"
              aria-label={DETAIL_TITLES[open]}
              tabIndex={-1}
              className="glass pointer-events-auto flex max-h-[92dvh] w-full flex-col overflow-hidden rounded-t-3xl outline-none sm:max-h-[88dvh] sm:max-w-4xl sm:rounded-3xl"
            >
              <header className="flex items-center justify-between gap-4 border-b border-line px-6 py-5">
                <div>
                  <p className="label">{demo ? "데모" : "상세"}</p>
                  <h2 className="mt-1 text-[20px] font-medium tracking-tight">{DETAIL_TITLES[open]}</h2>
                </div>
                <button
                  type="button"
                  onClick={onClose}
                  aria-label="닫기"
                  className="grid size-9 place-items-center rounded-full border border-line-strong text-ink-2 hover:bg-white/5 hover:text-ink"
                >
                  <svg viewBox="0 0 16 16" className="size-4" aria-hidden>
                    <path d="M4 4l8 8M12 4l-8 8" stroke="currentColor" strokeWidth="1.5" />
                  </svg>
                </button>
              </header>
              <motion.div
                className="overflow-y-auto px-6 py-6"
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, transition: { duration: 0.1 } }}
                transition={{ duration: 0.35, delay: reduce ? 0 : 0.15, ease: EASE }}
              >
                <DetailBody id={open} data={data} rows={rows} answers={answers} demo={demo} onClose={onClose} />
              </motion.div>
            </motion.div>
          </div>
        </div>
      )}
    </AnimatePresence>
  );
}
