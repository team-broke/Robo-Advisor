"use client";

import { AnimatePresence, motion } from "motion/react";
import { useEffect, useRef, useState } from "react";

import type { DashboardData } from "@/lib/dashboard";
import { Chat } from "@/components/home/Chat";
import { EASE } from "@/components/motion/primitives";

/** 오른쪽 아래 떠 있는 버튼으로 여는 로보어드바이저 채팅. 모바일은 전체 화면, 데스크톱은 패널. */
export function ChatFab({ enabled, loggedIn, guide, userId, data }: { enabled: boolean; loggedIn: boolean; guide: Record<string, string>; userId: string; data: DashboardData | null }) {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  // 내려 읽는 동안에는 아이콘만 남겨 카드 내용을 덜 가린다.
  const [compact, setCompact] = useState(false);

  useEffect(() => {
    const onScroll = () => setCompact(window.scrollY > 240);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        button.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  return (
    <>
      <AnimatePresence>
        {open && (
          <motion.div
            role="dialog"
            aria-modal="false"
            aria-label="로보어드바이저와 채팅"
            initial={{ opacity: 0, y: 24, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 16, scale: 0.98 }}
            transition={{ duration: 0.35, ease: EASE }}
            className="fixed inset-0 z-50 flex flex-col bg-bg sm:inset-auto sm:bottom-24 sm:right-6 sm:h-[min(640px,calc(100dvh-140px))] sm:w-[400px] sm:rounded-2xl sm:border sm:border-line-strong sm:bg-surface-solid sm:shadow-2xl"
          >
            <header className="flex items-center justify-between border-b border-line px-5 py-4">
              <div>
                <p className="text-[15px] font-medium">로보어드바이저</p>
                <p className="text-[11px] text-ink-3">내 자산·엔진 제안만 근거로 답해요</p>
              </div>
              <button
                type="button"
                onClick={() => setOpen(false)}
                aria-label="채팅 닫기"
                className="grid size-8 place-items-center rounded-md text-ink-2 hover:bg-tint/5 hover:text-ink"
              >
                <svg viewBox="0 0 16 16" className="size-4" aria-hidden>
                  <path d="M4 4l8 8M12 4l-8 8" stroke="currentColor" strokeWidth="1.5" />
                </svg>
              </button>
            </header>
            <Chat data={data} userId={userId} enabled={enabled} loggedIn={loggedIn} guide={guide} embedded />
          </motion.div>
        )}
      </AnimatePresence>
      <motion.button
        ref={button}
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        aria-label={open ? "채팅 닫기" : "로보어드바이저에게 물어보기"}
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.6, ease: EASE }}
        className={`fixed bottom-[calc(3.5rem+env(safe-area-inset-bottom))] right-6 lg:bottom-6 z-50 items-center gap-2 rounded-full bg-ink text-[14px] font-medium text-bg shadow-[0_12px_40px_-8px_rgba(0,0,0,0.8)] transition-colors hover:bg-ink-hover ${
          open ? "hidden sm:flex" : "flex"
        } ${compact && !open ? "p-3.5" : "px-5 py-3.5"}`}
      >
        <svg viewBox="0 0 20 20" className="size-4" aria-hidden>
          <path
            d="M4 4h12a1 1 0 011 1v8a1 1 0 01-1 1H9l-4 3v-3H4a1 1 0 01-1-1V5a1 1 0 011-1z"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.6"
            strokeLinejoin="round"
          />
        </svg>
        <span className={compact && !open ? "sr-only" : undefined}>{open ? "닫기" : "물어보기"}</span>
      </motion.button>
    </>
  );
}
