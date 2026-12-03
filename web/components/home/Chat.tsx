"use client";

import Link from "next/link";
import { AnimatePresence, motion } from "motion/react";
import { FormEvent, Fragment, ReactNode, useEffect, useRef, useState } from "react";

import { ChatVisual } from "@/components/home/ChatVisual";
import { HoldingsAssistant } from "@/components/home/HoldingsAssistant";
import { EASE } from "@/components/motion/primitives";
import { type ChatVisual as Visual, chatVisual } from "@/lib/chat-visual";
import type { DashboardData } from "@/lib/dashboard";
import { type ChatTurn, chatApi } from "@/lib/source";

type DisplayTurn = ChatTurn & { chart?: Visual };

const MAX_TURNS = 20; // API 제한과 같다.
const SUGGESTIONS = [
  "왜 이렇게 조정하라고 하나요?",
  "내 포트폴리오에서 가장 신경 쓸 부분은 뭐예요?",
  "조정하면 감수해야 할 점을 정리해 줘요",
];

/** **굵게**와 줄머리 '- '만 처리한다. HTML은 해석하지 않는다(React가 이스케이프). */
function render(text: string): ReactNode {
  return text.split("\n").map((line, i) => {
    const bullet = /^\s*[-•*]\s+/.test(line);
    const heading = /^#{1,4}\s+/.test(line);
    const body = line.replace(/^\s*[-•*]\s+|^#{1,4}\s+/, "");
    const parts = body.split(/(\*\*[^*]+\*\*)/g).map((part, j) =>
      part.startsWith("**") && part.endsWith("**") ? (
        <strong key={j} className="font-medium text-ink">
          {part.slice(2, -2)}
        </strong>
      ) : (
        <Fragment key={j}>{part}</Fragment>
      ),
    );
    if (!line.trim()) return <div key={i} className="h-2" />;
    if (heading) return <p key={i} className="font-semibold text-ink">{parts}</p>;
    return bullet ? (
      <p key={i} className="flex gap-2 pl-1">
        <span aria-hidden className="mt-[9px] size-1 shrink-0 rounded-full bg-ink-3" />
        <span>{parts}</span>
      </p>
    ) : (
      <p key={i}>{parts}</p>
    );
  });
}

const ERRORS: Record<string, string> = {
  rate_limited: "질문이 너무 잦아요. 10분쯤 뒤에 다시 물어봐 주세요.",
  service_unavailable: "대화 서비스에 연결할 수 없어요. 잠시 후 다시 시도해 주세요.",
  unauthorized: "로그인이 만료됐어요. 다시 로그인해 주세요.",
  network_error: "네트워크에 연결할 수 없어요.",
};

/** 로보어드바이저 채팅. 근거는 서버가 붙이고(보유 비중·엔진 제안), 여기서는 질문과 가이드 답만 보낸다. */
export function Chat({
  enabled,
  loggedIn,
  guide,
  userId,
  embedded = false,
  openHoldings = false,
  data = null,
}: {
  enabled: boolean;
  loggedIn: boolean;
  guide: Record<string, string>;
  userId: string;
  /** 떠 있는 패널(ChatFab) 안에서 쓸 때 카드 테두리 없이 남은 높이를 채운다. */
  embedded?: boolean;
  openHoldings?: boolean;
  data?: DashboardData | null;
}) {
  const storage = `ra-chat:${userId}`;
  const [turns, setTurns] = useState<DisplayTurn[]>([]);
  const [ready, setReady] = useState(false);
  const [draft, setDraft] = useState("");
  const [pending, setPending] = useState(false);
  const [holdingEntry, setHoldingEntry] = useState<"closed" | "open" | "saved">(openHoldings ? "open" : "closed");
  const [error, setError] = useState<string | null>(null);
  const log = useRef<HTMLDivElement>(null);
  const currentData = useRef(data);

  useEffect(() => { currentData.current = data; }, [data]);

  useEffect(() => {
    try {
      const saved = sessionStorage.getItem(storage);
      if (saved) setTurns(JSON.parse(saved));
    } catch {
      /* 무시 */
    }
    setReady(true);
  }, [storage]);
  useEffect(() => {
    if (!ready) return;
    try {
      sessionStorage.setItem(storage, JSON.stringify(turns));
    } catch {
      /* 무시 */
    }
    if (log.current) log.current.scrollTop = log.current.scrollHeight;
  }, [turns, pending, ready, storage]);
  useEffect(() => {
    if (holdingEntry !== "closed" && log.current) log.current.scrollTop = log.current.scrollHeight;
  }, [holdingEntry]);

  async function send(text: string) {
    const content = text.trim().slice(0, 2000);
    if (!content || pending || !ready) return;
    setError(null);
    const next = [...turns, { role: "user" as const, content }].slice(-(MAX_TURNS - 1));
    setTurns(next);
    setDraft("");
    setPending(true);
    const answers = Object.fromEntries(Object.entries(guide).filter(([, v]) => !v.startsWith("__")));
    const result = await chatApi.send(next.map(({ role, content }) => ({ role, content })), answers);
    setPending(false);
    if (result.ok) {
      setTurns([...next, {
        role: "assistant" as const,
        content: result.value.reply,
        chart: chatVisual(content, result.value, currentData.current),
      }].slice(-MAX_TURNS));
    }
    else {
      setTurns(turns);
      setDraft(content);
      setError(ERRORS[result.code] ?? ERRORS.service_unavailable);
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    void send(draft);
  }

  if (!enabled) {
    return (
      <section className={embedded ? "p-5" : "glass rounded-2xl p-6"}>
        <p className="text-[16px] font-medium">로보어드바이저와 채팅</p>
        <p className="mt-2 text-[13px] leading-relaxed text-ink-2">
          로그인하면 내 자산과 엔진 제안을 근거로 궁금한 점에 답해 드려요.
        </p>
        {!loggedIn && (
          <Link href="/login" className="mt-4 inline-block rounded-md bg-ink px-4 py-2.5 text-[13px] font-medium text-bg hover:bg-ink-hover">
            로그인
          </Link>
        )}
      </section>
    );
  }

  return (
    <section
      className={embedded ? "flex min-h-0 flex-1 flex-col" : "glass flex max-h-[min(720px,calc(100dvh-140px))] flex-col rounded-2xl"}
      aria-label="로보어드바이저와 채팅"
    >
      <div ref={log} role="log" aria-label="채팅 기록" className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
        <div className="mx-auto w-full max-w-3xl space-y-5 px-4 py-5 sm:px-6 sm:py-7">
        {turns.length === 0 && holdingEntry === "closed" && (
          <div className="space-y-2 py-3 sm:pb-8 sm:pt-[clamp(2rem,12dvh,9rem)]">
            <p className="text-xl font-medium">내 포트폴리오에서 무엇이 궁금하세요?</p>
            <p className="text-base leading-relaxed text-ink-2">보유 자산과 엔진 제안을 바탕으로 답해요.</p>
            <div className="flex flex-wrap items-start gap-2 pt-3">
              {SUGGESTIONS.map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => send(s)}
                  className="rounded-full border border-line-strong px-3 py-1.5 text-left text-[12px] text-ink-2 hover:border-ink hover:text-ink"
                >
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}
        <AnimatePresence initial={false}>
          {turns.map((turn, i) => (
            <motion.div
              key={i}
              initial={{ opacity: 0, y: 8, filter: "blur(4px)" }}
              animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
              transition={{ duration: 0.4, ease: EASE }}
              className={turn.role === "user" ? "flex justify-end" : "space-y-2"}
            >
              {turn.role === "assistant" && <p className="text-sm font-medium text-ink">로보어드바이저</p>}
              <div
                className={
                  turn.role === "user"
                    ? "max-w-[88%] whitespace-pre-wrap break-words rounded-2xl rounded-br-md bg-ink px-4 py-2.5 text-base leading-relaxed text-bg"
                    : "space-y-1.5 break-words text-base leading-relaxed text-ink-2"
                }
              >
                {turn.role === "user" ? turn.content : render(turn.content)}
              </div>
              {turn.chart && <ChatVisual chart={turn.chart} />}
            </motion.div>
          ))}
        </AnimatePresence>
        {pending && (
          <p className="flex items-center gap-1.5 text-[12px] text-ink-3" aria-label="답변 작성 중">
            {[0, 1, 2].map((d) => (
              <motion.span
                key={d}
                className="size-1.5 rounded-full bg-ink-3"
                animate={{ opacity: [0.2, 1, 0.2] }}
                transition={{ duration: 1, repeat: Infinity, delay: d * 0.15 }}
              />
            ))}
          </p>
        )}
        {error && (
          <p role="alert" className="rounded-md border border-line-strong bg-tint/5 px-3 py-2 text-[12px]">
            {error}
          </p>
        )}
        {holdingEntry === "open" && <HoldingsAssistant onClose={() => setHoldingEntry("closed")} onSaved={() => setHoldingEntry("saved")} />}
        {holdingEntry === "saved" && (
          <div className="rounded-xl border border-line p-3 text-sm">
            <p role="status">보유 자산을 저장했어요. 업데이트된 내역으로 포트폴리오를 살펴볼게요.</p>
            <div className="mt-2 flex flex-wrap gap-2">
              <button type="button" onClick={() => void send("방금 저장한 내 자산 비중과 가장 큰 위험을 알려줘.")} disabled={pending} className="rounded-full border border-line px-3 py-1.5 text-xs text-ink-2 hover:text-ink disabled:opacity-50">내 포트폴리오 분석</button>
              <Link href="/app/portfolio" className="rounded-full border border-line px-3 py-1.5 text-xs text-ink-2 hover:text-ink">저장한 내역 보기</Link>
            </div>
          </div>
        )}
        </div>
      </div>
      <div className="shrink-0 border-t border-line px-3 py-2.5 sm:px-5">
        <div className="mx-auto w-full max-w-3xl">
        {holdingEntry !== "open" && <button type="button" onClick={() => setHoldingEntry("open")} className="rounded-full border border-line px-3 py-1.5 text-sm text-ink-2 hover:bg-tint/[0.08] hover:text-ink">
          보유 자산 입력
        </button>}
      <form onSubmit={submit} className="mt-2 flex items-end gap-2">
        <label htmlFor="chat-input" className="sr-only">
          질문
        </label>
        <textarea
          id="chat-input"
          rows={1}
          value={draft}
          maxLength={2000}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              void send(draft);
            }
          }}
          placeholder="예: 금 비중을 늘리는 이유가 뭐예요?"
          className="max-h-32 min-h-11 min-w-0 flex-1 resize-none rounded-xl border border-line bg-shade/15 px-3 py-2.5 text-base outline-none placeholder:text-ink-4 focus:border-ink-2"
        />
        <button
          type="submit"
          disabled={pending || !draft.trim()}
          className="min-h-11 shrink-0 rounded-xl bg-ink px-4 text-sm font-medium text-bg hover:bg-ink-hover disabled:opacity-40"
        >
          보내기
        </button>
      </form>
      {turns.length > 0 && (
        <button
          type="button"
          onClick={() => {
            setTurns([]);
            setError(null);
          }}
          className="pb-3 text-[11px] text-ink-4 hover:text-ink-2"
        >
          대화 지우기
        </button>
      )}
        </div>
      </div>
    </section>
  );
}
