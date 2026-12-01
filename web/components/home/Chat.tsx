"use client";

import Link from "next/link";
import { AnimatePresence, motion } from "motion/react";
import { FormEvent, Fragment, ReactNode, useEffect, useRef, useState } from "react";

import { EASE } from "@/components/motion/primitives";
import { type ChatTurn, chatApi } from "@/lib/source";

const STORAGE = "ra-chat";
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
    const body = line.replace(/^\s*[-•*]\s+/, "");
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

/** 로보어드바이저 대화. 근거는 서버가 붙이고(보유 비중·엔진 제안), 여기서는 질문과 가이드 답만 보낸다. */
export function Chat({
  enabled,
  loggedIn,
  guide,
  embedded = false,
}: {
  enabled: boolean;
  loggedIn: boolean;
  guide: Record<string, string>;
  /** 떠 있는 패널(ChatFab) 안에서 쓸 때 카드 테두리 없이 남은 높이를 채운다. */
  embedded?: boolean;
}) {
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [draft, setDraft] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => {
    try {
      const saved = sessionStorage.getItem(STORAGE);
      if (saved) setTurns(JSON.parse(saved));
    } catch {
      /* 무시 */
    }
  }, []);
  useEffect(() => {
    try {
      sessionStorage.setItem(STORAGE, JSON.stringify(turns));
    } catch {
      /* 무시 */
    }
    end.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [turns, pending]);

  async function send(text: string) {
    const content = text.trim().slice(0, 2000);
    if (!content || pending) return;
    setError(null);
    const next = [...turns, { role: "user" as const, content }].slice(-MAX_TURNS);
    setTurns(next);
    setDraft("");
    setPending(true);
    const answers = Object.fromEntries(Object.entries(guide).filter(([, v]) => !v.startsWith("__")));
    const result = await chatApi.send(next, answers);
    setPending(false);
    if (result.ok) setTurns([...next, { role: "assistant" as const, content: result.value.reply }].slice(-MAX_TURNS));
    else setError(ERRORS[result.code] ?? ERRORS.service_unavailable);
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    void send(draft);
  }

  if (!enabled) {
    return (
      <section className={embedded ? "p-5" : "glass rounded-2xl p-6"}>
        <p className="text-[16px] font-medium">로보어드바이저와 대화</p>
        <p className="mt-2 text-[13px] leading-relaxed text-ink-2">
          {loggedIn
            ? "데모에서는 대화를 쓸 수 없어요. 데모를 끄면 내 자산과 엔진 제안을 근거로 답해 드려요."
            : "로그인하면 내 자산과 엔진 제안을 근거로 궁금한 점에 답해 드려요."}
        </p>
        {!loggedIn && (
          <Link href="/login" className="mt-4 inline-block rounded-md bg-ink px-4 py-2.5 text-[13px] font-medium text-bg hover:bg-white">
            로그인
          </Link>
        )}
      </section>
    );
  }

  return (
    <section
      className={embedded ? "flex min-h-0 flex-1 flex-col" : "glass flex max-h-[min(720px,calc(100dvh-140px))] flex-col rounded-2xl"}
      aria-label="로보어드바이저와 대화"
    >
      <div className="flex-1 space-y-4 overflow-y-auto p-5" aria-live="polite">
        {turns.length === 0 && (
          <div>
            <p className="text-[15px] font-medium">무엇이든 물어보세요</p>
            <p className="mt-1.5 text-[12px] leading-relaxed text-ink-3">
              내 보유 비중과 엔진 제안만 근거로 답해요. 비중을 바꾸거나 매매하지 않고, 투자 권유가 아니에요.
            </p>
            <div className="mt-4 flex flex-col items-start gap-2">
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
              className={turn.role === "user" ? "flex justify-end" : ""}
            >
              <div
                className={
                  turn.role === "user"
                    ? "max-w-[85%] rounded-2xl rounded-br-md bg-ink px-3.5 py-2 text-[13px] text-bg"
                    : "space-y-1 text-[13px] leading-relaxed text-ink-2"
                }
              >
                {turn.role === "user" ? turn.content : render(turn.content)}
              </div>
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
          <p role="alert" className="rounded-md border border-line-strong bg-white/5 px-3 py-2 text-[12px]">
            {error}
          </p>
        )}
        <div ref={end} />
      </div>
      <form onSubmit={submit} className="flex gap-2 border-t border-line p-3">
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
          className="max-h-32 min-w-0 flex-1 resize-none rounded-md border border-line bg-black/30 px-3 py-2 text-[13px] outline-none placeholder:text-ink-4 focus:border-ink-2"
        />
        <button
          type="submit"
          disabled={pending || !draft.trim()}
          className="rounded-md bg-ink px-3.5 text-[13px] font-medium text-bg hover:bg-white disabled:opacity-40"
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
    </section>
  );
}
