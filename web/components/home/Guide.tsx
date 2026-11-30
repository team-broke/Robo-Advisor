"use client";

import { AnimatePresence, motion } from "motion/react";
import { FormEvent, useState } from "react";

import { EASE } from "@/components/motion/primitives";
import { Answers, FREE, Row, SKIP, answerLabel, confirmation, drift, nextQuestion } from "@/lib/advisor";

const SHORT: Record<string, string> = {
  horizon: "쓸 시점",
  loss: "15% 하락 시",
  compare: "비교",
  drift: "벗어난 자산",
};

/** 오른쪽 가이드: 한 번에 하나씩 묻고, 답하면 그 답을 어떻게 쓰는지 바로 알려준다. */
export function Guide({
  answers,
  notes,
  last,
  rows,
  ready,
  onAnswer,
  onUndo,
}: {
  answers: Answers;
  notes: Record<string, string>;
  last: string | null;
  rows: Row[] | null;
  ready: boolean;
  onAnswer: (key: string, value: string, note?: string) => void;
  onUndo: (key: string) => void;
}) {
  const question = ready ? nextQuestion(answers, { hasProposal: !!rows, drifted: rows ? drift(rows) : null }) : null;
  const message = last ? confirmation(last, answers[last]) : null;
  const answered = Object.entries(answers).filter(([key]) => key in SHORT);
  const [free, setFree] = useState("");

  function submitFree(event: FormEvent) {
    event.preventDefault();
    const text = free.trim();
    if (!text || !question) return;
    onAnswer(question.key, FREE, text.slice(0, 200));
    setFree("");
  }

  return (
    <section className="glass rounded-2xl p-6">
      <p className="flex items-center gap-2 text-[12px] text-ink-2">
        <span aria-hidden className="relative flex size-2">
          <span className="absolute inline-flex size-full animate-ping rounded-full bg-ink/40 motion-reduce:animate-none" />
          <span className="relative inline-flex size-2 rounded-full bg-ink" />
        </span>
        가이드
      </p>

      <div aria-live="polite">
        <AnimatePresence mode="wait">
          {message && (
            <motion.p
              key={`msg-${last}-${answers[last ?? ""]}`}
              initial={{ opacity: 0, filter: "blur(6px)" }}
              animate={{ opacity: 1, filter: "blur(0px)" }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.5, ease: EASE }}
              className="mt-4 rounded-md bg-white/[0.05] px-3 py-2.5 text-[13px] leading-relaxed text-ink-2"
            >
              {message}
            </motion.p>
          )}
        </AnimatePresence>
      </div>

      <AnimatePresence mode="wait">
        <motion.div
          key={ready ? (question?.key ?? "done") : "loading"}
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -12 }}
          transition={{ duration: 0.45, ease: EASE }}
          className="mt-5"
        >
          {!ready ? (
            <p className="text-[14px] text-ink-3">포트폴리오를 불러오는 중이에요…</p>
          ) : question === null ? (
            <>
              <p className="text-[18px] font-medium leading-snug">필요한 건 다 여쭤봤어요.</p>
              <p className="mt-2 text-[13px] text-ink-2">
                조정 이유가 궁금하면 ‘왜 이렇게 제안했나요?’를 펼쳐 보세요.
              </p>
            </>
          ) : (
            <>
              <p className="text-[18px] font-medium leading-snug">{question.text}</p>
              <p className="mt-2 text-[13px] text-ink-2">{question.hint}</p>
              <div className="mt-5 flex flex-wrap gap-2" role="group" aria-label={question.text}>
                {question.choices.map((choice) => (
                  <button
                    key={choice.value}
                    type="button"
                    onClick={() => onAnswer(question.key, choice.value)}
                    className="rounded-full border border-line-strong px-3.5 py-2 text-[13px] transition-colors hover:border-ink hover:bg-white/5"
                  >
                    {choice.label}
                  </button>
                ))}
              </div>
              <form onSubmit={submitFree} className="mt-4 flex gap-2">
                <label className="sr-only" htmlFor={`free-${question.key}`}>
                  직접 답하기
                </label>
                <input
                  id={`free-${question.key}`}
                  value={free}
                  onChange={(e) => setFree(e.target.value)}
                  maxLength={200}
                  placeholder="직접 적어도 돼요"
                  className="min-w-0 flex-1 rounded-md border border-line bg-black/30 px-3 py-2 text-[13px] outline-none placeholder:text-ink-4 focus:border-ink-2"
                />
                <button type="submit" className="rounded-md border border-line px-3 text-[13px] text-ink-2 hover:text-ink">
                  보내기
                </button>
              </form>
              <button
                type="button"
                onClick={() => onAnswer(question.key, SKIP)}
                className="mt-3 text-[12px] text-ink-3 hover:text-ink"
              >
                건너뛰기
              </button>
            </>
          )}
        </motion.div>
      </AnimatePresence>

      {answered.length > 0 && (
        <details className="mt-6 border-t border-line pt-4 text-[13px]">
          <summary className="cursor-pointer text-ink-2 hover:text-ink">내 답변 {answered.length}개</summary>
          <ul className="mt-3 space-y-2">
            {answered.map(([key, value]) => (
              <li key={key} className="flex items-center justify-between gap-3">
                <span className="text-ink-2">
                  {SHORT[key]} ·{" "}
                  <b className="font-medium text-ink">
                    {value === SKIP ? "건너뜀" : value === FREE ? "직접 입력" : answerLabel(key, value)}
                  </b>
                  {value === FREE && notes[key] && <span className="block text-[12px] text-ink-3">“{notes[key]}”</span>}
                </span>
                <button type="button" onClick={() => onUndo(key)} className="shrink-0 text-[12px] text-ink-3 hover:text-ink">
                  바꾸기
                </button>
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
