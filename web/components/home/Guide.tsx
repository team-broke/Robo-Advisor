"use client";

import { AnimatePresence, motion } from "motion/react";
import { FormEvent, useState } from "react";

import { EASE } from "@/components/motion/primitives";
import { type Answers, FREE, type Question, SKIP, answerLabel, confirmation } from "@/lib/advisor";

const SHORT: Record<string, string> = {
  horizon: "쓸 시점",
  loss: "15% 하락 시",
  compare: "비교",
  drift: "벗어난 자산",
};

/**
 * 가이드: 남은 질문이 있을 때만 카드로 보이고, 다 답하면 접혀서 한 줄 요약(답 칩)만 남는다.
 * 답은 비중 계산에 쓰이지 않고 '감수할 점' 설명에만 쓰인다.
 */
export function Guide({
  question,
  answers,
  last,
  onAnswer,
  onUndo,
}: {
  question: Question | null;
  answers: Answers;
  last: string | null;
  onAnswer: (key: string, value: string, note?: string) => void;
  onUndo: (key: string) => void;
}) {
  const answered = Object.entries(answers).filter(([key]) => key in SHORT);
  const message = last ? confirmation(last, answers[last]) : null;

  return (
    <AnimatePresence mode="popLayout" initial={false}>
      {question ? (
        <QuestionCard key={question.key} question={question} step={answered.length + 1} message={message} onAnswer={onAnswer} />
      ) : answered.length > 0 ? (
        <motion.div
          key="answers"
          layout
          initial={{ opacity: 0, y: -6 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.45, ease: EASE }}
          className="flex flex-wrap items-center gap-2 text-[12px]"
          aria-label="내 답변"
        >
          <span className="text-ink-3">내 답변</span>
          {answered.map(([key, value]) => (
            <button
              key={key}
              type="button"
              onClick={() => onUndo(key)}
              title="눌러서 다시 답하기"
              className="group rounded-full border border-line px-2.5 py-1 text-ink-2 transition-colors hover:border-ink-2 hover:text-ink"
            >
              {SHORT[key]} · {value === SKIP ? "건너뜀" : value === FREE ? "직접 입력" : answerLabel(key, value)}
              <span aria-hidden className="ml-1 text-ink-4 group-hover:text-ink-2">
                ↺
              </span>
            </button>
          ))}
        </motion.div>
      ) : null}
    </AnimatePresence>
  );
}

function QuestionCard({
  question,
  step,
  message,
  onAnswer,
}: {
  question: Question;
  step: number;
  message: string | null;
  onAnswer: (key: string, value: string, note?: string) => void;
}) {
  const [free, setFree] = useState("");
  const [writing, setWriting] = useState(false);

  function submit(event: FormEvent) {
    event.preventDefault();
    const text = free.trim();
    if (text) onAnswer(question.key, FREE, text.slice(0, 200));
  }

  return (
    <motion.section
      layout
      initial={{ opacity: 0, y: 12, filter: "blur(6px)" }}
      animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
      exit={{ opacity: 0, y: -12, height: 0, marginBottom: 0, filter: "blur(4px)" }}
      transition={{ duration: 0.5, ease: EASE }}
      className="glass overflow-hidden rounded-2xl p-5 sm:p-6"
      aria-label="가이드 질문"
    >
      <div className="flex items-center justify-between gap-3 text-[12px] text-ink-3">
        <span className="flex items-center gap-2">
          <span aria-hidden className="relative flex size-2">
            <span className="absolute inline-flex size-full animate-ping rounded-full bg-ink/40 motion-reduce:animate-none" />
            <span className="relative inline-flex size-2 rounded-full bg-ink" />
          </span>
          가이드 · 질문 {step}
        </span>
        {message && <span className="hidden truncate text-ink-3 sm:block" aria-live="polite">{message}</span>}
      </div>
      <div className="mt-3 flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
        <div className="min-w-0">
          <p className="text-[17px] font-medium leading-snug">{question.text}</p>
          <p className="mt-1 text-[13px] text-ink-2">{question.hint}</p>
        </div>
        <div className="flex shrink-0 flex-wrap gap-2" role="group" aria-label={question.text}>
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
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-4 text-[12px] text-ink-3">
        <button type="button" onClick={() => setWriting((w) => !w)} className="hover:text-ink">
          직접 적기
        </button>
        <button type="button" onClick={() => onAnswer(question.key, SKIP)} className="hover:text-ink">
          건너뛰기
        </button>
      </div>
      {writing && (
        <form onSubmit={submit} className="mt-3 flex gap-2">
          <label htmlFor={`free-${question.key}`} className="sr-only">
            직접 답하기
          </label>
          <input
            id={`free-${question.key}`}
            value={free}
            onChange={(e) => setFree(e.target.value)}
            maxLength={200}
            autoFocus
            placeholder="메모로만 남고 비중에는 반영되지 않아요"
            className="min-w-0 flex-1 rounded-md border border-line bg-black/30 px-3 py-2 text-[13px] outline-none placeholder:text-ink-4 focus:border-ink-2"
          />
          <button type="submit" className="rounded-md border border-line px-3 text-[13px] text-ink-2 hover:text-ink">
            보내기
          </button>
        </form>
      )}
    </motion.section>
  );
}
