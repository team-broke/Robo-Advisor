"use client";

import { animate, motion, useInView } from "motion/react";
import { ReactNode, useEffect, useId, useRef, useState } from "react";

import { useReducedMotionSafe } from "@/lib/motion";

export const EASE = [0.22, 1, 0.36, 1] as const;

/**
 * 블러·투명도·살짝 위에서 등장. reduced-motion이면 즉시 표시.
 * 마크업은 항상 같게 두고(하이드레이션 일치) 움직임 줄이기에서는 전환 시간만 0으로 한다.
 */
export function BlurIn({
  children,
  delay = 0,
  className,
  as = "div",
}: {
  children: ReactNode;
  delay?: number;
  className?: string;
  as?: "div" | "span" | "p" | "h1";
}) {
  const reduce = useReducedMotionSafe();
  const Tag = motion[as];
  return (
    <Tag
      className={className}
      initial={{ opacity: 0, filter: "blur(12px)", y: 14 }}
      animate={{ opacity: 1, filter: "blur(0px)", y: 0 }}
      transition={reduce ? { duration: 0 } : { duration: 0.9, delay, ease: EASE }}
    >
      {children}
    </Tag>
  );
}

/** 투명도+짧은 이동. 카드·버튼 등장용. */
export function Rise({
  children,
  delay = 0,
  className,
  inView = false,
}: {
  children: ReactNode;
  delay?: number;
  className?: string;
  inView?: boolean;
}) {
  const reduce = useReducedMotionSafe();
  const target = { opacity: 1, y: 0 };
  return (
    <motion.div
      className={className}
      initial={{ opacity: 0, y: 16 }}
      {...(inView && !reduce ? { whileInView: target, viewport: { once: true, amount: 0.4 } } : { animate: target })}
      transition={reduce ? { duration: 0 } : { duration: 0.7, delay, ease: EASE }}
    >
      {children}
    </motion.div>
  );
}

/** 숫자 카운트업. 보이기 시작할 때 한 번만. */
export function CountUp({
  value,
  format,
  delay = 0,
  className,
}: {
  value: number;
  format: (v: number) => string;
  delay?: number;
  className?: string;
}) {
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: true, amount: 0.6 });
  const reduce = useReducedMotionSafe();
  const [shown, setShown] = useState(reduce ? value : 0);

  useEffect(() => {
    if (reduce) {
      setShown(value);
      return;
    }
    if (!inView) return;
    const controls = animate(0, value, {
      duration: 1.1,
      delay,
      ease: EASE,
      onUpdate: setShown,
    });
    return () => controls.stop();
  }, [inView, reduce, value, delay]);

  return (
    <span ref={ref} className={`tabular ${className ?? ""}`} aria-label={format(value)}>
      <span aria-hidden>{format(shown)}</span>
    </span>
  );
}

/** 스파크라인. 선이 왼쪽부터 그려진다. */
export function Sparkline({
  values,
  width = 260,
  height = 72,
  stretch = false,
  delay = 0,
  className,
}: {
  values: number[];
  width?: number;
  height?: number;
  stretch?: boolean;
  delay?: number;
  className?: string;
}) {
  const reduce = useReducedMotionSafe();
  const fillId = useId();
  const min = Math.min(...values);
  const max = Math.max(...values);
  const step = width / Math.max(1, values.length - 1);
  const y = (v: number) => height - 4 - ((v - min) / (max - min || 1)) * (height - 8);
  const d = values.map((v, i) => `${i === 0 ? "M" : "L"}${(i * step).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const area = `${d} L${width},${height} L0,${height} Z`;
  return (
    <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio={stretch ? "none" : undefined} className={className} role="img" aria-label="누적 수익 추이">
      <defs>
        <linearGradient id={fillId} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stopColor="var(--tint)" stopOpacity="0.16" />
          <stop offset="100%" stopColor="var(--tint)" stopOpacity="0" />
        </linearGradient>
      </defs>
      {stretch ? (
        <>
          {[0.25, 0.5, 0.75].map((level) => (
            <line key={level} x1={0} x2={width} y1={height * level} y2={height * level} stroke="var(--line)" vectorEffect="non-scaling-stroke" />
          ))}
          <path d={area} fill={`url(#${fillId})`} />
          <path d={d} fill="none" stroke="var(--ink)" strokeWidth={2} strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
        </>
      ) : (
        <>
          <motion.path
            d={area}
            fill={`url(#${fillId})`}
            initial={reduce ? false : { opacity: 0 }}
            whileInView={{ opacity: 1 }}
            viewport={{ once: true }}
            transition={{ duration: 0.8, delay: delay + 0.6 }}
          />
          <motion.path
            d={d}
            fill="none"
            stroke="var(--ink)"
            strokeWidth={1.4}
            strokeLinejoin="round"
            initial={reduce ? false : { pathLength: 0 }}
            whileInView={{ pathLength: 1 }}
            viewport={{ once: true }}
            transition={{ duration: 1.4, delay, ease: EASE }}
          />
        </>
      )}
    </svg>
  );
}

/** 왼쪽부터 마스크로 드러나는 문장. */
export function MaskReveal({ children, className }: { children: ReactNode; className?: string }) {
  const reduce = useReducedMotionSafe();
  const shown = { clipPath: "inset(0 0% 0 0)" };
  return (
    <motion.p
      className={className}
      initial={{ clipPath: "inset(0 100% 0 0)" }}
      {...(reduce ? { animate: shown } : { whileInView: shown, viewport: { once: true, amount: 0.8 } })}
      transition={reduce ? { duration: 0 } : { duration: 1.4, ease: EASE }}
    >
      {children}
    </motion.p>
  );
}

/** 사실만 흘려보내는 marquee. 버튼·hover·focus로 멈춘다. */
export function Marquee({ items, label }: { items: string[]; label: string }) {
  const [paused, setPaused] = useState(false);
  const row = (hidden: boolean) => (
    <ul className="flex shrink-0 items-center gap-10 pr-10" aria-hidden={hidden || undefined}>
      {items.map((item) => (
        <li key={item} className="whitespace-nowrap text-[15px] text-ink-3">
          {item}
        </li>
      ))}
    </ul>
  );
  return (
    <div className="marquee" data-paused={paused}>
      <div className="mb-4 flex items-center justify-center gap-3">
        <p className="label text-ink-4">{label}</p>
        <button
          type="button"
          onClick={() => setPaused((p) => !p)}
          className="rounded px-1.5 text-[11px] text-ink-4 underline-offset-2 hover:text-ink-2 hover:underline"
          aria-pressed={paused}
        >
          {paused ? "재생" : "일시정지"}
        </button>
      </div>
      <div className="marquee-mask overflow-hidden">
        <div className="marquee-track flex w-max">
          {row(false)}
          {row(true)}
        </div>
      </div>
    </div>
  );
}
