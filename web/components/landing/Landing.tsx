"use client";

import Link from "next/link";
import { MotionValue, motion, useScroll, useTransform } from "motion/react";
import { type ReactNode, useEffect, useRef, useState } from "react";

import {
  AllocationCard,
  CompareCard,
  ContributionCard,
  DigestCard,
  SnapshotProvider,
  StrategyCard,
  TrendCard,
} from "@/components/landing/cards";
import { Mark } from "@/components/Mark";
import { BlurIn, MaskReveal, Marquee, Rise } from "@/components/motion/primitives";
import { useReducedMotionSafe } from "@/lib/motion";
import type { EngineSnapshot } from "@/lib/server-api";

const FACTS = [
  "12개 자산 ETF",
  "PPO 강화학습 자산배분",
  "SHAP 기여도 설명",
  "MVO·동일가중 대비 백테스트",
  "월말 리밸런싱 점검",
  "낙폭 15% 초과 시 학습 에피소드 종료",
];

const HEADLINE = ["지금 비중을 바꿔야 할지,", "이유와 함께", "먼저 물어보고 알려드려요"];
const CLOSING = "자산 열두 개, 근거 하나하나, 판단은 한 줄로";

function Nav() {
  return (
    <header className="flex items-center justify-between gap-6">
      <Link href="/" className="flex items-center gap-2.5 text-[17px] font-medium tracking-tight">
        <Mark className="size-6" />
        Robo-Advisor
      </Link>
      <nav aria-label="주요" className="hidden items-center gap-8 text-[13px] text-ink-2 md:flex">
        <a href="#how" className="hover:text-ink">
          작동 방식
        </a>
        <a href="#limits" className="hover:text-ink">
          근거와 한계
        </a>
        <Link href="/login" className="hover:text-ink">
          로그인
        </Link>
      </nav>
      <div className="flex items-center gap-3">
        <Link
          href="/app"
          className="rounded-md bg-ink px-3.5 py-2 text-[13px] font-medium text-bg transition-colors hover:bg-ink-hover"
        >
          시작하기
        </Link>
      </div>
    </header>
  );
}

function HeroCopy() {
  return (
    <div className="mx-auto flex max-w-[680px] flex-col items-center text-center">
      <BlurIn delay={0.15}>
        <p className="rounded bg-tint/[0.06] px-2.5 py-1.5 text-[11px] tracking-[0.08em] text-ink-2">
          PPO 자산배분 엔진 · 12개 자산
        </p>
      </BlurIn>
      <h1 className="mt-7 text-[clamp(34px,3.9vw,58px)] font-medium leading-[1.14] tracking-[-0.02em]">
        {HEADLINE.map((line, i) => (
          <BlurIn key={line} as="span" delay={0.35 + i * 0.12} className={`block headline-line-${i + 1}`}>
            {line}
          </BlurIn>
        ))}
      </h1>
      <BlurIn delay={0.8} as="p" className="mt-6 max-w-[440px] text-[15px] leading-relaxed text-ink-2">
        자산배분 엔진의 제안을 지금 비중과 나란히 비교하고, 바꾸면 감수할 점까지 함께 보여드려요. 결정은 직접
        하세요.
      </BlurIn>
      <Rise delay={1.0} className="mt-9 flex flex-wrap justify-center gap-3">
        <Link
          href="/app"
          className="rounded-md bg-ink px-5 py-3 text-[14px] font-medium text-bg transition-colors hover:bg-ink-hover"
        >
          시작하기
        </Link>
        <Link
          href="/login"
          className="rounded-md border border-line-strong px-5 py-3 text-[14px] text-ink transition-colors hover:bg-tint/5"
        >
          로그인
        </Link>
      </Rise>
    </div>
  );
}

function PanelCaption() {
  return (
    <div className="text-center">
      <p className="text-[19px] font-medium tracking-tight">비중이 벗어나면 먼저 알려드려요</p>
      <p className="mx-auto mt-2 max-w-[280px] text-[13px] leading-relaxed text-ink">
        현재 비중과 엔진 제안을 나란히 — 바꿀지는 직접 정해요
      </p>
    </div>
  );
}

function Bento() {
  return (
    <div className="grid gap-3 lg:grid-cols-3">
      <div className="space-y-3">
        <AllocationCard />
        <TrendCard />
      </div>
      <div className="space-y-3">
        <CompareCard />
        <StrategyCard />
      </div>
      <div className="space-y-3">
        <DigestCard />
        <ContributionCard />
      </div>
    </div>
  );
}

/** 데스크톱: 스크롤에 따라 그레인 패널이 전체로 넓어지며 벤토 미리보기가 펼쳐진다. */
function ExpandingHero() {
  const ref = useRef<HTMLElement>(null);
  const { scrollYProgress: p } = useScroll({ target: ref, offset: ["start start", "end end"] });

  const clip = useTransform(p, [0, 0.4], [62, 0], { clamp: true });
  const clipPath = useTransform(clip, (left) => `inset(12px 12px 12px calc(${left}% + 12px) round 18px)`);
  const heroOpacity = useTransform(p, [0.02, 0.22], [1, 0]);
  const heroBlur = useTransform(p, [0.02, 0.22], ["blur(0px)", "blur(10px)"]);
  const heroCardsOpacity = useTransform(p, [0.12, 0.3], [1, 0]);
  const heroCardsY = useTransform(p, [0.12, 0.3], [0, -24]);
  const bentoOpacity = useTransform(p, [0.34, 0.52], [0, 1]);
  const bentoScale = useTransform(p, [0.34, 0.56], [0.96, 1]);
  const reveal = useTransform(p, [0.55, 0.85], [100, 0]);
  const closingClip = useTransform(reveal, (r) => `inset(0 ${r}% 0 0)`);
  const navInk = useTransform(p, [0.3, 0.45], [0, 1]);

  return (
    <section ref={ref} className="relative h-[320vh]" aria-label="소개">
      <div className="sticky top-0 h-screen p-5">
        <div className="relative h-full overflow-hidden rounded-[22px] border border-line bg-frame">
          {/* 왼쪽 히어로 */}
          <motion.div
            style={{ opacity: heroOpacity, filter: heroBlur }}
            className="absolute inset-y-0 left-0 flex w-[62%] flex-col px-10 pb-10 pt-[110px]"
          >
            <div className="flex flex-1 items-center">
              <div className="w-full">
                <HeroCopy />
              </div>
            </div>
            <Marquee items={FACTS} label="이 서비스가 쓰는 것" />
          </motion.div>

          {/* 그레인 패널 */}
          <motion.div style={{ clipPath }} className="grain-panel absolute inset-0">
            <div
              aria-hidden
              className="pointer-events-none absolute inset-x-0 top-0 h-40 bg-gradient-to-b from-shade/45 to-transparent"
            />
            <div
              aria-hidden
              className="pointer-events-none absolute inset-x-0 bottom-0 h-64 bg-gradient-to-t from-shade/70 to-transparent"
            />
            <motion.div
              style={{ opacity: heroCardsOpacity, y: heroCardsY }}
              className="absolute inset-y-0 left-[62%] right-0 flex flex-col items-center justify-center gap-4 px-[3%] pb-5 pt-16"
            >
              <div className="w-full max-w-[320px]">
                <FitToViewport reserve={215}>
                  <div className="space-y-3">
                    <Rise delay={1.1}>
                      <AllocationCard delay={1.2} />
                    </Rise>
                    <Rise delay={1.3}>
                      <TrendCard delay={1.4} />
                    </Rise>
                  </div>
                </FitToViewport>
              </div>
              <PanelCaption />
            </motion.div>

            <motion.div
              style={{ opacity: bentoOpacity, scale: bentoScale }}
              className="absolute inset-0 flex flex-col items-center justify-center gap-[clamp(1rem,4dvh,2.5rem)] px-[7%] pb-8 pt-24"
            >
              <FitToViewport reserve={BENTO_RESERVE}>
                <div className="w-full rounded-[26px] border border-line bg-shade/55 p-3 shadow-2xl backdrop-blur-sm">
                  <Bento />
                </div>
              </FitToViewport>
              <motion.p
                style={{ clipPath: closingClip }}
                className="text-center text-[clamp(26px,2.6vw,38px)] font-medium tracking-tight text-ink"
              >
                {CLOSING}
              </motion.p>
            </motion.div>
          </motion.div>

          {/* 내비게이션은 항상 위 */}
          <div className="absolute inset-x-0 top-0 z-10 px-10 pt-8">
            <NavOverPanel ink={navInk} />
          </div>
        </div>
      </div>
    </section>
  );
}

/**
 * 화면 높이가 낮으면 벤토가 메뉴와 겹치고 마무리 문구가 잘렸다(#220).
 * 비율을 유지한 채 남는 높이에 맞게 줄이고, 줄인 크기만큼만 자리를 차지하게 한다.
 */
const BENTO_RESERVE = 340; // 바깥 여백·메뉴 영역·간격·마무리 문구·아래 여백
const MIN_BENTO_SCALE = 0.55;

function FitToViewport({ reserve, children }: { reserve: number; children: ReactNode }) {
  const inner = useRef<HTMLDivElement>(null);
  const [fit, setFit] = useState<{ scale: number; height: number } | null>(null);
  useEffect(() => {
    const el = inner.current;
    if (!el) return;
    const update = () => {
      const height = el.offsetHeight;
      if (!height) return;
      const available = window.innerHeight - reserve;
      const scale = Math.min(1, Math.max(MIN_BENTO_SCALE, available / height));
      setFit((prev) => (prev && prev.scale === scale && prev.height === height ? prev : { scale, height }));
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(el);
    window.addEventListener("resize", update);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", update);
    };
  }, [reserve]);
  return (
    <div className="w-full max-w-[1080px]" style={fit ? { height: fit.height * fit.scale } : undefined}>
      <div
        ref={inner}
        style={fit ? { transform: `scale(${fit.scale})`, transformOrigin: "top center" } : undefined}
      >
        {children}
      </div>
    </div>
  );
}

function NavOverPanel({ ink }: { ink: MotionValue<number> }) {
  const width = useTransform(ink, [0, 1], ["calc(62% - 40px)", "100%"]);
  return (
    <motion.div style={{ width }}>
      <Nav />
    </motion.div>
  );
}

/** 모바일·reduced-motion: 순서대로 쌓는다. */
function StaticHero() {
  return (
    <section aria-label="소개" className="p-3 sm:p-5">
      <div className="overflow-hidden rounded-[22px] border border-line bg-frame">
        <div className="px-5 pb-10 pt-6 sm:px-10 sm:pt-8">
          <Nav />
          <div className="py-16 sm:py-24">
            <HeroCopy />
          </div>
          <Marquee items={FACTS} label="이 서비스가 쓰는 것" />
        </div>
        <div className="grain-panel relative m-3 rounded-[18px] px-3 py-10 sm:px-6">
          <div className="mb-8">
            <PanelCaption />
          </div>
          <div className="rounded-[22px] border border-line bg-shade/55 p-2.5">
            <Bento />
          </div>
          <MaskReveal className="mt-8 text-center text-[24px] font-medium tracking-tight">{CLOSING}</MaskReveal>
        </div>
      </div>
    </section>
  );
}

const STEPS = [
  {
    title: "먼저 물어봐요",
    body: "돈을 쓸 시점, 15% 하락했을 때의 반응을 한 번에 하나씩 물어요. 답한 질문은 다시 묻지 않아요.",
  },
  {
    title: "나란히 비교해요",
    body: "지금 비중과 엔진 제안을 자산별로 나란히 놓고, 바뀌는 폭을 %p와 ▲▼로 보여드려요.",
  },
  {
    title: "이유와 감수할 점",
    body: "SHAP 기여도, 백테스트, 리스크로 왜 바꾸는지 설명하고, 바꾸면 감수할 점을 함께 적어요.",
  },
];

export function Landing({ snapshot }: { snapshot: EngineSnapshot }) {
  const reduce = useReducedMotionSafe();
  return (
    <SnapshotProvider value={snapshot}>
    <main>
      {reduce ? (
        <StaticHero />
      ) : (
        <>
          <div className="hidden lg:block">
            <ExpandingHero />
          </div>
          <div className="lg:hidden">
            <StaticHero />
          </div>
        </>
      )}

      <section id="how" className="mx-auto max-w-[1120px] scroll-mt-10 px-5 py-24 sm:py-32">
        <p className="label">작동 방식</p>
        <h2 className="mt-4 text-[clamp(26px,3vw,40px)] font-medium tracking-tight">
          결정은 직접, 근거는 한 화면에
        </h2>
        <ol className="mt-12 grid gap-3 md:grid-cols-3">
          {STEPS.map((step, i) => (
            <Rise key={step.title} inView delay={i * 0.08}>
              <li className="glass h-full rounded-2xl p-6">
                <p className="tabular text-[13px] text-ink-3">0{i + 1}</p>
                <p className="mt-6 text-[19px] font-medium">{step.title}</p>
                <p className="mt-3 text-[14px] leading-relaxed text-ink-2">{step.body}</p>
              </li>
            </Rise>
          ))}
        </ol>
      </section>

      <section id="limits" className="mx-auto max-w-[1120px] scroll-mt-10 px-5 pb-24">
        <div className="rounded-2xl border border-line p-6 sm:p-10">
          <p className="label">근거와 한계</p>
          <ul className="mt-6 space-y-3 text-[14px] leading-relaxed text-ink-2">
            <li>비중은 PPO 강화학습 엔진이 과거 시장 데이터로 학습한 결과예요. 미래 수익을 보장하지 않아요.</li>
            <li>가이드 질문의 답은 비중 계산에 쓰이지 않고, 감수할 점을 설명하는 데만 쓰여요.</li>
            <li>이 페이지의 숫자와 차트는 연구용 PPO 엔진이 학습에 쓰지 않은 2025년 구간에서 낸 결과예요. 카드마다 기준일을 표시하고, 원천 가격 데이터는 공개하지 않아요(비상업 학술 연구).</li>
            <li>투자 권유가 아니며, 매매를 대신 실행하지 않아요.</li>
          </ul>
          <div className="mt-10 flex flex-wrap gap-3">
            <Link
              href="/app"
              className="rounded-md bg-ink px-5 py-3 text-[14px] font-medium text-bg transition-colors hover:bg-ink-hover"
            >
              시작하기
            </Link>
            <Link
              href="/signup"
              className="rounded-md border border-line-strong px-5 py-3 text-[14px] transition-colors hover:bg-tint/5"
            >
              회원가입
            </Link>
          </div>
        </div>
        <p className="mt-10 text-center text-[12px] text-ink-4">© Robo-Advisor · team-broke</p>
      </section>
    </main>
    </SnapshotProvider>
  );
}
