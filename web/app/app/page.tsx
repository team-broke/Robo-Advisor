import Link from "next/link";
import type { Metadata } from "next";

import { LogoutButton } from "@/components/auth/LogoutButton";
import { Mark } from "@/components/Mark";
import { currentUser } from "@/lib/server-api";

export const metadata: Metadata = { title: "홈 · Robo-Advisor" };
export const dynamic = "force-dynamic";

/** 홈 흐름(가이드 질문·비교 카드)은 다음 단계에서 dashboard/home.py를 이식한다. */
export default async function AppHome() {
  const user = await currentUser();
  return (
    <main className="mx-auto flex min-h-dvh max-w-[960px] flex-col px-5 py-8">
      <header className="flex items-center justify-between">
        <Link href="/" className="flex items-center gap-2 text-[15px] font-medium">
          <Mark className="size-5" />
          Robo-Advisor
        </Link>
        {user ? (
          <div className="flex items-center gap-4 text-[13px] text-ink-2">
            <span>{user.name}님</span>
            <LogoutButton />
          </div>
        ) : (
          <div className="flex items-center gap-3 text-[13px]">
            <span className="rounded border border-line-strong px-1.5 py-0.5 text-[11px] text-ink-3">데모</span>
            <Link href="/login" className="text-ink-2 hover:text-ink">
              로그인
            </Link>
          </div>
        )}
      </header>
      <section className="glass mt-16 rounded-2xl p-8">
        <p className="label">준비 중</p>
        <h1 className="mt-4 text-[26px] font-medium tracking-tight">
          {user ? `${user.name}님, 홈 화면을 옮기고 있어요` : "데모 홈 화면을 옮기고 있어요"}
        </h1>
        <p className="mt-3 max-w-[520px] text-[14px] leading-relaxed text-ink-2">
          가이드 질문, 현재·제안 비중 비교, &ldquo;왜 이렇게 제안했나요?&rdquo;는 다음 단계에서 이 화면으로
          옮겨요.
        </p>
      </section>
    </main>
  );
}
