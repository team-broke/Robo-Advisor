import Link from "next/link";
import type { Metadata } from "next";

import { LogoutButton } from "@/components/auth/LogoutButton";
import { Home } from "@/components/home/Home";
import { Mark } from "@/components/Mark";
import { currentUser } from "@/lib/server-api";

export const metadata: Metadata = { title: "홈 · Robo-Advisor" };
export const dynamic = "force-dynamic";

/**
 * 로그인하면 실제 API 결과를, 로그인하지 않았거나 ?demo=1이면 데모 데이터를 보여준다.
 * NEXT_PUBLIC_DATA_MODE=demo(./scripts/dev.sh demo)면 항상 데모다.
 */
export default async function AppHome({ searchParams }: { searchParams: Promise<{ demo?: string }> }) {
  const [user, params] = await Promise.all([currentUser(), searchParams]);
  const demo = !user || params.demo === "1" || process.env.NEXT_PUBLIC_DATA_MODE === "demo";

  return (
    <div className="mx-auto min-h-dvh max-w-[1200px] px-4 pb-20 sm:px-6">
      <header className="flex items-center justify-between py-6">
        <Link href="/" className="flex items-center gap-2 text-[15px] font-medium">
          <Mark className="size-5" />
          Robo-Advisor
        </Link>
        <div className="flex items-center gap-4 text-[13px] text-ink-2">
          {user ? (
            <>
              <span className="hidden sm:inline">{user.name}님</span>
              <LogoutButton />
            </>
          ) : (
            <>
              <Link href="/signup" className="hover:text-ink">
                회원가입
              </Link>
              <Link href="/login" className="rounded-md bg-ink px-3 py-1.5 font-medium text-bg hover:bg-white">
                로그인
              </Link>
            </>
          )}
        </div>
      </header>

      {demo && (
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-line px-4 py-3 text-[13px]">
          <p className="text-ink-2">
            <span className="mr-2 rounded border border-line-strong px-1.5 py-0.5 text-[11px] text-ink">데모</span>
            예시 데이터로 보여드리는 화면이에요. 실제 모델 결과가 아니에요.
          </p>
          {user && process.env.NEXT_PUBLIC_DATA_MODE !== "demo" && (
            <Link href="/app" className="text-ink-2 hover:text-ink">
              데모 끄기
            </Link>
          )}
        </div>
      )}

      <Home demo={demo} profile={(user?.profile as { answers?: Record<string, number> } | null) ?? null} />
    </div>
  );
}
