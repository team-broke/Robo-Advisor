import Link from "next/link";

import { LogoutButton } from "@/components/auth/LogoutButton";
import { Mark } from "@/components/Mark";
import { ThemeToggle } from "@/components/ThemeToggle";
import type { User } from "@/lib/server-api";

/** 로그인 후 화면 공통 머리글. */
export function AppHeader({ user, active }: { user: User | null; active: "home" | "portfolio" | "account" }) {
  const tab = (href: string, label: string, key: typeof active) => (
    <Link
      href={href}
      aria-current={active === key ? "page" : undefined}
      className={`rounded-md px-2.5 py-1.5 ${active === key ? "bg-tint/[0.07] text-ink" : "text-ink-2 hover:text-ink"}`}
    >
      {label}
    </Link>
  );
  return (
    <header className="flex items-center justify-between gap-4 py-6">
      <div className="flex items-center gap-5">
        <Link href="/" className="flex items-center gap-2 text-[15px] font-medium">
          <Mark className="size-5" />
          <span className="hidden sm:inline">Robo-Advisor</span>
        </Link>
        <nav aria-label="앱" className="flex gap-1 text-[13px]">
          {tab("/app", "홈", "home")}
          {user && tab("/app/portfolio", "내 자산", "portfolio")}
          {user && tab("/app/account", "내 정보", "account")}
        </nav>
      </div>
      <div className="flex items-center gap-4 text-[13px] text-ink-2">
        <ThemeToggle className="hidden sm:flex" />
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
            <Link href="/login" className="rounded-md bg-ink px-3 py-1.5 font-medium text-bg hover:bg-ink-hover">
              로그인
            </Link>
          </>
        )}
      </div>
    </header>
  );
}
