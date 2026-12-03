"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { type ReactNode } from "react";

import { Mark } from "@/components/Mark";
import { LogoutButton } from "@/components/auth/LogoutButton";

const pages = [
  { href: "/app", label: "개요" },
  { href: "/app/research", label: "뉴스·공시" },
  { href: "/app/chat", label: "채팅" },
  { href: "/app/portfolio", label: "내 자산" },
  { href: "/app/account", label: "내 정보" },
];

const navItem = "app-nav-item rounded-lg text-ink-2 transition-colors hover:bg-tint/[0.05] hover:text-ink aria-[current=page]:bg-tint/[0.09] aria-[current=page]:font-medium aria-[current=page]:text-ink";

export function AppShell({ name, children }: { name: string; children: ReactNode }) {
  const path = usePathname();
  return (
    <div className="grid h-dvh grid-rows-[auto_minmax(0,1fr)_auto] overflow-hidden lg:grid-cols-[208px_minmax(0,1fr)] lg:grid-rows-1">
      <aside className="glass hidden min-h-0 flex-col border-r border-line px-4 py-5 lg:flex">
        <Link href="/app" className="flex shrink-0 items-center gap-2.5 px-2 py-2 text-[15px] font-medium">
          <Mark className="size-5" /> Robo-Advisor
        </Link>
        <nav aria-label="앱" className="mt-7 flex min-h-0 flex-1 flex-col gap-1 overflow-auto">
          {pages.map(({ href, label }) => (
            <Link key={href} href={href} aria-current={path === href ? "page" : undefined} className={`${navItem} px-3 py-2.5 text-[15px]`}>
              {label}
            </Link>
          ))}
        </nav>
        <div className="flex shrink-0 items-center justify-between gap-2 border-t border-line px-2 pt-4 text-sm text-ink-2">
          <span className="truncate">{name}님</span>
          <LogoutButton />
        </div>
      </aside>

      <header className="glass flex items-center justify-between gap-3 border-b border-line px-4 py-2.5 lg:hidden">
        <Link href="/app" className="flex items-center gap-2 text-sm font-medium">
          <Mark className="size-5" /> Robo-Advisor
        </Link>
        <div className="flex items-center gap-3 text-xs text-ink-2">
          <span className="max-w-24 truncate">{name}님</span>
          <LogoutButton />
        </div>
      </header>
      <main id="app-content" className="mx-auto flex w-full min-w-0 max-w-[1560px] min-h-0 flex-col overflow-hidden px-3 py-3 sm:px-5 sm:py-4 xl:px-7 xl:py-5">
        {children}
      </main>
      <nav aria-label="앱 모바일 메뉴" className="glass grid grid-cols-5 items-center gap-0.5 border-t border-line px-1 pt-1 pb-[max(0.25rem,env(safe-area-inset-bottom))] lg:hidden">
        {pages.map(({ href, label }) => (
          <Link key={href} href={href} aria-current={path === href ? "page" : undefined} className={`${navItem} whitespace-nowrap px-0.5 py-2.5 text-center text-xs`}>
            {label}
          </Link>
        ))}
      </nav>
    </div>
  );
}
