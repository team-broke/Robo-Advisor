"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { type ReactNode, useEffect, useState } from "react";

import { Mark } from "@/components/Mark";
import { LogoutButton } from "@/components/auth/LogoutButton";

const pages = [
  { href: "/app", label: "개요", icon: "M3 10.5 10 4l7 6.5V17H3Z M8 17v-5h4v5" },
  { href: "/app/performance", label: "성과·위험", icon: "M3 3v14h14 M6 13l3-4 3 2 5-6" },
  { href: "/app/research", label: "뉴스·공시", icon: "M5 3h10v14H5z M8 7h4 M8 10h4 M8 13h3" },
  { href: "/app/chat", label: "채팅", icon: "M4 4h12v9H9l-4 3v-3H4z M7 8h6" },
  { href: "/app/portfolio", label: "내 자산", icon: "M3 7h14v10H3z M5 7V4h10v3 M13 12h2" },
  { href: "/app/account", label: "내 정보", icon: "M13 7a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z M4 17v-1a4 4 0 0 1 4-4h4a4 4 0 0 1 4 4v1" },
];

const navItem = "app-nav-item rounded-lg text-ink-2 transition-colors hover:bg-tint/[0.05] hover:text-ink aria-[current=page]:bg-tint/[0.09] aria-[current=page]:font-medium aria-[current=page]:text-ink";

function Icon({ path }: { path: string }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 20 20" className="size-[18px] shrink-0" fill="none" stroke="currentColor" strokeWidth="1.45" strokeLinecap="round" strokeLinejoin="round">
      <path d={path} />
    </svg>
  );
}

export function AppShell({ name, children }: { name: string; children: ReactNode }) {
  const path = usePathname();
  const [collapsed, setCollapsed] = useState(false);

  useEffect(() => {
    try {
      setCollapsed(localStorage.getItem("ra-sidebar-collapsed") === "true");
    } catch {
      // The control still works when storage is disabled.
    }
  }, []);

  function toggleSidebar() {
    const next = !collapsed;
    setCollapsed(next);
    try {
      localStorage.setItem("ra-sidebar-collapsed", String(next));
    } catch {
      // The preference only lasts for this session when storage is disabled.
    }
  }

  const toggleLabel = collapsed ? "사이드바 펼치기" : "사이드바 접기";

  return (
    <div className={`grid h-dvh grid-rows-[auto_minmax(0,1fr)_auto] overflow-hidden lg:grid-rows-1 lg:transition-[grid-template-columns] lg:duration-200 motion-reduce:transition-none ${collapsed ? "lg:grid-cols-[64px_minmax(0,1fr)]" : "lg:grid-cols-[208px_minmax(0,1fr)]"}`}>
      <aside className={`glass hidden min-h-0 min-w-0 flex-col border-r border-line py-4 lg:flex ${collapsed ? "px-2" : "px-3.5"}`}>
        <div className={`flex shrink-0 items-center gap-1 ${collapsed ? "justify-center" : "justify-between"}`}>
          {!collapsed && <Link href="/app" className="flex min-w-0 items-center gap-2 px-1.5 py-2 text-sm font-medium">
            <Mark className="size-5 shrink-0" /><span className="truncate">Robo-Advisor</span>
          </Link>}
          <button type="button" aria-label={toggleLabel} title={toggleLabel} aria-expanded={!collapsed} aria-controls="app-sidebar-menu"
            className={`${navItem} grid size-9 shrink-0 place-items-center border border-line`} onClick={toggleSidebar}>
            <Icon path={`M3 4h14v12H3z M7 4v12 ${collapsed ? "m4-9 2.5 3-2.5 3" : "m6-9-2.5 3 2.5 3"}`} />
          </button>
        </div>
        <nav id="app-sidebar-menu" aria-label="앱" className="mt-5 flex min-h-0 flex-1 flex-col gap-1 overflow-auto">
          {pages.map(({ href, label, icon }) => (
            <Link key={href} href={href} title={collapsed ? label : undefined} aria-current={path === href ? "page" : undefined}
              className={`${navItem} flex min-h-11 shrink-0 items-center text-sm ${collapsed ? "justify-center px-1" : "gap-2.5 px-2.5"}`}>
              <Icon path={icon} />
              <span className={collapsed ? "sr-only" : "truncate"}>{label}</span>
            </Link>
          ))}
        </nav>
        <div className={`flex shrink-0 items-center gap-2 border-t border-line px-1.5 pt-4 text-sm text-ink-2 ${collapsed ? "justify-center" : "justify-between"}`}>
          {!collapsed && <span className="truncate">{name}님</span>}
          <LogoutButton icon={collapsed ? <Icon path="M9 4H4v12h5 M8 10h9m-3-3 3 3-3 3" /> : undefined} />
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
      <nav aria-label="앱 모바일 메뉴" className="glass grid grid-cols-6 items-center gap-0.5 border-t border-line px-1 pt-1 pb-[max(0.25rem,env(safe-area-inset-bottom))] lg:hidden">
        {pages.map(({ href, label, icon }) => (
          <Link key={href} href={href} aria-current={path === href ? "page" : undefined}
            className={`${navItem} flex min-h-11 min-w-0 flex-col items-center justify-center gap-0.5 whitespace-nowrap text-center text-[10px] sm:text-xs`}>
            <Icon path={icon} />
            {label}
          </Link>
        ))}
      </nav>
    </div>
  );
}
