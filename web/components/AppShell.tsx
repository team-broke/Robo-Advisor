"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { type ReactNode, useEffect, useState } from "react";

import { Mark } from "@/components/Mark";
import { LogoutButton } from "@/components/auth/LogoutButton";

const pages = [
  { href: "/app", label: "개요" },
  { href: "/app/research", label: "리서치" },
  { href: "/app/chat", label: "대화" },
  { href: "/app/portfolio", label: "내 자산" },
  { href: "/app/account", label: "내 정보" },
];
const sections = [
  { id: "overview-proposal", label: "제안 살펴보기" },
  { id: "overview-performance", label: "성과" },
  { id: "overview-risk", label: "근거와 위험" },
];

const navItem = (active: boolean) =>
  `rounded-lg px-3 py-2.5 text-sm transition-colors ${active ? "bg-tint/[0.08] font-medium text-ink" : "text-ink-2 hover:bg-tint/[0.04] hover:text-ink"}`;

export function AppShell({ name, children }: { name: string; children: ReactNode }) {
  const path = usePathname();
  const [section, setSection] = useState("");

  useEffect(() => {
    if (path !== "/app") return;
    // Dashboard cards arrive from the API after the route mounts.
    const update = () => {
      const visible = sections.filter(({ id }) => (document.getElementById(id)?.getBoundingClientRect().top ?? Infinity) <= 160);
      setSection(visible.at(-1)?.id ?? "");
    };
    const resize = new ResizeObserver(update);
    resize.observe(document.getElementById("app-content") ?? document.body);
    window.addEventListener("scroll", update, { passive: true });
    update();
    return () => {
      resize.disconnect();
      window.removeEventListener("scroll", update);
    };
  }, [path]);

  return (
    <div className="min-h-dvh [--app-mobile-nav-height:3.25rem] lg:pl-60">
      <aside className="glass fixed inset-y-0 left-0 z-30 hidden w-60 flex-col border-r border-line p-5 lg:flex">
        <Link href="/app" className="flex items-center gap-2.5 px-3 py-3 text-[15px] font-medium">
          <Mark className="size-5" /> Robo-Advisor
        </Link>
        <nav aria-label="앱" className="mt-7 flex flex-col gap-1">
          {pages.map(({ href, label }) => (
            <div key={href} className="flex flex-col">
              <Link href={href} aria-current={path === href ? "page" : undefined} className={navItem(path === href)}>
                {label}
              </Link>
              {href === "/app" && path === href && (
                <div className="my-2 ml-3 flex flex-col gap-1 border-l border-line pl-2">
                  {sections.map(({ id, label: sectionLabel }) => (
                    <a key={id} href={`#${id}`} aria-current={section === id ? "location" : undefined} className={navItem(section === id)}>
                      {sectionLabel}
                    </a>
                  ))}
                </div>
              )}
            </div>
          ))}
        </nav>
        <div className="mt-auto flex items-center justify-between gap-2 border-t border-line px-3 pt-4 text-sm text-ink-2">
          <span className="truncate">{name}님</span>
          <LogoutButton />
        </div>
      </aside>

      <header className="glass sticky top-0 z-30 flex items-center justify-between gap-3 border-b border-line px-4 py-3 lg:hidden">
        <Link href="/app" className="flex items-center gap-2 text-sm font-medium">
          <Mark className="size-5" /> Robo-Advisor
        </Link>
        <div className="flex items-center gap-3 text-xs text-ink-2">
          <span className="max-w-24 truncate">{name}님</span>
          <LogoutButton />
        </div>
      </header>
      <main id="app-content" className="mx-auto max-w-[1440px] px-4 pb-24 pt-5 sm:px-6 lg:px-8 lg:pb-12 lg:pt-8">
        {children}
      </main>
      <nav aria-label="앱 모바일 메뉴" className="glass fixed inset-x-0 bottom-0 z-30 grid h-[calc(var(--app-mobile-nav-height)+env(safe-area-inset-bottom))] grid-cols-5 items-center border-t border-line px-1 pb-[env(safe-area-inset-bottom)] lg:hidden">
        {pages.map(({ href, label }) => (
          <Link key={href} href={href} aria-current={path === href ? "page" : undefined} className={`${navItem(path === href)} m-1 px-1 text-center text-xs`}>
            {label}
          </Link>
        ))}
      </nav>
    </div>
  );
}
