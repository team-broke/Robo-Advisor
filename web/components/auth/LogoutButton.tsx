"use client";

import { useRouter } from "next/navigation";
import { type ReactNode, useState } from "react";

export function LogoutButton({ icon }: { icon?: ReactNode } = {}) {
  const router = useRouter();
  const [pending, setPending] = useState(false);
  return (
    <button
      type="button"
      disabled={pending}
      aria-label={icon ? "로그아웃" : undefined}
      title={icon ? "로그아웃" : undefined}
      onClick={async () => {
        setPending(true);
        await fetch("/api/auth/logout", { method: "POST" }).catch(() => undefined);
        router.push("/");
        router.refresh();
      }}
      className={`app-nav-item rounded-md border border-line-strong hover:bg-tint/5 disabled:opacity-60 ${icon ? "grid size-9 place-items-center" : "px-3 py-1.5"}`}
    >
      {icon ?? "로그아웃"}
    </button>
  );
}
