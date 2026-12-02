import type { Metadata } from "next";
import { redirect } from "next/navigation";

import { AppHeader } from "@/components/AppHeader";
import { Home } from "@/components/home/Home";
import { currentHoldings, currentUser } from "@/lib/server-api";

export const metadata: Metadata = { title: "홈 · Robo-Advisor" };
export const dynamic = "force-dynamic";

/** 로그인한 사용자에게 실제 API 결과를 보여준다. */
export default async function AppHome() {
  const user = await currentUser();
  if (!user) redirect("/login");
  const holdings = await currentHoldings();

  return (
    <div className="mx-auto min-h-dvh max-w-[1200px] px-4 pb-20 sm:px-6">
      <AppHeader user={user} active="home" />
      <Home profile={user.profile ?? null} holdings={holdings} />
    </div>
  );
}
