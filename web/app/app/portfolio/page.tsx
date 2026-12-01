import type { Metadata } from "next";
import { redirect } from "next/navigation";

import { AppHeader } from "@/components/AppHeader";
import { HoldingsForm } from "@/components/portfolio/HoldingsForm";
import { currentHoldings, currentUser } from "@/lib/server-api";

export const metadata: Metadata = { title: "내 자산 · Robo-Advisor" };
export const dynamic = "force-dynamic";

export default async function PortfolioPage() {
  const user = await currentUser();
  if (!user) redirect("/login");
  const holdings = await currentHoldings();
  return (
    <div className="mx-auto min-h-dvh max-w-[1200px] px-4 pb-20 sm:px-6">
      <AppHeader user={user} active="portfolio" />
      <HoldingsForm initial={holdings} />
    </div>
  );
}
