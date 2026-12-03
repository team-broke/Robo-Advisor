import type { Metadata } from "next";

import { HoldingsForm } from "@/components/portfolio/HoldingsForm";
import { currentHoldings } from "@/lib/server-api";

export const metadata: Metadata = { title: "내 자산 · Robo-Advisor" };
export const dynamic = "force-dynamic";

export default async function PortfolioPage() {
  const holdings = await currentHoldings();
  return <HoldingsForm initial={holdings} />;
}
