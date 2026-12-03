import type { Metadata } from "next";
import { redirect } from "next/navigation";

import { Home } from "@/components/home/Home";
import { currentHoldings, currentUser } from "@/lib/server-api";

export const metadata: Metadata = { title: "성과·위험 · Robo-Advisor" };

export default async function PerformancePage() {
  const user = await currentUser();
  if (!user) redirect("/login");
  return <Home userId={user.id} profile={user.profile} holdings={await currentHoldings()} view="analysis" />;
}
