import type { Metadata } from "next";
import { redirect } from "next/navigation";

import { ChatWorkspace } from "@/components/home/ChatWorkspace";
import { currentHoldings, currentUser } from "@/lib/server-api";

export const metadata: Metadata = { title: "채팅 · Robo-Advisor" };

export default async function ChatPage({ searchParams }: { searchParams: Promise<{ holdings?: string }> }) {
  const user = await currentUser();
  if (!user) redirect("/login");
  const [holdings, query] = await Promise.all([currentHoldings(), searchParams]);
  return <ChatWorkspace userId={user.id} profile={user.profile} holdings={holdings} openHoldings={query.holdings === "1"} />;
}
