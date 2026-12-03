import type { Metadata } from "next";
import { redirect } from "next/navigation";

import { ChatWorkspace } from "@/components/home/ChatWorkspace";
import { currentHoldings, currentUser } from "@/lib/server-api";

export const metadata: Metadata = { title: "대화 · Robo-Advisor" };

export default async function ChatPage() {
  const user = await currentUser();
  if (!user) redirect("/login");
  return <ChatWorkspace userId={user.id} profile={user.profile} holdings={await currentHoldings()} />;
}
