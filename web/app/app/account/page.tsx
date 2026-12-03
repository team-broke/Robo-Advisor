import type { Metadata } from "next";
import { redirect } from "next/navigation";

import { AccountForms } from "@/components/account/AccountForms";
import { currentUser, profileQuestions } from "@/lib/server-api";

export const metadata: Metadata = { title: "내 정보 · Robo-Advisor" };
export const dynamic = "force-dynamic";

export default async function AccountPage() {
  const user = await currentUser();
  if (!user) redirect("/login");
  const questions = (await profileQuestions()) ?? [];
  return <AccountForms user={user} questions={questions} />;
}
