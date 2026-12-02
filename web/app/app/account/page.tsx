import type { Metadata } from "next";
import { redirect } from "next/navigation";

import { AccountForms } from "@/components/account/AccountForms";
import { AppHeader } from "@/components/AppHeader";
import { currentUser, profileQuestions } from "@/lib/server-api";

export const metadata: Metadata = { title: "내 정보 · Robo-Advisor" };
export const dynamic = "force-dynamic";

export default async function AccountPage() {
  const user = await currentUser();
  if (!user) redirect("/login");
  const questions = (await profileQuestions()) ?? [];
  return (
    <div className="mx-auto min-h-dvh max-w-[1200px] px-4 pb-20 sm:px-6">
      <AppHeader user={user} active="account" />
      <AccountForms user={user} questions={questions} />
    </div>
  );
}
