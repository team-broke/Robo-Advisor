import type { Metadata } from "next";

import { ResearchWorkspace } from "@/components/research/ResearchWorkspace";

export const metadata: Metadata = { title: "뉴스·공시 · Robo-Advisor" };

export default function ResearchPage() {
  return <ResearchWorkspace />;
}
