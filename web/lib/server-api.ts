import "server-only";

import { cookies } from "next/headers";

import { SESSION_COOKIE } from "@/lib/bff";
import type { Holdings } from "@/lib/source";

const API_BASE_URL = (process.env.API_BASE_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");

export type User = {
  id: string;
  email: string;
  name: string;
  profile: { answers?: Record<string, number>; risk_type?: string } | null;
};

/** 서버 컴포넌트에서 현재 세션으로 API를 읽는다. 세션이 없거나 실패하면 null. */
async function authed<T>(path: string): Promise<T | null> {
  const token = (await cookies()).get(SESSION_COOKIE)?.value;
  if (!token) return null;
  try {
    const response = await fetch(`${API_BASE_URL}/${path}`, {
      headers: { authorization: `Bearer ${token}` },
      cache: "no-store",
      signal: AbortSignal.timeout(5000),
    });
    return response.ok ? ((await response.json()) as T | null) : null;
  } catch {
    return null;
  }
}

export const currentUser = () => authed<User>("me");
export const currentHoldings = () => authed<Holdings>("me/portfolio");

/** 투자 성향 문항은 로그인 없이 읽을 수 있다. */
export async function profileQuestions(): Promise<{ id: string; title: string; options: string[] }[] | null> {
  try {
    const response = await fetch(`${API_BASE_URL}/profile/questions`, { cache: "no-store", signal: AbortSignal.timeout(5000) });
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}
