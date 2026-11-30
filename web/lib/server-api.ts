import "server-only";

import { cookies } from "next/headers";

import { SESSION_COOKIE } from "@/lib/bff";

const API_BASE_URL = (process.env.API_BASE_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");

export type User = { id: string; email: string; name: string; profile: unknown | null };

/** 서버 컴포넌트에서 현재 세션의 사용자를 읽는다. 없거나 만료면 null. */
export async function currentUser(): Promise<User | null> {
  const token = (await cookies()).get(SESSION_COOKIE)?.value;
  if (!token) return null;
  try {
    const response = await fetch(`${API_BASE_URL}/me`, {
      headers: { authorization: `Bearer ${token}` },
      cache: "no-store",
      signal: AbortSignal.timeout(5000),
    });
    return response.ok ? ((await response.json()) as User) : null;
  } catch {
    return null;
  }
}
