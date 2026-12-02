import "server-only";

import { cookies } from "next/headers";

import { type Row, type Weights, compare } from "@/lib/advisor";
import { SESSION_COOKIE } from "@/lib/bff";
import { type Point, type Signal, type StrategyRow, loadDashboard } from "@/lib/dashboard";
import type { Holdings, OptimizeResponse, Result, SectionResponse, Source } from "@/lib/source";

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

// ---------------------------------------------------------------- 공개 엔진 결과(랜딩)

async function direct<T>(path: string, init?: RequestInit): Promise<Result<T>> {
  try {
    const response = await fetch(`${API_BASE_URL}/${path}`, {
      ...init,
      headers: { "content-type": "application/json" },
      cache: "no-store",
      signal: AbortSignal.timeout(5000),
    });
    const correlationId = response.headers.get("x-correlation-id");
    if (response.ok) return { ok: true, value: (await response.json()) as T };
    const body = await response.json().catch(() => ({}));
    return { ok: false, code: body.code ?? "error", status: response.status, correlationId };
  } catch {
    return { ok: false, code: "network_error", status: 0, correlationId: null };
  }
}

/** 로그인 없이 읽을 수 있는 엔진 산출물(파생 결과)만 서버에서 직접 읽는다. */
const publicSource: Source = {
  section: (name) => direct<SectionResponse>(`dashboard/${name}`),
  optimize: () => direct<OptimizeResponse>("optimize", { method: "POST", body: "{}" }),
  plotUrl: () => null,
};

export type EngineSnapshot = {
  current: Weights | null;
  proposal: Weights | null;
  rows: Row[] | null;
  asOf: string | null;
  points: Point[] | null;
  strategies: StrategyRow[] | null;
  signals: Signal[] | null;
  signalOutput: string | null;
};

/** 랜딩 카드용 실제 엔진 결과. API가 꺼져 있으면 각 값이 null이고 카드는 '준비 중'으로 그린다. */
export async function engineSnapshot(): Promise<EngineSnapshot> {
  const data = await loadDashboard(publicSource, null);
  const proposal = data.proposalKind === "historical_research" ? null : data.proposal;
  return {
    current: data.current,
    proposal,
    rows: data.current && proposal ? compare(data.current, proposal) : null,
    asOf: data.proposalAsOf,
    points: data.cumulative,
    strategies: data.strategies,
    signals: data.signals,
    signalOutput: data.signalOutput,
  };
}
