/**
 * 홈이 읽는 데이터. 브라우저에서는 BFF(/api)를 거쳐 실제 API를 읽는다.
 * 실패는 숨기지 않고 code·status로 돌려줘 화면이 '준비 중'과 오류를 구분하게 한다.
 */

import type { ApiWeights } from "@/lib/advisor";

export type Section = "portfolio" | "rl_performance" | "shap" | "anova" | "risk_monitor";

export type Plot = { id: string; title: string; role: string };

export type SectionResponse = {
  section: Section;
  as_of: string;
  model_id: string | null;
  artifact_version: string;
  data: Record<string, unknown>;
  plots: Plot[];
};

export type OptimizeResponse = {
  model_id: string;
  as_of: string;
  weights: ApiWeights;
  decision_kind?: "historical_research";
};

export type Failure = { ok: false; code: string; status: number; correlationId: string | null };
export type Result<T> = { ok: true; value: T } | Failure;

export interface Source {
  section(name: Section): Promise<Result<SectionResponse>>;
  optimize(): Promise<Result<OptimizeResponse>>;
  plotUrl(section: Section, plotId: string): string | null;
}

export async function call<T>(path: string, init?: RequestInit): Promise<Result<T>> {
  try {
    const response = await fetch(`/api/${path}`, {
      ...init,
      headers: { "content-type": "application/json", ...(init?.headers ?? {}) },
      cache: "no-store",
    });
    const correlationId = response.headers.get("x-correlation-id");
    if (response.status === 204) return { ok: true, value: null as T };
    if (response.ok) return { ok: true, value: (await response.json()) as T };
    const body = await response.json().catch(() => ({}));
    return { ok: false, code: body.code ?? "error", status: response.status, correlationId };
  } catch {
    return { ok: false, code: "network_error", status: 0, correlationId: null };
  }
}

export const apiSource: Source = {
  section: (name) => call<SectionResponse>(`dashboard/${name}`),
  // as_of를 보내지 않으면 API가 가장 최근 저장 관측으로 계산하고 응답 as_of로 알려준다.
  optimize: () => call<OptimizeResponse>("optimize", { method: "POST", body: "{}" }),
  plotUrl: (section, plotId) => `/api/dashboard/${section}/plots/${encodeURIComponent(plotId)}`,
};

// ---------------------------------------------------------------- 내 보유 자산·대화

export type Holdings = {
  positions: { asset: string; amount: number; weight: number }[];
  cash: number;
  cash_weight: number;
  total: number;
  updated_at: string;
};

export const holdingsApi = {
  get: (signal?: AbortSignal) => call<Holdings | null>("me/portfolio", { signal }),
  save: (positions: { asset: string; amount: number }[], cash: number) =>
    call<Holdings>("me/portfolio", { method: "PUT", body: JSON.stringify({ positions, cash }) }),
  remove: () => call<null>("me/portfolio", { method: "DELETE" }),
};

export type ChatTurn = { role: "user" | "assistant"; content: string };
export type ChatReply = {
  reply: string;
  model: string;
  context: { holdings: boolean; proposal_as_of: string | null; risk_type: string | null };
};

export const chatApi = {
  send: (messages: ChatTurn[], guide: Record<string, string>) =>
    call<ChatReply>("chat", { method: "POST", body: JSON.stringify({ messages, guide }) }),
};
