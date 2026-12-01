/**
 * 홈이 읽는 데이터. 실제 API(BFF 경유)와 데모를 같은 모양으로 돌려준다.
 * 실패는 숨기지 않고 code·status로 돌려줘 화면이 '준비 중'과 오류를 구분하게 한다.
 */

import { type ApiWeights, compare, weightsDict } from "@/lib/advisor";
import {
  ASSETS,
  CURRENT,
  CURRENT_CASH,
  DEMO_AS_OF,
  PROPOSED,
  PROPOSED_CASH,
  STRATEGIES,
} from "@/lib/demo";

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

export type OptimizeResponse = { model_id: string; as_of: string; weights: ApiWeights };

export type Failure = { ok: false; code: string; status: number; correlationId: string | null };
export type Result<T> = { ok: true; value: T } | Failure;

export interface Source {
  demo: boolean;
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
  demo: false,
  section: (name) => call<SectionResponse>(`dashboard/${name}`),
  // as_of를 보내지 않으면 API가 가장 최근 저장 관측으로 계산하고 응답 as_of로 알려준다.
  optimize: () => call<OptimizeResponse>("optimize", { method: "POST", body: "{}" }),
  plotUrl: (section, plotId) => `/api/dashboard/${section}/plots/${encodeURIComponent(plotId)}`,
};

// ---------------------------------------------------------------- 데모

function weights(values: number[], cash: number): ApiWeights {
  return { asset_weights: ASSETS.map((asset, i) => ({ asset, weight: values[i] })), cash_weight: cash };
}

function metrics(curve: number[]) {
  const returns = curve.slice(1).map((v, i) => (1 + v) / (1 + curve[i]) - 1);
  const mean = returns.reduce((a, b) => a + b, 0) / returns.length;
  const sd = Math.sqrt(returns.reduce((a, b) => a + (b - mean) ** 2, 0) / returns.length);
  let peak = 1;
  let mdd = 0;
  for (const v of curve) {
    peak = Math.max(peak, 1 + v);
    mdd = Math.max(mdd, 1 - (1 + v) / peak);
  }
  const vol = sd * Math.sqrt(252);
  return {
    cumulative_return: curve[curve.length - 1],
    volatility: vol,
    mdd,
    sharpe: (mean * 252) / vol,
  };
}

/** 기준일에서 거슬러 올라간 영업일 시계열(데모). */
function demoSeries(values: number[]) {
  const days: string[] = [];
  const day = new Date(DEMO_AS_OF);
  while (days.length < values.length) {
    if (day.getUTCDay() !== 0 && day.getUTCDay() !== 6) days.unshift(day.toISOString());
    day.setUTCDate(day.getUTCDate() - 1);
  }
  return values.map((value, i) => ({ timestamp: days[i], value, series: "portfolio" }));
}

const DEMO_SECTIONS: Record<Section, Record<string, unknown>> = {
  portfolio: { weights: weights(CURRENT, CURRENT_CASH), cumulative_returns: demoSeries(STRATEGIES[0].curve) },
  rl_performance: {
    metrics: STRATEGIES.map((s) => ({ strategy: s.name, metrics: metrics(s.curve) })),
  },
  shap: {
    summary: [
      { feature: "volatility20__SPY", mean_abs_shap: 0.212 },
      { feature: "macd__GLD", mean_abs_shap: 0.141 },
      { feature: "rsi14__SPY", mean_abs_shap: 0.093 },
      { feature: "volatility20__IEF", mean_abs_shap: 0.061 },
      { feature: "macd__KTB10Y", mean_abs_shap: 0.044 },
      { feature: "rsi14__EEM", mean_abs_shap: 0.031 },
    ],
    force: [
      { feature: "volatility20__SPY", contribution: -0.21 },
      { feature: "macd__GLD", contribution: 0.14 },
      { feature: "rsi14__SPY", contribution: -0.09 },
      { feature: "volatility20__IEF", contribution: 0.06 },
    ],
    output: "SPY",
    unit: "raw_policy_mean_logit",
  },
  anova: {
    results: [
      { effect: "보상 함수", F: 7.9, p: 0.002, eta_squared: 0.19 },
      { effect: "전략", F: 3.4, p: 0.03, eta_squared: 0.08 },
      { effect: "전략×국면", F: 1.1, p: 0.36, eta_squared: 0.02 },
    ],
    metric: "sharpe",
    alpha: 0.05,
  },
  risk_monitor: {
    var_95: 0.016,
    cvar_95: 0.024,
    var_limit: 0.025,
    cvar_limit: 0.035,
    mdd_limit: 0.15,
    safeguard_events: [],
    tags: [{ asset: "SPY", event_type: "sharp_move", severity: 0.62, available_at: "2025-11-21T06:30:00Z" }],
  },
};

export const demoSource: Source = {
  demo: true,
  async section(name) {
    return {
      ok: true,
      value: {
        section: name,
        as_of: DEMO_AS_OF,
        model_id: "demo",
        artifact_version: "d".repeat(64),
        data: DEMO_SECTIONS[name],
        plots: [],
      },
    };
  },
  async optimize() {
    return { ok: true, value: { model_id: "demo", as_of: DEMO_AS_OF, weights: weights(PROPOSED, PROPOSED_CASH) } };
  },
  plotUrl: () => null,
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
  get: () => call<Holdings | null>("me/portfolio"),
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

// ---------------------------------------------------------------- 랜딩용 데모 데이터

/** 랜딩 카드가 홈과 같은 컴포넌트로 그리도록 데모 대시보드 데이터를 동기로 만든다. */
export function demoDashboard() {
  const proposal = weightsDict(weights(PROPOSED, PROPOSED_CASH));
  const current = weightsDict(weights(CURRENT, CURRENT_CASH));
  const shap = DEMO_SECTIONS.shap as { force: { feature: string; contribution: number }[]; output: string };
  return {
    current,
    proposal,
    rows: compare(current, proposal),
    asOf: DEMO_AS_OF,
    points: (DEMO_SECTIONS.portfolio.cumulative_returns as { timestamp: string; value: number }[]).map(
      ({ timestamp, value }) => ({ timestamp, value }),
    ),
    strategies: STRATEGIES.map((s) => {
      const m = metrics(s.curve);
      return { name: s.name, cumulative: m.cumulative_return, sharpe: m.sharpe, mdd: m.mdd };
    }),
    signals: shap.force.map((f) => ({ feature: f.feature, value: f.contribution, signed: true })),
    signalOutput: shap.output,
  };
}
