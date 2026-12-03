/**
 * 홈 대시보드가 쓰는 데이터를 한 번에 읽어 화면용 모양으로 정리한다.
 * 랜딩(서버에서 읽은 공개 엔진 결과)과 홈이 같은 모양을 써서, 랜딩에서 보여 준 카드가 곧 홈 카드가 되게 한다.
 */

import { CASH, type Weights, weightsDict } from "@/lib/advisor";
import type { Failure, Holdings, Source } from "@/lib/source";

/** 엔진이 다루는 12개 자산(학습 데이터의 자산 순서). */
export const ASSETS = [
  "SPY",
  "IWM",
  "EFA",
  "EEM",
  "IEF",
  "TIP",
  "LQD",
  "GLD",
  "DBC",
  "VNQ",
  "KODEX_200TR",
  "KTB10Y",
] as const;

export type AssetClass = "주식" | "채권" | "대체" | "현금";
export const CLASSES: AssetClass[] = ["주식", "채권", "대체", "현금"];

const CLASS_OF: Record<string, AssetClass> = {
  SPY: "주식",
  IWM: "주식",
  EFA: "주식",
  EEM: "주식",
  KODEX_200TR: "주식",
  KODEX_200: "주식",
  IEF: "채권",
  TIP: "채권",
  LQD: "채권",
  KTB10Y: "채권",
  GLD: "대체",
  DBC: "대체",
  VNQ: "대체",
  [CASH]: "현금",
};

export function assetClass(asset: string): AssetClass {
  return CLASS_OF[asset] ?? "대체";
}

export function classTotals(weights: Weights): Record<AssetClass, number> {
  const totals: Record<AssetClass, number> = { 주식: 0, 채권: 0, 대체: 0, 현금: 0 };
  for (const [asset, weight] of Object.entries(weights)) totals[assetClass(asset)] += weight;
  return totals;
}

export type Point = { timestamp: string; value: number };
export type StrategyRow = { name: string; cumulative: number | null; sharpe: number | null; mdd: number | null };
export type Signal = { feature: string; value: number; signed: boolean };
export type Risk = {
  var95: number | null;
  varLimit: number | null;
  cvar95: number | null;
  cvarLimit: number | null;
  mddLimit: number | null;
  events: number;
  tags: { asset: string; kind: string; severity: number | null }[];
};
export type AnovaRow = {
  /** 검정 번호(1 보상, 2 전략, 3 전략 × 국면). 같은 효과 이름이 여러 검정에 나와 key는 id를 쓴다. */
  id: string;
  test: string;
  effect: string;
  label: string;
  F: number | null;
  p: number | null;
  eta: number | null;
};
export type Anova = { metric: string | null; alpha: number; note: string | null; rows: AnovaRow[] };

const ANOVA_TESTS: Record<string, string> = { "1": "보상 함수", "2": "전략", "3": "전략 × 시장 국면" };
const ANOVA_EFFECTS: Record<string, string> = {
  reward: "보상 함수에 따른 차이",
  schedule: "학습 일정(256·1만 격자·10만 스텝)에 따른 차이",
  strategy: "전략(PPO·MVO·동일가중)에 따른 차이",
  regime: "시장 국면(상승·횡보·하락)에 따른 차이",
  "strategy:regime": "국면에 따라 전략 순위가 바뀌는지",
};

/** API ANOVA 결과를 화면 행으로 바꾼다. 검정 번호가 없던 예전 묶음은 순서대로 번호를 붙인다. */
export function anovaRows(results: Record<string, unknown>[]): AnovaRow[] {
  return results
    .filter((r) => String(r.effect ?? "").toLowerCase() !== "residual")
    .map((r, index) => {
      const test = r.test_id != null ? String(r.test_id) : String(index + 1);
      const effect = String(r.effect ?? "");
      return {
        id: `${test}:${effect}`,
        test,
        effect,
        label: ANOVA_EFFECTS[effect] ?? effect,
        F: num(r.F),
        p: num(r.p),
        eta: num(r.eta_squared),
      };
    });
}

const STRATEGY_LABELS: Record<string, string> = { ppo: "PPO", mvo: "MVO", equal_weight: "동일가중" };

/** API의 전략 키(ppo·mvo·equal_weight)를 화면 이름으로 바꾼다. 모르는 키는 그대로 둔다. */
export function strategyLabel(key: string): string {
  return STRATEGY_LABELS[key] ?? key;
}

export function anovaTestLabel(test: string, effect?: string): string {
  // 서비스 모델(상대 추세 PPO)은 보상이 하나라 검정 1을 학습 일정으로 비교한다.
  const name = test === "1" && effect === "schedule" ? "학습 일정" : ANOVA_TESTS[test];
  return `검정 ${test}${name ? ` · ${name}` : ""}`;
}

export type DashboardData = {
  current: Weights | null;
  currentAsOf: string | null;
  /** mine: 사용자가 입력한 보유 자산, engine: 엔진 산출물의 기준 포트폴리오 */
  currentSource: "mine" | "engine" | null;
  holdingsTotal: number | null;
  proposal: Weights | null;
  proposalAsOf: string | null;
  proposalKind?: "historical_research";
  modelId: string | null;
  cumulative: Point[] | null;
  cumulativeAsOf: string | null;
  strategies: StrategyRow[] | null;
  signals: Signal[] | null;
  signalOutput: string | null;
  risk: Risk | null;
  anova: Anova | null;
  failures: Failure[];
};

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

export async function loadDashboard(source: Source, holdings: Holdings | null): Promise<DashboardData> {
  const [portfolio, optimized, performance, shap, risk, anova] = await Promise.all([
    source.section("portfolio"),
    source.optimize(),
    source.section("rl_performance"),
    source.section("shap"),
    source.section("risk_monitor"),
    source.section("anova"),
  ]);
  const failures: Failure[] = [];
  const data: DashboardData = {
    current: null,
    currentAsOf: null,
    currentSource: null,
    holdingsTotal: null,
    proposal: null,
    proposalAsOf: null,
    modelId: null,
    cumulative: null,
    cumulativeAsOf: null,
    strategies: null,
    signals: null,
    signalOutput: null,
    risk: null,
    anova: null,
    failures,
  };

  if (holdings) {
    data.current = weightsDict({
      asset_weights: holdings.positions.map((p) => ({ asset: p.asset, weight: p.weight })),
      cash_weight: holdings.cash_weight,
    });
    data.currentAsOf = holdings.updated_at;
    data.currentSource = "mine";
    data.holdingsTotal = holdings.total;
  }
  if (portfolio.ok) {
    const d = portfolio.value.data as { weights?: Parameters<typeof weightsDict>[0] | null; cumulative_returns?: unknown };
    if (!data.current && d.weights) {
      data.current = weightsDict(d.weights);
      data.currentAsOf = portfolio.value.as_of;
      data.currentSource = "engine";
    }
    const points = (Array.isArray(d.cumulative_returns) ? d.cumulative_returns : [])
      .map((p: { timestamp: string; value: unknown }) => ({ timestamp: p.timestamp, value: num(p.value) }))
      .filter((p): p is Point => p.value !== null);
    if (points.length > 1) {
      data.cumulative = points;
      data.cumulativeAsOf = portfolio.value.as_of;
    }
  } else failures.push(portfolio);

  if (optimized.ok) {
    data.proposal = weightsDict(optimized.value.weights);
    data.proposalAsOf = optimized.value.as_of;
    data.proposalKind = optimized.value.decision_kind;
    data.modelId = optimized.value.model_id;
  } else failures.push(optimized);

  if (performance.ok) {
    const rows = (performance.value.data.metrics as { strategy: string; metrics: Record<string, unknown> }[]) ?? [];
    if (rows.length) {
      data.strategies = rows.map((r) => ({
        name: strategyLabel(r.strategy),
        cumulative: num(r.metrics.cumulative_return),
        sharpe: num(r.metrics.sharpe),
        mdd: num(r.metrics.mdd),
      }));
    }
  }

  if (shap.ok) {
    const d = shap.value.data as {
      force?: { feature: string; contribution: number }[];
      summary?: { feature: string; mean_abs_shap: number }[];
      output?: string | null;
    };
    const force = (d.force ?? []).filter((f) => num(f.contribution) !== null);
    const summary = (d.summary ?? []).filter((s) => num(s.mean_abs_shap) !== null);
    // 방향이 있는 force가 있으면 그것을, 없으면 크기만 있는 summary를 쓴다.
    data.signals = force.length
      ? force.map((f) => ({ feature: f.feature, value: f.contribution, signed: true }))
      : summary.length
        ? summary.map((s) => ({ feature: s.feature, value: s.mean_abs_shap, signed: false }))
        : null;
    data.signals = data.signals?.sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 6) ?? null;
    data.signalOutput = d.output ?? null;
  }

  if (risk.ok) {
    const d = risk.value.data as Record<string, unknown>;
    const tags = (Array.isArray(d.tags) ? d.tags : []) as { asset: string; event_type: string; severity?: unknown }[];
    data.risk = {
      var95: num(d.var_95),
      varLimit: num(d.var_limit),
      cvar95: num(d.cvar_95),
      cvarLimit: num(d.cvar_limit),
      mddLimit: num(d.mdd_limit),
      events: Array.isArray(d.safeguard_events) ? d.safeguard_events.length : 0,
      tags: tags.map((t) => ({ asset: t.asset, kind: t.event_type, severity: num(t.severity) })),
    };
  }

  if (anova.ok) {
    const d = anova.value.data as {
      metric?: string | null;
      alpha?: number;
      note?: string | null;
      results?: Record<string, unknown>[];
    };
    const rows = anovaRows(d.results ?? []);
    if (rows.length) data.anova = { metric: d.metric ?? null, alpha: d.alpha ?? 0.05, note: d.note ?? null, rows };
  }
  return data;
}

const FEATURE_KIND: Record<string, string> = {
  rsi14: "RSI(14)",
  macd: "MACD",
  volatility20: "20일 변동성",
  // 학습 환경 관측 이름(next-open PPO SHAP)
  rsi_fraction: "RSI",
  macd_price_normalized: "MACD",
  weight: "현재 비중",
  risk_score: "리스크 점수",
};

function kindLabel(kind: string): string {
  const lag = /^simple_return_lag_(\d+)$/.exec(kind);
  if (lag) return lag[1] === "0" ? "당일 수익률" : `${lag[1]}일 전 수익률`;
  return FEATURE_KIND[kind] ?? kind;
}

export function featureLabel(name: string, displayName: (asset: string) => string): string {
  const [kind, asset] = name.split("__");
  if (!asset) return name;
  return `${asset === "CASH" ? "현금" : displayName(asset)} ${kindLabel(kind)}`;
}
