/**
 * 랜딩·데모 화면용 예시 데이터. dashboard/demo.py와 같은 비중을 쓴다.
 * 실제 모델 결과가 아니므로 화면에는 항상 '데모'로 표시한다.
 */

export const DEMO_AS_OF = "2025-11-28T06:30:00Z";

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

export const CURRENT = [0.24, 0.06, 0.08, 0.07, 0.1, 0.05, 0.06, 0.08, 0.04, 0.04, 0.08, 0.06];
export const PROPOSED = [0.17, 0.05, 0.08, 0.06, 0.13, 0.06, 0.06, 0.12, 0.03, 0.03, 0.07, 0.08];
export const CURRENT_CASH = 0.04;
export const PROPOSED_CASH = 0.06;

export type AssetClass = "주식" | "채권" | "대체" | "현금";

const CLASS_OF: Record<string, AssetClass> = {
  SPY: "주식",
  IWM: "주식",
  EFA: "주식",
  EEM: "주식",
  KODEX_200TR: "주식",
  IEF: "채권",
  TIP: "채권",
  LQD: "채권",
  KTB10Y: "채권",
  GLD: "대체",
  DBC: "대체",
  VNQ: "대체",
};

export const CLASSES: AssetClass[] = ["주식", "채권", "대체", "현금"];

export function byClass(weights: readonly number[], cash: number): Record<AssetClass, number> {
  const totals: Record<AssetClass, number> = { 주식: 0, 채권: 0, 대체: 0, 현금: cash };
  ASSETS.forEach((asset, i) => {
    totals[CLASS_OF[asset]] += weights[i];
  });
  return totals;
}

export type Change = { asset: string; current: number; proposed: number; change: number };

/** 변화 폭이 큰 순서. advisor.compare와 같은 정렬. */
export function changes(): Change[] {
  const rows: Change[] = ASSETS.map((asset, i) => ({
    asset,
    current: CURRENT[i],
    proposed: PROPOSED[i],
    change: PROPOSED[i] - CURRENT[i],
  }));
  rows.push({ asset: "현금", current: CURRENT_CASH, proposed: PROPOSED_CASH, change: PROPOSED_CASH - CURRENT_CASH });
  return rows.sort((a, b) => Math.abs(b.change) - Math.abs(a.change) || a.asset.localeCompare(b.asset));
}

/** 고정 시드 랜덤워크. 데모 곡선이 새로고침마다 바뀌지 않게 한다. */
function mulberry32(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function walk(seed: number, mu: number, sd: number, count: number): number[] {
  const random = mulberry32(seed);
  let value = 1;
  const points: number[] = [];
  for (let i = 0; i < count; i++) {
    const u = Math.max(random(), 1e-9);
    const v = random();
    const normal = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    value *= 1 + mu + sd * normal;
    points.push(value - 1);
  }
  return points;
}

export const STRATEGIES = [
  { name: "PPO", curve: walk(1220, 4.5e-4, 7e-3, 250) },
  { name: "MVO", curve: walk(1221, 3.5e-4, 6.5e-3, 250) },
  { name: "동일가중", curve: walk(1222, 3e-4, 8e-3, 250) },
  { name: "벤치마크", curve: walk(1223, 2.8e-4, 9.5e-3, 250) },
];

/** SHAP 기여도 상위 예시(절댓값 순). */
export const CONTRIBUTIONS = [
  { feature: "SPY 20일 변동성", value: -0.042 },
  { feature: "미국 10년 금리 변화", value: 0.031 },
  { feature: "GLD 60일 모멘텀", value: 0.024 },
  { feature: "신용 스프레드", value: -0.018 },
];

export function pct(value: number, digits = 0): string {
  return `${(value * 100).toFixed(digits)}%`;
}

/** %p 변화. 색 대신 ▲▼ 기호로 방향을 알린다. */
export function pp(value: number): string {
  const sign = value > 0 ? "▲" : value < 0 ? "▼" : "–";
  return `${sign} ${Math.abs(value * 100).toFixed(0)}%p`;
}

export function shortDate(iso: string): string {
  return iso.slice(0, 10);
}
