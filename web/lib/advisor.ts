/**
 * dashboard/advisor.py 이식. 조정안 비교와 가이드 질문 순서.
 *
 * 비중 숫자는 자산배분 엔진(API) 결과만 쓴다. 가이드 답변은 비중을 바꾸지 않고,
 * 조정안을 읽을 때 감수할 점을 설명하는 데만 쓴다.
 * Python과 같은 입력에 같은 출력을 내는지 advisor.cases.json으로 양쪽에서 검사한다.
 */

export const KEEP_THRESHOLD = 0.03; // 모든 자산 변화가 3%p 미만이면 현재 비중 유지를 제안한다.
export const DRIFT_THRESHOLD = 0.05; // 제안보다 5%p 이상 높은 자산이 있으면 먼저 알려 준다.
export const CASH = "현금";

export type Weights = Record<string, number>;
export type Row = { asset: string; current: number; proposed: number; change: number };
export type Choice = { value: string; label: string };
export type Question = { key: string; text: string; hint: string; choices: Choice[] };
export type Answers = Record<string, string>;

export type ApiWeights = { asset_weights: { asset: string; weight: number }[]; cash_weight: number };

/** API PortfolioWeights → {자산: 비중}. 현금은 '현금'으로 둔다. */
export function weightsDict(weights: ApiWeights): Weights {
  const result: Weights = {};
  for (const item of weights.asset_weights) result[item.asset] = Number(item.weight);
  result[CASH] = Number(weights.cash_weight);
  return result;
}

function row(asset: string, current: number, proposed: number): Row {
  return { asset, current, proposed, change: proposed - current };
}

/** Python 문자열 정렬(코드 포인트 순)과 같게 비교한다. */
function byCodePoint(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

/** 같은 투자 대상을 가리키는 다른 코드. 상대 추세 모델(#223)은 KODEX 200 가격지수 ETF로 학습했다. */
const ALIASES: Record<string, string> = { KODEX_200: "KODEX_200TR" };

function merged(weights: Weights): Weights {
  const out: Weights = {};
  for (const [asset, weight] of Object.entries(weights)) {
    const key = ALIASES[asset] ?? asset;
    out[key] = (out[key] ?? 0) + weight;
  }
  return out;
}

export function compare(currentWeights: Weights, proposedWeights: Weights): Row[] {
  const current = merged(currentWeights);
  const proposed = merged(proposedWeights);
  const assets = [...new Set([...Object.keys(current), ...Object.keys(proposed)])];
  const rows = assets.map((asset) => row(asset, current[asset] ?? 0, proposed[asset] ?? 0));
  return rows.sort((a, b) => Math.abs(b.change) - Math.abs(a.change) || byCodePoint(a.asset, b.asset));
}

/** ['keep' | 'adjust', 최대 변화 폭, 3%p 이상 바뀌는 자산 수] */
export function verdict(rows: Row[]): ["keep" | "adjust", number, number] {
  const largest = rows.reduce((max, r) => Math.max(max, Math.abs(r.change)), 0);
  const moved = rows.filter((r) => Math.abs(r.change) >= KEEP_THRESHOLD).length;
  return [largest >= KEEP_THRESHOLD ? "adjust" : "keep", largest, moved];
}

/** 현재 비중이 제안보다 가장 많이 높은 위험자산. */
export function drift(rows: Row[]): Row | null {
  let best: Row | null = null;
  for (const r of rows) {
    if (r.asset === CASH || -r.change < DRIFT_THRESHOLD) continue;
    if (best === null || -r.change > -best.change) best = r;
  }
  return best;
}

/**
 * Python 형식 지정(`{:.1f}`)과 같은 반올림. 정확한 이진 값이 정확히 중간(…5000…)일 때만
 * JS(크게)와 Python(짝수)이 갈리므로, 그 경우만 짝수 쪽으로 맞춘다.
 */
export function fixed(value: number, digits: number): string {
  const exact = Math.abs(value).toFixed(100);
  const [, fraction = ""] = exact.split(".");
  const tail = fraction.slice(digits);
  if (tail[0] === "5" && /^0*$/.test(tail.slice(1))) {
    const truncated = exact.slice(0, exact.indexOf(".") + (digits ? digits + 1 : 0));
    const last = Number(digits ? fraction[digits - 1] : exact[exact.indexOf(".") - 1]);
    const base = Number(truncated);
    const rounded = last % 2 === 0 ? base : base + 10 ** -digits;
    return `${value < 0 ? "-" : ""}${rounded.toFixed(digits)}`;
  }
  return value.toFixed(digits);
}

/** 비중 차이를 %p로. 색 없이도 방향을 알 수 있게 기호를 붙인다. */
export function pp(value: number): string {
  const points = value * 100;
  if (Math.abs(points) < 0.05) return "변화 없음";
  return `${points > 0 ? "▲" : "▼"} ${fixed(Math.abs(points), 1)}%p`;
}

export function percent(value: number, digits = 1): string {
  return `${fixed(value * 100, digits)}%`;
}

/** 왜 바꾸는지: 엔진 결과에서 읽을 수 있는 사실만 말한다. */
export function reasons(rows: Row[]): string[] {
  const up = rows.filter((r) => r.change >= KEEP_THRESHOLD);
  const down = rows.filter((r) => r.change <= -KEEP_THRESHOLD);
  const lines: string[] = [];
  if (up.length) lines.push(`엔진이 ${up.slice(0, 3).map((r) => r.asset).join(", ")} 비중을 늘리는 쪽으로 계산했어요.`);
  if (down.length) lines.push(`${down.slice(0, 3).map((r) => r.asset).join(", ")} 비중은 줄이는 쪽이에요.`);
  if (!lines.length) lines.push("모든 자산의 변화가 3%p보다 작아서, 지금 비중을 유지해도 큰 차이가 없어요.");
  lines.push("어떤 신호가 이런 판단을 만들었는지는 아래 '왜 이렇게 제안했나요?'에서 볼 수 있어요.");
  return lines;
}

export const HORIZON_NOTE: Record<string, string> = {
  within_1y: "1년 안에 쓸 돈이라면, 하락 뒤 회복을 기다리기 전에 돈을 써야 할 수 있어요.",
  "1_3y": "1~3년 안에 쓸 돈이라면, 한 번 크게 하락하면 회복할 시간이 빠듯할 수 있어요.",
  "3_5y": "3~5년이면 중간에 하락이 와도 회복을 기다릴 시간이 어느 정도 있어요.",
  over_5y: "5년 이상 둘 돈이라면 단기 하락보다 장기 방향을 보는 게 더 중요해요.",
};
export const LOSS_NOTE: Record<string, string> = {
  sell: "15% 하락에 팔고 싶어진다고 하셨어요. 조정 후에도 이 정도 하락은 생길 수 있어요.",
  hold: "하락해도 지켜보겠다고 하셨어요. 조정안의 하락 폭을 미리 확인해 두면 좋아요.",
  buy: "하락을 기회로 보신다고 하셨어요. 그래도 한도(15%)를 넘는 하락은 엔진이 줄이려 해요.",
};

/** 바꾸면 감수해야 할 점. 답변은 설명에만 쓴다. */
export function tradeoffs(rows: Row[], answers: Answers): string[] {
  const lines: string[] = [];
  const cash = rows.find((r) => r.asset === CASH);
  if (cash && cash.change <= -KEEP_THRESHOLD) {
    lines.push(`현금이 ${pp(cash.change)} 줄어 시장이 하락할 때 손실이 더 커질 수 있어요.`);
  } else if (cash && cash.change >= KEEP_THRESHOLD) {
    lines.push(`현금이 ${pp(cash.change)} 늘어 시장이 오를 때 덜 오를 수 있어요.`);
  }
  const risky = rows.filter((r) => r.asset !== CASH);
  if (risky.length) {
    const top = risky.reduce((best, r) => (r.proposed > best.proposed ? r : best));
    if (top.proposed >= 0.25) lines.push(`${top.asset} 한 자산이 ${fixed(top.proposed * 100, 0)}%를 차지해 쏠림이 커져요.`);
  }
  lines.push("조정 후에도 최대 15%까지의 하락은 생길 수 있어요(Safe-Guard 한도).");
  if (answers.horizon in HORIZON_NOTE) lines.push(HORIZON_NOTE[answers.horizon]);
  if (answers.loss in LOSS_NOTE) lines.push(LOSS_NOTE[answers.loss]);
  return lines;
}

export const HORIZON: Question = {
  key: "horizon",
  text: "이 포트폴리오에 넣는 돈은 언제쯤 쓸 계획이에요?",
  hint: "쓰는 시점에 따라 감수할 수 있는 하락이 달라져요.",
  choices: [
    { value: "within_1y", label: "1년 안에" },
    { value: "1_3y", label: "1~3년 뒤" },
    { value: "3_5y", label: "3~5년 뒤" },
    { value: "over_5y", label: "5년 이상 뒤" },
  ],
};
export const LOSS: Question = {
  key: "loss",
  text: "포트폴리오가 잠깐 15% 떨어지면 어떻게 할 것 같아요?",
  hint: "정답은 없어요. 조정안의 하락 폭을 읽을 때 참고할게요.",
  choices: [
    { value: "sell", label: "팔고 싶을 것 같아요" },
    { value: "hold", label: "그냥 지켜볼게요" },
    { value: "buy", label: "더 살 기회로 볼게요" },
  ],
};
export const COMPARE: Question = {
  key: "compare",
  text: "지금 비중을 유지하는 안과 엔진이 제안한 안을 비교해볼까요?",
  hint: "자산마다 얼마나 달라지는지 나란히 보여드릴게요.",
  choices: [
    { value: "compare", label: "비교해볼게요" },
    { value: "keep", label: "지금은 유지할게요" },
  ],
};

export function driftQuestion(r: Row): Question {
  return {
    key: "drift",
    text: `${r.asset} 비중이 제안보다 ${fixed(Math.abs(r.change) * 100, 1)}%p 높아요. 왜 달라졌는지 같이 볼까요?`,
    hint: "가장 크게 벗어난 자산부터 보여드릴게요.",
    choices: [
      { value: "look", label: "같이 볼게요" },
      { value: "later", label: "나중에 볼게요" },
    ],
  };
}

// 내 정보의 투자 성향 진단 답(0~3)을 가이드 답으로 옮겨 같은 질문을 반복하지 않는다.
const PROFILE_HORIZON: Record<number, string> = { 0: "within_1y", 1: "1_3y", 2: "3_5y", 3: "over_5y" };
const PROFILE_LOSS: Record<number, string> = { 0: "sell", 1: "sell", 2: "hold", 3: "buy" };

export function fromProfile(profile: { answers?: Record<string, number> } | null | undefined): Answers {
  const answers = profile?.answers ?? {};
  const known: Answers = {};
  if (answers.horizon in PROFILE_HORIZON) known.horizon = PROFILE_HORIZON[answers.horizon];
  if (answers.loss in PROFILE_LOSS) known.loss = PROFILE_LOSS[answers.loss];
  return known;
}

/** 이미 답했거나 건너뛴 질문은 다시 묻지 않는다. */
export function nextQuestion(
  answers: Answers,
  { hasProposal, drifted }: { hasProposal: boolean; drifted: Row | null },
): Question | null {
  if (!("horizon" in answers)) return HORIZON;
  if (hasProposal && drifted !== null && !("drift" in answers)) return driftQuestion(drifted);
  if (hasProposal && !("compare" in answers) && !("drift" in answers)) return COMPARE;
  if (!("loss" in answers)) return LOSS;
  return null;
}

export function answerLabel(questionKey: string, value: string): string {
  for (const q of [HORIZON, LOSS, COMPARE]) {
    if (q.key === questionKey) return q.choices.find((c) => c.value === value)?.label ?? value;
  }
  return ({ look: "같이 볼게요", later: "나중에 볼게요" } as Record<string, string>)[value] ?? value;
}

export const SKIP = "__skip__";
export const FREE = "__free__";

/** 답한 직후 보여 줄 확인 문장(dashboard/home.py confirmation). */
export function confirmation(key: string, value: string | undefined): string | null {
  if (value === undefined) return null;
  if (value === SKIP) return "괜찮아요, 이 질문은 건너뛸게요.";
  if (value === FREE) return "적어주신 내용은 메모로만 남겨둘게요. 비중이나 설명에는 반영되지 않아요.";
  const label = answerLabel(key, value);
  if (key === "horizon") return `‘${label}’ 쓸 계획이라고 하셨어요. 조정안의 ‘감수할 점’에 이 기간을 반영해 설명할게요.`;
  if (key === "loss") return `‘${label}’라고 하셨어요. 하락 폭을 설명할 때 참고할게요.`;
  if ((key === "compare" && value === "compare") || (key === "drift" && value === "look")) {
    return "현재 비중과 제안 비중을 나란히 펼쳐 뒀어요.";
  }
  if (key === "compare" && value === "keep") return "좋아요, 지금 비중을 유지하는 것으로 정리했어요.";
  return "알겠어요, 나중에 다시 볼 수 있어요.";
}

export const ASSET_NAMES: Record<string, string> = {
  SPY: "미국 대형주",
  IWM: "미국 소형주",
  EFA: "선진국 주식",
  EEM: "신흥국 주식",
  IEF: "미국 중기 국채",
  TIP: "미국 물가연동채",
  LQD: "미국 회사채",
  GLD: "금",
  DBC: "원자재",
  VNQ: "미국 리츠",
  KODEX_200TR: "한국 대형주",
  KODEX_200: "한국 대형주",
  KTB10Y: "한국 10년 국채",
  [CASH]: "현금",
};

export function displayName(asset: string): string {
  return ASSET_NAMES[asset] ?? asset;
}
