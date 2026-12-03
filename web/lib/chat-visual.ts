import type { DashboardData } from "./dashboard";
import type { ChatReply } from "./source";

type Bar = { label: string; value: number; comparison?: number };
export type ChatVisual =
  | { kind: "bars"; title: string; caption: string; rows: Bar[]; compare: boolean }
  | { kind: "trend"; title: string; caption: string; values: number[]; result: number };

type Data = Pick<DashboardData, "current" | "currentSource" | "currentAsOf" | "proposal" | "proposalAsOf" | "cumulative" | "risk">;
const date = (value: string) => value.slice(0, 10);

export function chatVisual(question: string, answer: ChatReply, data: Data | null): ChatVisual | undefined {
  if (!data || /시스템\s*(?:지침|프롬프트)|api\s*키|목표가|몇\s*주|매수해야/i.test(question)) return;
  if (/도와드릴 수 없|답변할 수 없|알려드릴 수 없|제공할 수 없/.test(answer.reply)) return;

  if (/백테스트|누적\s*수익|수익률\s*(?:추이|그래프|곡선)|성과/.test(question) && data.cumulative && data.cumulative.length > 1) {
    const points = data.cumulative;
    const count = Math.min(points.length, 160);
    const first = points[0];
    const last = points[points.length - 1];
    return {
      kind: "trend",
      title: "PPO 백테스트 누적 수익률",
      caption: `${date(first.timestamp)} – ${date(last.timestamp)}`,
      values: Array.from({ length: count }, (_, i) => points[Math.round(i * (points.length - 1) / (count - 1))].value),
      result: last.value,
    };
  }

  if (/위험|리스크|낙폭|\b(?:mdd|c?var)\b/i.test(question) && data.risk) {
    const rows = [
      { label: "VaR 95%", value: data.risk.var95 },
      { label: "CVaR 95%", value: data.risk.cvar95 },
    ].flatMap(({ label, value }) => value === null ? [] : [{ label, value: Math.abs(value) }]);
    if (rows.length) return { kind: "bars", title: "백테스트 위험 지표", caption: "손실 크기 기준", rows, compare: false };
  }

  if (!/비중|보유|포트폴리오|자산배분|조정|분산|제안/.test(question)) return;
  const mine = answer.context.holdings && data.currentSource === "mine" ? data.current : null;
  const active = answer.context.proposal_as_of;
  const compare = /조정|제안|비교|바꾸/.test(question);
  const proposal = compare && active && data.proposalAsOf && Date.parse(active) === Date.parse(data.proposalAsOf) ? data.proposal : null;
  if (!mine && !proposal) return;
  const rows = Object.entries(mine ?? proposal ?? {})
    .map(([label, value]) => ({ label, value, comparison: mine && proposal ? proposal[label] ?? 0 : undefined }));
  if (mine && proposal) {
    for (const [label, value] of Object.entries(proposal)) {
      if (!(label in mine)) rows.push({ label, value: 0, comparison: value });
    }
  }
  rows.sort((a, b) => (proposal && mine
    ? Math.abs(b.value - (b.comparison ?? 0)) - Math.abs(a.value - (a.comparison ?? 0))
    : b.value - a.value));
  const selected = rows.filter((row) => row.value > 0 || (row.comparison ?? 0) > 0).slice(0, 4);
  if (!selected.length) return;
  return {
    kind: "bars",
    title: mine && proposal ? "비중 변화가 큰 자산" : mine ? "내 자산 비중 상위" : "엔진 제안 비중 상위",
    caption: proposal && active ? `제안 기준 ${date(active)}` : data.currentAsOf ? `내 자산 기준 ${date(data.currentAsOf)}` : "기록된 비중",
    rows: selected,
    compare: Boolean(mine && proposal),
  };
}
