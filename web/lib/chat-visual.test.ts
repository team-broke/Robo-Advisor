import { describe, expect, it } from "vitest";

import { chatVisual } from "./chat-visual";
import type { ChatReply } from "./source";

const asOf = "2025-12-30T06:30:00Z";
const data = {
  current: { SPY: 0.6, IEF: 0.4 },
  currentSource: "mine" as const,
  currentAsOf: "2026-12-03T02:00:00Z",
  proposal: { SPY: 0.2, GLD: 0.8 },
  proposalAsOf: asOf,
  cumulative: [
    { timestamp: "2025-01-02T06:30:00Z", value: 0 },
    { timestamp: asOf, value: 0.17 },
  ],
  risk: { var95: -0.035, cvar95: null, varLimit: null, cvarLimit: null, mddLimit: null, events: 0, tags: [] },
};
const reply: ChatReply = { reply: "제안 기준일은 2025-12-30이에요.", model: "test", context: { holdings: true, proposal_as_of: asOf, risk_type: null } };

describe("채팅 시각 자료", () => {
  it("답변과 같은 기준일의 제안을 사용하며 신규 제안 종목도 비교한다", () => {
    expect(chatVisual("자산 비중 조정 이유는?", reply, data)).toMatchObject({
      title: "비중 변화가 큰 자산",
      compare: true,
      rows: expect.arrayContaining([{ label: "GLD", value: 0, comparison: 0.8 }, { label: "SPY", value: 0.6, comparison: 0.2 }, { label: "IEF", value: 0.4, comparison: 0 }]),
    });
    expect(chatVisual("자산 비중 조정 이유는?", reply, { ...data, proposalAsOf: "2024-12-20" })).toMatchObject({
      title: "내 자산 비중 상위",
      compare: false,
    });
  });

  it("백테스트 기간과 확인된 위험 값을 그대로 표시한다", () => {
    expect(chatVisual("백테스트 수익률 그래프", reply, data)).toMatchObject({
      kind: "trend", result: 0.17, values: [0, 0.17], caption: "2025-01-02 – 2025-12-30",
    });
    expect(chatVisual("위험 지표를 보여줘", reply, data)).toMatchObject({ rows: [{ label: "VaR 95%", value: 0.035 }] });
  });

  it("거절, 관련 없는 질문과 보유 자산이 없는 경우 차트를 붙이지 않는다", () => {
    expect(chatVisual("내 포트폴리오", { ...reply, reply: "도와드릴 수 없어요." }, data)).toBeUndefined();
    expect(chatVisual("안녕하세요", reply, data)).toBeUndefined();
    expect(chatVisual("내 포트폴리오", { ...reply, context: { ...reply.context, holdings: false } }, data)).toBeUndefined();
  });
});
