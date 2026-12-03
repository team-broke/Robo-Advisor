import { describe, expect, it } from "vitest";

import { waitingMessage } from "./research";

describe("waitingMessage", () => {
  it("단계에 맞는 대기 문구를 보여준다", () => {
    expect(waitingMessage({ status: "queued" })).toBe("리서치가 대기 중이에요.");
    expect(waitingMessage({ status: "running", stage: "searching" })).toContain("근거를 찾고");
    expect(waitingMessage({ status: "running", stage: "refining" })).toContain("더 나은 답변을 생각하고 있어요");
    expect(waitingMessage({ status: "running" })).toContain("근거를 찾고");
  });
});
