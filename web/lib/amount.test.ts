import { describe, expect, it } from "vitest";

import { parseAmount, readableWon } from "./amount";

describe("금액 입력 해석", () => {
  it.each([
    ["6,000,000", 6_000_000],
    ["6000000원", 6_000_000],
    ["600만", 6_000_000],
    ["600만원", 6_000_000],
    ["1억 2000만", 120_000_000],
    ["1.5억", 150_000_000],
    ["3천만", 30_000_000],
    ["2억5000만3000", 250_003_000],
    ["", 0],
  ])("%s → %d", (text, expected) => expect(parseAmount(text)).toBe(expected));

  it.each(["abc", "만", "1억억", "-500"])("%s는 해석하지 않는다", (text) => expect(parseAmount(text)).toBeNull());

  it("읽기 쉬운 금액", () => {
    expect(readableWon(123_450_000)).toBe("1억 2,345만 원");
    expect(readableWon(6_000_000)).toBe("600만 원");
    expect(readableWon(5_000)).toBe("5,000원");
    expect(readableWon(0)).toBe("0원");
  });
});
