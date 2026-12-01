import { describe, expect, it } from "vitest";

import { parseMode, resolveTheme } from "@/lib/theme";

describe("theme", () => {
  it("저장 값이 없거나 이상하면 시스템을 따른다", () => {
    expect(parseMode(null)).toBe("system");
    expect(parseMode("light")).toBe("system");
    expect(parseMode("silver")).toBe("silver");
  });

  it("시스템은 OS 설정에 따라 블랙·실버로, 직접 고른 값은 그대로 적용한다", () => {
    expect(resolveTheme("system", true)).toBe("silver");
    expect(resolveTheme("system", false)).toBe("dark");
    expect(resolveTheme("dark", true)).toBe("dark");
    expect(resolveTheme("silver", false)).toBe("silver");
  });
});
