import { describe, expect, it } from "vitest";

import { anovaRows, anovaTestLabel, featureLabel, strategyLabel } from "@/lib/dashboard";

const name = (asset: string) => ({ SPY: "미국 S&P500", GLD: "금" })[asset] ?? asset;

describe("featureLabel", () => {
  it("학습 환경 관측 이름을 한국어로 보여준다", () => {
    expect(featureLabel("simple_return_lag_0__SPY", name)).toBe("미국 S&P500 당일 수익률");
    expect(featureLabel("simple_return_lag_3__GLD", name)).toBe("금 3일 전 수익률");
    expect(featureLabel("rsi_fraction__SPY", name)).toBe("미국 S&P500 RSI");
    expect(featureLabel("macd_price_normalized__GLD", name)).toBe("금 MACD");
    expect(featureLabel("weight__CASH", name)).toBe("현금 현재 비중");
  });

  it("기존 이름과 모르는 이름도 그대로 처리한다", () => {
    expect(featureLabel("volatility20__SPY", name)).toBe("미국 S&P500 20일 변동성");
    expect(featureLabel("unknown", name)).toBe("unknown");
  });
});

describe("anovaRows", () => {
  it("검정 번호와 효과로 고유한 id를 만들고 잔차는 뺀다", () => {
    const rows = anovaRows([
      { test_id: "2", effect: "strategy", F: 0.7, p: 0.48, eta_squared: 0.01 },
      { test_id: "3", effect: "strategy", F: 0.8, p: 0.46, eta_squared: 0.02 },
      { test_id: "3", effect: "regime", F: 5.7, p: 0.005, eta_squared: 0.11 },
      { test_id: "3", effect: "Residual" },
    ]);
    expect(rows.map((r) => r.id)).toEqual(["2:strategy", "3:strategy", "3:regime"]);
    expect(new Set(rows.map((r) => r.id)).size).toBe(rows.length);
    expect(rows[2].label).toContain("시장 국면");
  });

  it("검정 번호가 없던 예전 묶음은 순서대로 번호를 붙인다", () => {
    expect(anovaRows([{ effect: "reward" }, { effect: "strategy" }]).map((r) => r.id)).toEqual([
      "1:reward",
      "2:strategy",
    ]);
    expect(anovaTestLabel("3")).toBe("검정 3 · 전략 × 시장 국면");
    expect(anovaTestLabel("1", "schedule")).toBe("검정 1 · 학습 일정");
  });
});

describe("strategyLabel", () => {
  it("전략 키를 화면 이름으로 바꾸고 모르는 키는 그대로 둔다", () => {
    expect(["ppo", "mvo", "equal_weight", "other"].map(strategyLabel)).toEqual(["PPO", "MVO", "동일가중", "other"]);
  });
});
