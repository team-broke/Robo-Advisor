import { describe, expect, it } from "vitest";

import { featureLabel } from "@/lib/dashboard";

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
