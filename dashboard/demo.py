"""실제 산출물이 없을 때 흐름을 둘러보기 위한 데모 응답. 화면에는 항상 '데모'로 표시한다.

APIClient와 같은 메서드 이름을 써서 화면 코드를 바꾸지 않고 바꿔 끼울 수 있다.
숫자는 고정 시드로 만든 예시이며 실제 모델 결과가 아니다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dashboard.api_client import APIError

AS_OF = "2025-11-28T06:30:00Z"
ASSETS = (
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
)
# 최근 리밸런싱 비중(현재)과 엔진 제안 비중. 합계는 현금 포함 1이다.
CURRENT = (0.24, 0.06, 0.08, 0.07, 0.10, 0.05, 0.06, 0.08, 0.04, 0.04, 0.08, 0.06)
PROPOSED = (0.17, 0.05, 0.08, 0.06, 0.13, 0.06, 0.06, 0.12, 0.03, 0.03, 0.07, 0.08)
CURRENT_CASH, PROPOSED_CASH = 0.04, 0.06
STRATEGIES = ("PPO", "MVO", "동일가중", "벤치마크")


def _weights(values, cash):
    return {
        "asset_weights": [{"asset": a, "weight": w} for a, w in zip(ASSETS, values)],
        "cash_weight": cash,
    }


def _days():
    end = pd.Timestamp(AS_OF)
    return pd.bdate_range(end=end.normalize(), periods=250, tz="UTC") + pd.Timedelta(hours=6.5)


def _walk(rng, mu, sd, count):
    return np.cumprod(1 + rng.normal(mu, sd, count)) - 1


def _points(days, values, series):
    return [
        {"timestamp": day.isoformat(), "value": float(value), "series": series}
        for day, value in zip(days, values)
    ]


def _sections():
    rng = np.random.default_rng(12)
    days = _days()
    curves = {
        name: _walk(rng, mu, sd, len(days))
        for name, mu, sd in (
            ("PPO", 4.5e-4, 7e-3),
            ("MVO", 3.5e-4, 6.5e-3),
            ("동일가중", 3e-4, 8e-3),
            ("벤치마크", 2.8e-4, 9.5e-3),
        )
    }
    ppo = curves["PPO"]
    drawdown = (1 + ppo) / np.maximum.accumulate(1 + ppo) - 1

    def metrics(curve):
        returns = np.diff(1 + curve) / (1 + curve[:-1])
        vol = float(returns.std() * np.sqrt(252))
        mean = float(returns.mean() * 252)
        dd = float(-(((1 + curve) / np.maximum.accumulate(1 + curve)) - 1).min())
        return {
            "cumulative_return": float(curve[-1]),
            "cagr": float(curve[-1]),
            "volatility": vol,
            "var_95": float(-np.quantile(returns, 0.05)),
            "cvar_95": float(-returns[returns <= np.quantile(returns, 0.05)].mean()),
            "mdd": dd,
            "sharpe": mean / vol,
            "sortino": mean / vol * 1.3,
            "calmar": mean / dd,
            "alpha": 0.01,
            "beta": 0.8,
            "information_ratio": 0.3,
        }

    features = [
        f"{kind}__{asset}" for kind in ("rsi14", "macd", "volatility20") for asset in ASSETS
    ]
    importance = sorted(
        ({"feature": name, "mean_abs_shap": float(abs(rng.normal(0, 0.12)))} for name in features),
        key=lambda item: -item["mean_abs_shap"],
    )[:12]
    return {
        "portfolio": {
            "weights": _weights(CURRENT, CURRENT_CASH),
            "cumulative_returns": _points(days, ppo, "portfolio"),
        },
        "rl_performance": {
            "learning_curve": [
                {
                    "step": step * 2000,
                    "value": float(-4 + 7 * (1 - np.exp(-step / 14))),
                    "series": "log_return",
                }
                for step in range(51)
            ],
            "metrics": [{"strategy": name, "metrics": metrics(c)} for name, c in curves.items()],
            "comparison": [p for name, c in curves.items() for p in _points(days, c, name)],
        },
        "shap": {
            "summary": importance,
            "force": [
                {"feature": "volatility20__SPY", "contribution": -0.21},
                {"feature": "macd__GLD", "contribution": 0.14},
                {"feature": "rsi14__SPY", "contribution": -0.09},
                {"feature": "volatility20__IEF", "contribution": 0.06},
            ],
            "base_value": 0.12,
            "prediction": 0.02,
            "output": "SPY",
            "unit": "raw_policy_mean_logit",
        },
        "anova": {
            "results": [
                {"effect": "보상 함수", "F": 7.9, "p": 0.002, "eta_squared": 0.19},
                {"effect": "전략", "F": 3.4, "p": 0.03, "eta_squared": 0.08},
                {"effect": "전략×국면", "F": 1.1, "p": 0.36, "eta_squared": 0.02},
            ],
            "diagnostics": [
                {"test": "Shapiro-Wilk", "p": 0.38, "violated": False},
                {"test": "Levene", "p": 0.11, "violated": False},
            ],
            "tukey": [
                {
                    "group1": "PPO",
                    "group2": "동일가중",
                    "meandiff": 0.11,
                    "p_adj": 0.04,
                    "reject": True,
                }
            ],
            "metric": "sharpe",
            "alpha": 0.05,
        },
        "risk_monitor": {
            "var_95": 0.016,
            "cvar_95": 0.024,
            "var_limit": 0.025,
            "cvar_limit": 0.035,
            "mdd_limit": 0.15,
            "drawdown": _points(days, drawdown, "PPO"),
            "safeguard_events": [],
            "tags": [
                {
                    "asset": "SPY",
                    "event_type": "sharp_move",
                    "severity": 0.62,
                    "confidence": 0.8,
                    "published_at": days[-5].isoformat(),
                    "available_at": days[-5].isoformat(),
                    "trace_id": "demo-tag-1",
                    "source_url": "https://example.com/demo-news",
                }
            ],
        },
    }


class DemoClient:
    """읽기 전용 데모 응답. 계정·리서치처럼 실제 서버가 필요한 기능은 지원하지 않는다."""

    demo = True
    correlation_id = "demo"

    def __init__(self):
        self._sections = _sections()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def close(self):
        pass

    def health(self):
        return {"status": "ok", "services": {"dashboard": True, "optimizer": True}}

    def section(self, name):
        return {
            "section": name,
            "as_of": AS_OF,
            "model_id": "demo",
            "artifact_version": "d" * 64,
            "data": self._sections[name],
            "plots": [],
        }

    def plot(self, section, plot_id):
        raise APIError("not_found", "demo has no plots", self.correlation_id, 404)

    def optimize(self, as_of=None):
        return {"model_id": "demo", "as_of": AS_OF, "weights": _weights(PROPOSED, PROPOSED_CASH)}

    def explain(self, asset, as_of, top_k=10):
        data = self._sections["shap"]
        return {
            "model_id": "demo",
            "output": asset,
            "timestamp": AS_OF,
            "unit": "raw_policy_mean_logit",
            "base_value": data["base_value"],
            "prediction": data["prediction"],
            "contributions": data["force"][:top_k],
            "group_contributions": {"volatility20": -0.15, "macd": 0.14, "rsi14": -0.09},
        }

    def backtest(self, strategy, window):
        names = {"ppo": "PPO", "mvo": "MVO", "equal_weight": "동일가중", "benchmark": "벤치마크"}
        record = next(
            item
            for item in self._sections["rl_performance"]["metrics"]
            if item["strategy"] == names[strategy]
        )
        return {
            "strategy": strategy,
            "window": window,
            "start": "2024-12-31T15:00:00Z",
            "end": AS_OF,
            "metrics": record["metrics"],
        }

    def research(self, question, as_of):
        raise APIError("service_unavailable", "demo", self.correlation_id, 503)

    def research_job(self, job_id):
        raise APIError("service_unavailable", "demo", self.correlation_id, 503)
