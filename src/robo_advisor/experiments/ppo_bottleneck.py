"""Research-only measurements. Production action and reward defaults stay in rl."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from robo_advisor.rl.environment import target_weights_from_logits
from robo_advisor.rl.rewards import calculate_reward


def distribution(values):
    values = np.asarray(values, dtype=float).ravel()
    finite = values[np.isfinite(values)]
    result = {"count": int(values.size), "nonfinite": int(values.size - finite.size)}
    if finite.size:
        result.update(
            mean=float(finite.mean()),
            std=float(finite.std()),
            median=float(np.median(finite)),
            p99_abs=float(np.quantile(np.abs(finite), 0.99)),
            max_abs=float(np.abs(finite).max()),
        )
    return result


def action_attribution(logits, current, *, max_tilt=0.03, bands=(0.0, 0.01, 0.02)):
    """Isolate scaling and band on identical observed states, without replaying orders."""
    current = np.asarray(current, dtype=float)
    logits = np.asarray(logits, dtype=float)
    if (
        logits.ndim != 2
        or current.shape != logits.shape
        or logits.shape[0] == 0
        or logits.shape[1] < 2
        or not np.isfinite(logits).all()
        or not np.isfinite(current).all()
    ):
        raise ValueError("aligned finite action and holding matrices are required")
    assets = current.shape[1] - 1
    if not 0 < max_tilt <= 1 / (2 * assets) or any(not 0 <= band < 1 for band in bands):
        raise ValueError("invalid tilt or trade band")
    baseline = np.r_[np.full(assets, 1 / assets), 0.0]
    variants = {
        "softmax": ("softmax", 1),
        "tilt_div20": ("tilt", 1),
        "tilt_div1_clipped": ("tilt", 20),
    }
    result = {}
    for name, (mode, multiplier) in variants.items():
        targets = np.array(
            [
                target_weights_from_logits(
                    np.clip(row * multiplier, -20, 20), assets, mode, max_tilt
                )
                for row in logits
            ]
        )
        move = np.abs(targets - current).max(axis=1)
        result[name] = {
            "l1_from_equal_risky": distribution(np.abs(targets - baseline).sum(axis=1)),
            "max_target_vs_current": distribution(move),
            "band_suppression_rate": {
                str(band): float((move <= band).mean()) if band > 0 else 0.0 for band in bands
            },
        }
    return result


@dataclass
class RewardMoments:
    """Candidate moments are updated after the current transition earns its reward."""

    count: int = 0
    mean: float = 0.0
    second: float = 0.0

    def reward(self, value, variant):
        if variant == "mean_variance":
            return value - 25.0 * (value - self.mean) ** 2 if self.count else value
        if variant != "differential_sharpe":
            raise ValueError("unsupported research reward")
        variance = self.second - self.mean**2
        if self.count < 20 or variance < 1e-8:
            return 0.0
        numerator = self.second * (value - self.mean) - 0.5 * self.mean * (value**2 - self.second)
        return float(np.clip(numerator / variance**1.5, -10.0, 10.0))

    def update(self, value):
        if not np.isfinite(value):
            raise ValueError("reward input must be finite")
        self.count += 1
        rate = 1 / self.count if self.count <= 20 else 0.05
        self.mean += rate * (value - self.mean)
        self.second += rate * (value**2 - self.second)


def reward_trace(returns):
    """Evaluate on one fixed realized path to separate rewards from behavior changes."""
    history = []
    moments = RewardMoments()
    series = {key: [] for key in ("return", "sharpe", "differential_sharpe", "mean_variance")}
    floor_hits = 0
    for value in returns:
        series["return"].append(value)
        series["sharpe"].append(calculate_reward(value, "sharpe", return_history=history))
        floor_hits += len(history) >= 2 and np.std(history[-20:]) <= 1e-8
        for key in ("differential_sharpe", "mean_variance"):
            series[key].append(moments.reward(value, key))
        history.append(value)
        moments.update(value)
    return {
        "sharpe_denominator_floor_hits": int(floor_hits),
        "rewards": {key: distribution(values) for key, values in series.items()},
    }


def monthly_ics(signal, returns, start, end, *, horizon=21):
    """Score disjoint forward blocks wholly inside a partition; use no prices past its end."""
    idx = returns.index
    if (
        not isinstance(idx, pd.DatetimeIndex)
        or idx.tz is None
        or not idx.is_unique
        or not idx.is_monotonic_increasing
        or not idx.equals(signal.index)
        or not signal.columns.equals(returns.columns)
        or horizon < 1
        or pd.Timestamp(start) >= pd.Timestamp(end)
    ):
        raise ValueError("signal, return and partition alignment is invalid")
    local = idx.tz_convert("Asia/Seoul")
    months = local.strftime("%Y-%m")
    candidates = np.flatnonzero(~months.duplicated() & (idx >= start) & (idx < end))
    correlations = []
    last_label_end = -1
    for decision in candidates:
        label_end = decision + horizon
        if label_end >= len(idx) or idx[label_end] >= end or decision < last_label_end:
            continue
        values = signal.iloc[decision].to_numpy()
        label = returns.iloc[decision + 1 : label_end + 1].to_numpy()
        if not np.isfinite(values).all() or not np.isfinite(label).all() or (label <= -1).any():
            continue
        growth = np.log1p(label).sum(axis=0)
        if np.ptp(values) > 0 and np.ptp(growth) > 0:
            correlations.append(float(spearmanr(values, growth).statistic))
            last_label_end = label_end
    return np.asarray(correlations)


def lagged_factor_score(returns):
    """Ridge score from past signal/next-return pairs, with coefficients fixed at t-1."""
    log = np.log1p(returns)
    cumulative = log.fillna(0).cumsum()
    factors = np.stack(
        [
            log.rolling(20).sum(),
            log.rolling(20).std(),
            cumulative - cumulative.rolling(20).mean(),
        ],
        axis=-1,
    )
    result = np.full(returns.shape, np.nan)
    targets = returns.to_numpy()
    for t in range(80, len(returns)):
        for asset in range(returns.shape[1]):
            x = factors[t - 61 : t - 1, asset]
            y = targets[t - 60 : t, asset]
            current = factors[t, asset]
            if not all(np.isfinite(values).all() for values in (x, y, current)):
                continue
            center = x.mean(axis=0)
            scale = np.maximum(x.std(axis=0), 1e-12)
            z = (x - center) / scale
            beta = np.linalg.solve(z.T @ z + np.eye(3), z.T @ (y - y.mean()))
            result[t, asset] = np.clip((current - center) / scale, -3, 3) @ beta
    return pd.DataFrame(result, index=returns.index, columns=returns.columns)
