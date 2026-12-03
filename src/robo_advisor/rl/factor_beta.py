"""Causal technical-factor exposures for the optional PPO research arms."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

FACTOR_NAMES = ("momentum", "volatility", "trend")
FACTOR_WINDOW = 20
BETA_WINDOW = 60
BETA_LIMIT = 10.0
FACTOR_REWARD_WEIGHT = 0.25


def factor_beta_panel(returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return asset-major betas and benchmark-relative factor scores for each decision.

    Fits y[s] against features[s-1] through s=t-1; features[t] score the fitted model at t.
    Return units are percentage log returns. A unit ridge penalty stabilizes the standardized fit.
    """
    log_returns = 100 * np.log1p(returns.where(returns > -1))
    log_prices = log_returns.fillna(0).cumsum()
    rolling = log_returns.rolling(FACTOR_WINDOW)
    features = np.stack(
        (
            rolling.sum().to_numpy(),
            rolling.std(ddof=0).to_numpy(),
            (log_prices - log_prices.rolling(FACTOR_WINDOW).mean()).to_numpy(),
        ),
        axis=-1,
    )
    n_rows, n_assets = returns.shape
    n_factors = len(FACTOR_NAMES)
    betas = np.zeros((n_rows, n_assets, n_factors))
    forecast = np.zeros((n_rows, n_assets))
    if n_rows <= BETA_WINDOW + 1:
        return betas, forecast
    for i in range(n_assets):
        series = features[:, i]
        x = sliding_window_view(series[:-2], BETA_WINDOW, axis=0).swapaxes(1, 2)
        y = sliding_window_view(log_returns.iloc[1:-1, i].to_numpy(), BETA_WINDOW)
        current = series[BETA_WINDOW + 1 :]
        valid = (
            np.isfinite(x).all(axis=(1, 2))
            & np.isfinite(y).all(axis=1)
            & np.isfinite(current).all(axis=1)
        )
        x, y = x[valid], y[valid]
        center = x.mean(axis=1)
        scale = np.maximum(x.std(axis=1), 1e-8)
        z = (x - center[:, None, :]) / scale[:, None, :]
        gram = z.swapaxes(1, 2) @ z + np.eye(n_factors)
        rhs = z.swapaxes(1, 2) @ (y - y.mean(axis=1, keepdims=True))[:, :, None]
        fitted = np.clip(np.linalg.solve(gram, rhs)[..., 0], -BETA_LIMIT, BETA_LIMIT)
        rows = BETA_WINDOW + 1 + np.flatnonzero(valid)
        betas[rows, i] = fitted
        current_z = np.clip((current[valid] - center) / scale, -3, 3)
        forecast[rows, i] = (fitted * current_z).sum(axis=1)
    market_vol = (
        log_returns.mean(axis=1).shift(1).rolling(FACTOR_WINDOW).std(ddof=0).fillna(0).to_numpy()
    )
    relative = forecast - forecast.mean(axis=1, keepdims=True)
    scores = np.clip(relative / np.maximum(market_vol[:, None], 0.25), -2, 2)
    # A fully invested equal-weight portfolio has zero factor bonus, including after clipping.
    scores -= scores.mean(axis=1, keepdims=True)
    return betas, scores
