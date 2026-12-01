"""Correlated, deterministic market fixtures for the synthetic PPO demonstration."""

import numpy as np
import pandas as pd
from robo_advisor.features.dataset import TEAM12_ASSETS
from robo_advisor.features.indicators import calculate_macd, calculate_rsi

ASSETS = tuple(f"SYNTH_{name}" for name in TEAM12_ASSETS)
GROUPS = {
    "equity": (0, 1, 2, 3, 10),
    "bonds": (4, 5, 6, 11),
    "alternatives": (7, 8, 9),
    "cash": (12,),
}
REGIMES = (
    "bull",
    "bear",
    "flat",
    "high_volatility",
    "equity_rally",
    "bond_rally",
    "gold_rally",
    "commodity_rally",
    "reit_rally",
    "regime_shift",
    "equity_down_bonds_up",
    "correlation_shift",
)


def market_fixture(seed=42):
    """Generate raw features and independently labelled Train, Validation and Test periods."""
    rng = np.random.default_rng(seed)
    codes = np.concatenate(
        [np.zeros(60, dtype=int), *(np.repeat(np.arange(12), n) for n in (70, 40, 40))]
    )
    market = rng.normal(0, 0.003, len(codes))
    factors = rng.normal(0, [0.003, 0.0015, 0.0035], (len(codes), 3))
    changes = rng.normal(0, 0.0015, (len(codes), len(ASSETS)))
    drifts = (
        np.array(
            [
                [14, 6, 9],
                [-16, -5, -10],
                [0, 0, 0],
                [1, 1, 1],
                [20, 1, 3],
                [1, 13, 2],
                [1, 1, 2],
                [1, 1, 2],
                [1, 1, 2],
                [-14, 4, -5],
                [-13, 10, -4],
                [3, 3, 3],
            ]
        )
        / 10000
    )
    for group, columns in enumerate(tuple(GROUPS.values())[:3]):
        exposure = np.full(len(codes), (0.8, 0.24, 0.5)[group])
        exposure[codes == 11] = (-0.35, 0.90, 0.70)[group]
        noise = market * exposure + factors[:, group]
        noise[codes == 3] *= 2.3
        changes[:, columns] += (drifts[codes, group] + noise)[:, None]
    for code, column in ((6, 7), (7, 8), (8, 9)):
        changes[codes == code, column] += 0.0028
    jumps = np.flatnonzero((codes == 9) & (np.r_[-1, codes[:-1]] != 9))
    changes[jumps + 4, :4] -= 0.045
    dates = (
        pd.bdate_range("2018-01-02", periods=len(codes), tz="Asia/Seoul")
        + pd.Timedelta(hours=15, minutes=30)
    ).tz_convert("UTC")
    logs = pd.DataFrame(changes, index=dates, columns=ASSETS)
    prices = 100 * np.exp(logs.cumsum())
    features = {}
    for asset in ASSETS:
        price = prices[asset]
        macd = calculate_macd(price)
        features.update(
            {
                f"{asset}__log_return": logs[asset],
                f"{asset}__rsi14": calculate_rsi(price),
                f"{asset}__macd": macd.macd,
                f"{asset}__macd_signal": macd.macd_signal,
                f"{asset}__macd_hist": macd.macd - macd.macd_signal,
                f"{asset}__volatility20": logs[asset].rolling(20).std(ddof=0),
            }
        )
    features = pd.DataFrame(features).iloc[60:]
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Synthetic features must be finite after warmup")
    native = {
        out: features[[f"{asset}__{field}" for asset in ASSETS]].set_axis(ASSETS, axis=1)
        for out, field in (("returns", "log_return"), ("rsi", "rsi14"), ("macd", "macd"))
    }
    native["returns"] = np.expm1(native["returns"])
    idx = features.index
    labels = pd.Series(np.array(REGIMES)[codes[60:]], index=idx, name="scenario")
    return native, features, labels, [idx[0], idx[840], idx[1320], idx[-1] + pd.Timedelta(days=1)]
