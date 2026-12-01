"""Risk constraints for the synthetic allocation demonstration."""

import numpy as np

from robo_advisor.api.accounts import RISK_TYPES
from robo_advisor.experiments.synthetic_team12 import ASSETS, GROUPS

PROFILES = tuple(label for _, label in RISK_TYPES)
LIMITS = dict(zip(PROFILES, ((0.32, 0.20), (0.44, 0.15), (0.58, 0.10), (0.72, 0.06), (0.90, 0.03))))
RISKY = list(GROUPS["equity"] + GROUPS["alternatives"])
BONDS = list(GROUPS["bonds"])


def personalize(weights, profile):
    """Limit combined equity/alternatives and reserve a minimum cash weight."""
    result = np.asarray(weights, dtype=float).copy()
    if (
        result.shape != (len(ASSETS) + 1,)
        or not np.isfinite(result).all()
        or (result < 0).any()
        or not np.isclose(result.sum(), 1, atol=1e-10, rtol=0)
    ):
        raise ValueError("Expected 12 long-only asset weights plus cash summing to one")
    limit, floor = LIMITS[profile]
    reasons = []
    if result[-1] < floor:
        result[:-1] *= (1 - floor) / result[:-1].sum()
        result[-1] = floor
        reasons.append("minimum_cash")
    risk = result[RISKY].sum()
    if risk > limit:
        result[RISKY] *= limit / risk
        bonds = result[BONDS]
        shares = bonds / bonds.sum() if bonds.sum() else np.full(len(BONDS), 1 / len(BONDS))
        result[BONDS] += (risk - limit) * shares
        reasons.append("maximum_equity_and_alternatives")
    return result, reasons
