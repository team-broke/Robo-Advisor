"""Regression checks for the holdout comparison and its uncertainty."""

import numpy as np
import pandas as pd
import pytest

from scripts.audit_frozen_2026 import COMPARISONS, paired_intervals


def test_paired_intervals_are_exactly_zero_for_identical_returns():
    series = np.array([-0.012, 0.003, 0.001, 0.008, -0.007, 0.009, -0.01, 0.02, 0.002, -0.004])
    ledger = pd.DataFrame({name: series for name in ("ppo", "equal", "market", "mvo")})
    intervals = paired_intervals(ledger, 4, draws=501)
    assert intervals == {name: [0.0, 0.0] for name in COMPARISONS}


def test_paired_intervals_reject_mismatched_dates():
    ledger = pd.DataFrame(
        {name: [0.001, 0.002, 0.003] for name in ("ppo", "equal", "market", "mvo")}
    )
    ledger.loc[1, "mvo"] = np.nan
    with pytest.raises(ValueError, match="finite matched returns"):
        paired_intervals(ledger, 2)
