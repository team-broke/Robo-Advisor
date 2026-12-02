import numpy as np
import pandas as pd
import pytest

from scripts.report_w2_market_exposure import EQUITY, volatility_target


def equity_returns():
    index = pd.date_range("2020-01-01", periods=350, freq="B", tz="UTC")
    return pd.DataFrame(
        {asset: np.resize([0.01, -0.01], len(index)) for asset in EQUITY}, index=index
    )


@pytest.mark.leakage
def test_volatility_target_ignores_future_returns():
    original = equity_returns()
    shocked = original.copy()
    shocked.iloc[300:] *= 10
    pd.testing.assert_series_equal(
        volatility_target(original).iloc[:300], volatility_target(shocked).iloc[:300]
    )
    assert volatility_target(shocked).iloc[300] < volatility_target(original).iloc[300]


def test_volatility_target_bounds_and_warmup():
    returns = equity_returns()
    returns.iloc[-40:] *= 0.1
    targets = volatility_target(returns)
    assert targets.iloc[0] == 0.60
    assert targets.iloc[-1] == 0.85
    returns.iloc[-20:] *= 100
    assert volatility_target(returns).iloc[-1] == 0.35
