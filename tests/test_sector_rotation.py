import numpy as np
import pandas as pd
import pytest

from scripts.collect_sector_rotation import SECTORS
from scripts.report_sector_rotation import ASSETS, allocation, sector_ranks


@pytest.mark.leakage
def test_sector_ranks_skip_latest_21_sessions():
    index = pd.date_range("2020-01-01", periods=320, freq="B", tz="UTC")
    prices = pd.DataFrame(
        {asset: 100 + np.arange(len(index)) * (number + 1) for number, asset in enumerate(SECTORS)},
        index=index,
    )
    shocked = prices.copy()
    shocked.loc[index[-21] :, "XLB"] *= 100
    pd.testing.assert_frame_equal(sector_ranks(shocked), sector_ranks(prices))
    assert (sector_ranks(prices).iloc[-1] <= 3).sum() == 3


def test_sector_allocation_preserves_regional_target_and_is_long_only():
    target = allocation(SECTORS[:3])
    np.testing.assert_allclose(target.sum(), 1.0)
    assert target[ASSETS.index("KODEX_200")] == 0.5
    assert target[ASSETS.index("SPY")] == target[-1] == 0.0
    assert np.count_nonzero(target) == 4
    assert np.all(target >= 0)
