import pandas as pd
import pytest

from scripts.w2_credit_signal import credit_month_at, snapshot_change, vintage_date


@pytest.mark.leakage
def test_credit_order_uses_only_completed_vintage_days():
    february, march = pd.period_range("2025-02", "2025-03", freq="M")
    targets = {february: 0.45, march: 0.75}
    march_valuation = pd.Timestamp("2025-03-04 15:30", tz="Asia/Seoul")
    available = pd.Timestamp("2025-02-28 00:00", tz="America/Chicago")

    assert (
        credit_month_at(targets, available - pd.Timedelta(seconds=1), march_valuation) == february
    )
    assert credit_month_at(targets, available, march_valuation) == march


def test_snapshot_change_uses_21_published_observations(tmp_path):
    month = pd.Period("2025-03", freq="M")
    vintage = vintage_date(month)
    dates = pd.date_range(end=vintage, periods=24)
    column = f"BAA10Y_{vintage:%Y%m%d}"
    frame = pd.DataFrame({"observation_date": dates, column: range(len(dates))})
    frame.loc[[7, 8], column] = float("nan")
    path = tmp_path / "snapshot.csv"
    frame.to_csv(path, index=False)

    assert snapshot_change(path, month) == (23, vintage)
    frame.loc[23, "observation_date"] = vintage + pd.Timedelta(days=1)
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="invalid vintage observation dates"):
        snapshot_change(path, month)


def test_snapshot_requires_exact_vintage_column(tmp_path):
    path = tmp_path / "snapshot.csv"
    path.write_text("observation_date,BAA10Y_20250228\n2025-02-24,1.65\n")
    with pytest.raises(ValueError, match="expected the requested ALFRED vintage column"):
        snapshot_change(path, pd.Period("2025-03", freq="M"))
