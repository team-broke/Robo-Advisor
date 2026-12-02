"""Collect and read date-pinned ALFRED credit spreads for W2 monthly replays."""

import argparse
import hashlib
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

SERIES = "BAA10Y"
URL = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"
MONTHS = pd.period_range("2021-01", "2025-12", freq="M")
BASE_EQUITY = 0.60


def vintage_date(month):
    # Two calendar days before the scheduled allocation month.
    return month.start_time - pd.Timedelta(days=2)


def vintage_path(directory, month):
    return directory / f"{SERIES}-{vintage_date(month):%Y-%m-%d}.csv"


def vintage_url(month):
    vintage = vintage_date(month)
    query = {
        "id": SERIES,
        "cosd": (vintage - pd.Timedelta(days=90)).date().isoformat(),
        "coed": vintage.date().isoformat(),
        "vintage_date": vintage.date().isoformat(),
    }
    return f"{URL}?{urlencode(query)}"


def snapshot_change(path, month):
    vintage = vintage_date(month)
    column = f"{SERIES}_{vintage:%Y%m%d}"
    frame = pd.read_csv(path)
    if list(frame.columns) != ["observation_date", column]:
        raise ValueError(f"{path.name}: expected the requested ALFRED vintage column")
    dates = pd.DatetimeIndex(pd.to_datetime(frame["observation_date"], format="%Y-%m-%d"))
    if (
        dates.hasnans
        or not dates.is_unique
        or not dates.is_monotonic_increasing
        or (dates > vintage).any()
        or (dates < vintage - pd.Timedelta(days=90)).any()
    ):
        raise ValueError(f"{path.name}: invalid vintage observation dates")
    values = pd.Series(pd.to_numeric(frame[column], errors="raise").array, index=dates).dropna()
    if len(values) < 22 or not np.isfinite(values).all() or (vintage - values.index[-1]).days > 10:
        raise ValueError(f"{path.name}: missing recent history for the 21-observation change")
    return round(float(values.iloc[-1] - values.iloc[-22]), 8), values.index[-1]


def load_credit_signal(directory):
    targets, evidence = {}, []
    for month in MONTHS:
        path = vintage_path(directory, month)
        change, observed = snapshot_change(path, month)
        equity = BASE_EQUITY
        if change >= 0.10:
            equity = 0.45
        elif change <= -0.10:
            equity = 0.75
        targets[month] = equity
        evidence.append(
            {
                "decision_month": str(month),
                "series": SERIES,
                "vintage_date": vintage_date(month).date().isoformat(),
                "latest_observation": observed.date().isoformat(),
                "change_pp": change,
                "target_equity": equity,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "url": vintage_url(month),
            }
        )
    return targets, evidence


def credit_month_at(targets, decision_at, valuation_at):
    """Use only vintages whose entire St. Louis calendar day has elapsed."""
    month = pd.Period(valuation_at.tz_convert("Asia/Seoul").strftime("%Y-%m"), freq="M")
    if month not in targets:
        raise ValueError(f"missing credit vintage for {month}")
    available_on = (vintage_date(month) + pd.Timedelta(days=1)).tz_localize("America/Chicago")
    if decision_at < available_on:
        month -= 1
    return month


def collect(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for month in MONTHS:
        path = vintage_path(directory, month)
        if not path.exists():
            for attempt in range(3):
                try:
                    with urlopen(vintage_url(month), timeout=15) as response:
                        payload = response.read()
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** (attempt + 1))
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(payload)
            snapshot_change(temporary, month)
            temporary.replace(path)
            time.sleep(1)
        else:
            snapshot_change(path, month)
    print(f"Validated {len(MONTHS)} {SERIES} vintages in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    collect(parser.parse_args().output)
