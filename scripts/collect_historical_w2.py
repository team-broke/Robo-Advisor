"""Collect W2 11-asset research sources into a private directory."""

from __future__ import annotations

import argparse
import io
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from robo_advisor.data.next_open_assets import W2_HISTORICAL_ASSETS

START = "2007-01-01"
END = "2026-01-01"
NAVER_PRICE_URL = "https://m.stock.naver.com/api/stock/069500/price"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
CALENDAR_VERSION = "4.5.8"
# Published one-off closures missing from this version of the reference calendar.
EXTRA_CLOSURES = {"XKRX": ["2025-01-27", "2025-06-03"], "XNYS": ["2025-01-09"]}
MISSED_CSAT = ["2021-11-18", "2022-11-17", "2023-11-16", "2024-11-14", "2025-11-13"]


def collect_kodex(session, *, start=START, end=END):
    """Read the daily trading quotes, which carry unadjusted Korean-won OHLC."""
    columns = {
        "openPrice": "Open",
        "highPrice": "High",
        "lowPrice": "Low",
        "closePrice": "Close",
        "accumulatedTradingVolume": "Volume",
    }
    rows = {}
    previous = "9999-12-31"
    page = 1
    while previous > start:
        response = session.get(NAVER_PRICE_URL, params={"pageSize": 50, "page": page}, timeout=25)
        response.raise_for_status()
        quotes = response.json()
        if not quotes:
            raise ValueError(f"Naver prices ended before the required {start} coverage")
        for quote in quotes:
            day = date.fromisoformat(quote["localTradedAt"]).isoformat()
            if day >= previous:
                raise ValueError(f"overlapping or unordered Naver pages at {day}")
            if start <= day < end:
                rows[day] = {
                    name: int(str(quote[key]).replace(",", "")) for key, name in columns.items()
                }
            previous = day
        page += 1
    return pd.DataFrame.from_dict(rows, orient="index").sort_index().rename_axis("Date")


def collect_calendars(output):
    import exchange_calendars

    if exchange_calendars.__version__ != CALENDAR_VERSION:
        raise ValueError(f"Use exchange-calendars=={CALENDAR_VERSION} for reproducible sessions")
    for market, exchange in (("KRX", "XKRX"), ("US", "XNYS")):
        schedule = exchange_calendars.get_calendar(exchange, start=START, end="2025-12-31").schedule
        schedule = schedule.drop(index=pd.to_datetime(EXTRA_CLOSURES[exchange]), errors="ignore")
        schedule = schedule[["open", "close"]].copy()
        if market == "KRX":
            # The 2017 exam moved by a week after the Pohang earthquake.
            schedule.loc["2017-11-16"] -= timedelta(hours=1)
            schedule.loc[pd.to_datetime(MISSED_CSAT)] += timedelta(hours=1)
        schedule.to_csv(output / f"{market}_sessions.csv", index_label="Date")


def collect(output):
    import yfinance as yf

    output.mkdir(mode=0o700, parents=True)
    with requests.Session() as session:
        session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=3, backoff_factor=0.5, status_forcelist=[429, 502, 503, 504]
                )
            ),
        )
        collect_kodex(session).to_csv(output / "KODEX_200.csv")
        response = session.get(
            FRED_CSV_URL,
            params={"id": "DEXKOUS", "cosd": "2006-11-01", "coed": "2025-12-31"},
            timeout=60,
        )
        response.raise_for_status()
        if list(pd.read_csv(io.BytesIO(response.content), nrows=0)) != [
            "observation_date",
            "DEXKOUS",
        ]:
            raise ValueError("FRED response does not contain DEXKOUS")
        (output / "DEXKOUS.csv").write_bytes(response.content)
    for asset in W2_HISTORICAL_ASSETS[:-1]:
        frame = yf.Ticker(asset).history(start=START, end=END, auto_adjust=False, timeout=20)
        if frame.empty:
            raise ValueError(f"Yahoo returned no history for {asset}")
        frame.index = frame.index.date
        frame.to_csv(output / f"{asset}.csv", index_label="Date")
    collect_calendars(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    collect(args.output)


if __name__ == "__main__":
    main()
