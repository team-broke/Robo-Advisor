"""Collect private Yahoo/Naver prices and ALFRED vintages for the frozen PPO study."""

from __future__ import annotations

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from robo_advisor.data.next_open_assets import W2_HISTORICAL_ASSETS
from scripts.build_next_open_tape import fx_rows
from scripts.collect_historical_w2 import FRED_CSV_URL, collect_kodex

ALFRED_URL = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"


def new_session():
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=0.4)))
    return session


def collect_prices(output, start, end, *, index_from):
    def save(ticker):
        if ticker == "KODEX_200":
            with new_session() as session:
                frame = collect_kodex(session, start=start.isoformat(), end=end.isoformat())
        else:
            begin = index_from if ticker.startswith("^") else start
            frame = yf.Ticker(ticker).history(
                start=begin.isoformat(), end=end.isoformat(), auto_adjust=False, timeout=20
            )
            frame.index = frame.index.date if not frame.empty else frame.index
        if frame.empty:
            raise ValueError(f"missing {ticker} data")
        frame.to_csv(output / f"{ticker}.csv", index_label="Date")
        print(f"{ticker} {len(frame)} records", flush=True)

    yf.config.debug.hide_exceptions = False
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(save, (*W2_HISTORICAL_ASSETS, "^KS11", "^GSPC")))


def collect_fx(output, start, end):
    with new_session() as session:
        response = session.get(
            FRED_CSV_URL,
            params={
                "id": "DEXKOUS",
                "cosd": (start - timedelta(days=17)).isoformat(),
                "coed": (end - timedelta(days=1)).isoformat(),
            },
            timeout=25,
        )
        response.raise_for_status()
    raw = pd.read_csv(io.BytesIO(response.content))
    observations = raw.dropna(subset=["DEXKOUS"])
    source = pd.Series(
        observations["DEXKOUS"].to_numpy(),
        index=pd.to_datetime(observations["observation_date"]).dt.date,
    )
    (output / "DEXKOUS.csv").write_bytes(response.content)
    vintages = sorted(
        {row["release_id"] for row in fx_rows(source) if row["release_id"] < end.strftime("%Y%m%d")}
    )
    vintage_dir = output / "alfred"
    vintage_dir.mkdir(mode=0o700)

    def fetch(key):
        vintage = pd.to_datetime(key, format="%Y%m%d").date()
        with new_session() as session:
            response = session.get(
                ALFRED_URL,
                params={
                    "id": "DEXKOUS",
                    "cosd": (vintage - timedelta(days=16)).isoformat(),
                    "coed": vintage.isoformat(),
                    "vintage_date": vintage.isoformat(),
                },
                timeout=25,
            )
            response.raise_for_status()
        if f"DEXKOUS_{key}" not in response.text.splitlines()[0]:
            raise ValueError(f"unexpected ALFRED column for vintage {key}")
        (vintage_dir / f"DEXKOUS-{key}.csv").write_bytes(response.content)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, vintages))
    print(f"ALFRED {len(vintages)} archived vintages")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pretraining-coverage", action="store_true")
    args = parser.parse_args()
    freeze = json.loads(args.freeze.read_bytes())
    args.output.mkdir(mode=0o700, parents=True)
    if args.pretraining_coverage:
        start, end = date(2005, 1, 1), date(2007, 11, 30)
        collect_prices(args.output, start, end, index_from=start)
    else:
        start = date.fromisoformat(freeze["test_start_inclusive_seoul"])
        end = date.fromisoformat(freeze["test_end_exclusive_seoul"])
        collect_prices(args.output, start, end, index_from=start - timedelta(days=17))
        collect_fx(args.output, start, end)


if __name__ == "__main__":
    main()
