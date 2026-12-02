"""Collect raw Yahoo histories for the fixed US sector rotation research universe."""

import argparse
from pathlib import Path

import yfinance as yf

SECTORS = ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY")
START = "2007-01-01"
END = "2026-01-01"


def collect(output):
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    for asset in ("SPY", *SECTORS):
        path = output / f"{asset}.csv"
        if path.exists():
            continue
        history = yf.Ticker(asset).history(start=START, end=END, auto_adjust=False, timeout=25)
        if history.empty or "Adj Close" not in history:
            raise ValueError(f"{asset}: historical open, close and adjusted close are required")
        history.index = history.index.date
        history.to_csv(path, index_label="Date")
        print(f"{asset}: {len(history)} sessions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    collect(parser.parse_args().output)
