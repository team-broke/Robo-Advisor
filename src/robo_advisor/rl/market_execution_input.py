"""Replay a hash-pinned, point-in-time research execution tape."""

from dataclasses import dataclass
from datetime import timedelta

import pandas as pd

from robo_advisor.data.next_open_assets import DOMESTIC_NEXT_OPEN_ASSETS
from robo_advisor.features.indicators import calculate_macd, calculate_rsi
from robo_advisor.rl.market_execution import (
    ENVIRONMENT_VERSION,
    AssetExecutionTape,
    MarketSessions,
    MarketTape,
    NextOpenPortfolioEnv,
    PointInTimeQuotes,
    _utc_index,
    _utc_time,
)

EXECUTION_FILE = "market_execution.json"


def _series(rows):
    return pd.Series([row["value"] for row in rows], index=_index(rows, "reference_at"))


def _index(rows, field):
    return _utc_index(pd.DatetimeIndex([_utc_time(row[field]) for row in rows]))


def _quotes(block):
    timing = block["timing_status"]
    if timing not in {"verified", "assumed"}:
        raise ValueError("use a verified or assumed timing status on each research quote series")
    rows = block["rows"]
    required, excluded = (
        ("available_at", "assumed_usable_at")
        if timing == "verified"
        else ("assumed_usable_at", "available_at")
    )
    if any(row.get(required) is None or row.get(excluded) is not None for row in rows):
        raise ValueError("actual and assumed quote availability must remain separate")
    return PointInTimeQuotes(
        _series(rows), [_utc_time(row[required]) for row in rows], timing_status=timing
    )


@dataclass(frozen=True)
class ExecutionInput:
    tape: MarketTape
    decisions: pd.DatetimeIndex
    assumed_sources: tuple[str, ...] = ()

    def frames(self):
        marks, _ = self.tape.closing_panel(self.decisions)
        return (
            marks.pct_change(fill_method=None),
            marks.apply(calculate_rsi),
            marks.apply(lambda prices: calculate_macd(prices)["macd"]),
        )

    def environment(self, index, config, tags):
        active = index[config.lookback - 1 :]
        if active.empty:
            raise ValueError("next-open episode lacks lookback")
        expected = self.decisions[(self.decisions >= index[0]) & (self.decisions <= index[-1])]
        if not expected.equals(index.tz_convert("UTC")):
            raise ValueError("next-open partition is not a contiguous slice of the tape")
        return NextOpenPortfolioEnv(
            self.tape,
            self.decisions,
            period_start=active[0],
            period_end=active[-1] + pd.Timedelta(nanoseconds=1),
            reference_decisions=self.decisions,
            risk_tags=tags,
            **config.model_dump(exclude={"training_safeguard"}),
        )

    def check_coverage(self, index, lookback):
        """Require a usable mark and fill throughout the proposed partition."""
        active = index[lookback - 1 :]
        _, evidence = self.tape.closing_panel(active)
        for offset in range(0, len(evidence), len(self.tape.assets)):
            _, stale = self.tape.valuation_prices(evidence[offset : offset + len(self.tape.assets)])
            if stale:
                raise ValueError(f"missing usable valuation open: {stale}")
        for asset, item in self.tape.assets.items():
            sessions = self.tape.sessions[item.market]
            opens = {sessions.next_open(at) for at in active[:-1]}
            for at in opens:
                if at is None or at > active[-1]:
                    raise ValueError(f"execution open leaves the partition: {asset}")
                self.tape.opening_quote(asset, at)


def read_execution(payload, assets):
    """Bind explicit calendars, open fills and release clocks to the native asset order."""
    if payload["version"] != ENVIRONMENT_VERSION or payload["asset_order"] != list(assets):
        raise ValueError("execution tape version or asset order mismatch")
    clocks = {
        name: MarketSessions(_index(rows, "open_at"), _index(rows, "close_at"))
        for name, rows in payload["sessions"].items()
    }
    if set(clocks) != {"KRX", "US"} or set(payload["assets"]) != set(assets):
        raise ValueError("execution tape requires KRX/US calendars and all declared assets")
    entries, assumed, price_bases = {}, [], set()
    for asset in assets:
        block = payload["assets"][asset]
        domestic = asset in DOMESTIC_NEXT_OPEN_ASSETS
        if (block["market"], block["currency"]) != (("KRX", "KRW") if domestic else ("US", "USD")):
            raise ValueError(f"execution market or currency differs for {asset}")
        basis = block["closes"].get("price_basis")
        if basis not in {"split_adjusted_price_only", "total_return_adjusted"} or basis != block[
            "opens"
        ].get("price_basis"):
            raise ValueError(f"execution open and close price bases differ or are unknown: {asset}")
        price_bases.add(basis)
        # Open marks may be assumed, but policy review must cover that assumption.
        opening, closing = _quotes(block["opens"]), _quotes(block["closes"])
        for name, series in (("open", opening), ("close", closing)):
            if series.timing_status == "assumed":
                assumed.append(f"{asset}.{name}")
        values = _series(block["opens"]["rows"])
        field = "available_at" if opening.timing_status == "verified" else "assumed_usable_at"
        entries[asset] = AssetExecutionTape(
            block["market"],
            block["currency"],
            closing,
            values,
            pd.Series([_utc_time(row[field]) for row in block["opens"]["rows"]], values.index),
        )
    if len(price_bases) != 1:
        raise ValueError("research tape mixes price-only and total-return-adjusted assets")
    if payload["fx_direction"] != "KRW_per_USD":
        raise ValueError("execution exchange rates must be KRW per USD")
    days = payload["fx_max_age_days"]
    if type(days) is not int or days <= 0:
        raise ValueError("execution FX maximum age requires a positive number of days")
    decisions = _utc_index(pd.DatetimeIndex([_utc_time(at) for at in payload["decisions"]]))
    fx = _quotes(payload["fx"])
    if fx.timing_status == "assumed":
        assumed.append("FX")
    return ExecutionInput(
        MarketTape(entries, clocks, fx=fx, fx_max_age=timedelta(days=days)),
        decisions,
        tuple(assumed),
    )
