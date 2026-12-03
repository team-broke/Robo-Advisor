"""Point-in-time observations and next-regular-open portfolio simulation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from robo_advisor.features.indicators import calculate_macd, calculate_rsi
from robo_advisor.rl.accounting import AccountingResult, rebalance_step
from robo_advisor.rl.environment import PortfolioEnv

ENVIRONMENT_VERSION = "market-next-open-v1"


def _utc_index(index):
    if (
        not isinstance(index, pd.DatetimeIndex)
        or index.empty
        or index.tz is None
        or index.hasnans
        or not index.is_unique
        or not index.is_monotonic_increasing
    ):
        raise ValueError("timestamps must be ordered, unique, nonempty and timezone-aware")
    return index.tz_convert("UTC")


def _utc_time(value):
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware")
    return timestamp.tz_convert("UTC")


@dataclass(frozen=True)
class Quote:
    market_timestamp: pd.Timestamp
    available_at: pd.Timestamp
    value: float
    timing_status: str

    def evidence(self):
        assumed = self.timing_status == "assumed"
        return {
            "reference_at": self.market_timestamp,
            "available_at": None if assumed else self.available_at,
            "assumed_usable_at": self.available_at if assumed else None,
        }


class PointInTimeQuotes:
    """One immutable price per market timestamp and an explicit availability time."""

    def __init__(self, values, available_at, *, timing_status):
        if not isinstance(values, pd.Series):
            raise ValueError("point-in-time quotes must be a Series")
        self._times = _utc_index(values.index)
        self._available = pd.DatetimeIndex([_utc_time(at) for at in available_at])
        self._values = values.to_numpy(dtype=float, copy=True)
        if len(self._available) != len(self._times) or (self._available < self._times).any():
            raise ValueError(
                "one availability timestamp at or after each market timestamp is required"
            )
        if not np.isfinite(self._values).all() or (self._values <= 0).any():
            raise ValueError("quotes must be finite and positive")
        if timing_status not in {"verified", "assumed", "synthetic"}:
            raise ValueError("timing_status must be verified, assumed or synthetic")
        self.timing_status = timing_status

    def has_timestamp(self, at):
        return at in self._times

    def latest(self, cutoff, *, strictly_earlier=False, max_age=None):
        """Choose the latest *formed* quote among those released by the cutoff."""
        cutoff = _utc_time(cutoff)
        side = "left" if strictly_earlier else "right"
        end = self._times.searchsorted(cutoff, side=side)
        known = np.flatnonzero(self._available[:end] <= cutoff)
        if not len(known):
            raise ValueError(f"no quote available at {cutoff}")
        i = known[-1]
        if max_age is not None and cutoff - self._times[i] > max_age:
            raise ValueError(f"quote is stale at {cutoff}")
        return Quote(self._times[i], self._available[i], float(self._values[i]), self.timing_status)


class MarketSessions:
    """Explicit schedule of regular session opens and closes, including special days."""

    def __init__(self, opens, closes):
        self.opens, self.closes = _utc_index(opens), _utc_index(closes)
        if len(self.opens) != len(self.closes) or (self.opens >= self.closes).any():
            raise ValueError("each market open must precede its session close")
        if (self.closes[:-1] >= self.opens[1:]).any():
            raise ValueError("market sessions must not overlap")

    def next_open(self, at):
        position = self.opens.searchsorted(at, side="right")
        return None if position == len(self.opens) else self.opens[position]

    def prior_close(self, at):
        position = self.closes.searchsorted(at, side="left")
        if position == 0:
            raise ValueError(f"market schedule has no reference close before {at}")
        return self.closes[position - 1]

    def latest_open(self, at):
        position = self.opens.searchsorted(at, side="right")
        return None if position == 0 else self.opens[position - 1]


@dataclass(frozen=True)
class AssetExecutionTape:
    market: str
    currency: str
    closes: PointInTimeQuotes
    opens: pd.Series
    opening_mark_available_at: pd.Series | None = None


class MarketTape:
    """Market schedules, source prices and KRW-per-USD rates for a single scenario."""

    def __init__(self, assets, sessions, *, fx=None, fx_max_age=None):
        self.assets, self.sessions = dict(assets), dict(sessions)
        if not self.assets or any(
            asset.market not in self.sessions or asset.currency not in {"KRW", "USD"}
            for asset in self.assets.values()
        ):
            raise ValueError("each asset needs its market schedule and a KRW or USD currency")
        self.fx = fx
        self.fx_max_age = pd.Timedelta(fx_max_age) if fx_max_age is not None else None
        if any(asset.currency == "USD" for asset in self.assets.values()) and (
            self.fx is None or pd.isna(self.fx_max_age) or self.fx_max_age <= pd.Timedelta(0)
        ):
            raise ValueError("USD assets require a KRW-per-USD series and a positive maximum age")
        self.opens = {}
        self.open_availability = {}
        for name, asset in self.assets.items():
            quotes = asset.opens.copy()
            if not quotes.empty:
                quotes.index = _utc_index(quotes.index)
                if not quotes.index.isin(self.sessions[asset.market].opens).all():
                    raise ValueError(f"{name} open quotes must match scheduled regular opens")
            self.opens[name] = quotes
            availability = asset.opening_mark_available_at
            if availability is None:
                self.open_availability[name] = pd.Series(quotes.index, index=quotes.index)
                continue
            index = _utc_index(availability.index)
            values = pd.DatetimeIndex([_utc_time(at) for at in availability])
            if not index.equals(quotes.index) or (values < index).any():
                raise ValueError(
                    f"{name} opening availability must cover each open at or after formation"
                )
            self.open_availability[name] = pd.Series(values, index=index)

    def _fx_quote(self, asset, at):
        return None if asset.currency == "KRW" else self.fx.latest(at, max_age=self.fx_max_age)

    def closing_panel(self, decisions):
        """Require the expected session row and exclude prices formed at the decision."""
        decisions = _utc_index(decisions)
        rows, sources = [], []
        for at in decisions:
            row = []
            for name, asset in self.assets.items():
                expected = self.sessions[asset.market].prior_close(at)
                if not asset.closes.has_timestamp(expected):
                    raise ValueError(f"missing expected close for {name} at {expected}")
                close = asset.closes.latest(at, strictly_earlier=True)
                if close.market_timestamp not in self.sessions[asset.market].closes:
                    raise ValueError(f"{name} close must match a scheduled regular close")
                fx = self._fx_quote(asset, at)
                row.append(close.value * (1 if fx is None else fx.value))
                sources.append(
                    {
                        "asset": name,
                        "evaluation_at": at,
                        "close": close,
                        "close_evidence": close.evidence(),
                        "fx_evidence": None if fx is None else fx.evidence(),
                        "fx": fx,
                        "close_timing_status": asset.closes.timing_status,
                        "fx_timing_status": None if fx is None else self.fx.timing_status,
                    }
                )
            rows.append(row)
        return pd.DataFrame(rows, index=decisions, columns=list(self.assets)), sources

    def valuation_prices(self, evidence):
        """Mark to the latest known close or realized session open, whichever is newer."""
        prices, stale = [], []
        for entry in evidence:
            name, at, close, fx = (entry[key] for key in ("asset", "evaluation_at", "close", "fx"))
            latest_open = self.sessions[self.assets[name].market].latest_open(at)
            value = close.value
            if latest_open is not None and latest_open > close.market_timestamp:
                open_value = self.opens[name].get(latest_open, np.nan)
                available = self.open_availability[name].get(latest_open)
                if _valid_open(open_value) and available is not None and available <= at:
                    value = float(open_value)
                else:
                    stale.append(name)
            prices.append(value * (1 if fx is None else fx.value))
        return np.asarray(prices), stale

    def opening_quote(self, name, at):
        value = self.opens[name].get(at, np.nan)
        if not _valid_open(value):
            raise ValueError(f"missing or invalid execution open for {name} at {at}")
        fx = self._fx_quote(self.assets[name], at)
        return float(value) * (1 if fx is None else fx.value), fx


def _valid_open(value):
    return pd.notna(value) and np.isfinite(value) and value > 0


@dataclass(frozen=True)
class PendingOrder:
    order_at: pd.Timestamp
    execution_at: pd.Timestamp | None
    targets: dict[str, float]


class PortfolioExecution:
    """Shared book for PPO, EW and MVO. Keeps fractions of shares and KRW cash."""

    def __init__(self, tape, mark, nav, weights, *, commission_rate, slippage_rate):
        self.tape = tape
        weights = rebalance_step(
            nav, weights, weights, np.zeros(len(tape.assets)), commission_rate, slippage_rate
        ).weights
        values = weights * nav
        self.units = dict(zip(tape.assets, values[:-1] / self._valid_mark(mark)))
        self.cash = float(values[-1])
        self.cost_rate = commission_rate + slippage_rate
        if not 0 <= self.cost_rate < 1:
            raise ValueError("combined commission and slippage must be in [0, 1)")
        self.pending = {}
        self.events = []
        self.complete = True

    def mark(self, mark):
        holdings = np.append(
            np.array(list(self.units.values())) * self._valid_mark(mark), self.cash
        )
        nav = float(holdings.sum())
        if not np.isfinite(nav) or nav <= 0:
            raise ValueError("portfolio NAV must remain finite and positive")
        return nav, holdings / nav

    def _valid_mark(self, mark):
        prices = np.asarray(mark, dtype=float)
        if (
            prices.shape != (len(self.tape.assets),)
            or not np.isfinite(prices).all()
            or (prices <= 0).any()
        ):
            raise ValueError("valuation requires one finite positive KRW price per asset")
        return prices

    def submit(self, target, order_at, start_nav):
        target = np.asarray(target, dtype=float)
        if (
            target.shape != (len(self.units) + 1,)
            or not np.isfinite(target).all()
            or (target < 0).any()
            or not np.isclose(target.sum(), 1.0, atol=1e-6, rtol=0)
        ):
            raise ValueError("target must allocate 100% to the listed assets and cash")
        order_at = _utc_time(order_at)
        if not np.isfinite(start_nav) or start_nav <= 0:
            raise ValueError("order requires finite positive NAV")
        market_targets = {}
        for (name, asset), weight in zip(self.tape.assets.items(), target[:-1]):
            market_targets.setdefault(asset.market, {})[name] = float(weight * start_nav)
        for market, targets in market_targets.items():
            if market in self.pending:
                self.events.append(
                    {"market": market, "order_at": order_at, "status": "duplicate_while_pending"}
                )
                continue
            opening = self.tape.sessions[market].next_open(order_at)
            self.pending[market] = PendingOrder(order_at, opening, targets)

    def settle_due(self, valuation_at):
        dates = sorted(
            {
                p.execution_at
                for p in self.pending.values()
                if p.execution_at is not None and p.execution_at <= valuation_at
            }
        )
        turnover, cost = 0.0, 0.0
        for at in dates:
            gross, fees = self._fill(at)
            turnover += gross
            cost += fees
        return turnover, cost

    def _fill(self, at):
        scheduled = {m: p for m, p in self.pending.items() if p.execution_at == at}
        trades = []
        for market, plan in scheduled.items():
            del self.pending[market]
            event = {"market": market, "order_at": plan.order_at, "execution_at": at}
            try:
                quotes = {name: self.tape.opening_quote(name, at) for name in plan.targets}
            except ValueError as exc:
                self.complete = False
                self.events.append(
                    {**event, "status": "unfilled_missing_input", "reason": str(exc)}
                )
                continue
            for name, (price, fx) in quotes.items():
                desired = plan.targets[name] - self.units[name] * price
                trades.append((name, price, fx, desired, event))

        starting_cash = self.cash
        sells = sum(-amount for _, _, _, amount, _ in trades if amount < 0)
        buys = sum(amount for _, _, _, amount, _ in trades if amount > 0)
        available = self.cash + sells * (1 - self.cost_rate)
        ratio = min(1.0, available / (buys * (1 + self.cost_rate))) if buys else 1.0
        cash_delta, total_gross, total_cost = 0.0, 0.0, 0.0
        for name, price, fx, desired, event in trades:
            amount = desired * ratio if desired > 0 else desired
            fee = abs(amount) * self.cost_rate
            self.units[name] += amount / price
            cash_delta -= amount + fee
            total_gross += abs(amount)
            total_cost += fee
            self.events.append(
                {
                    **event,
                    "asset": name,
                    "price_krw": price,
                    "fill_model": "daily_open_simulation",
                    "fx": fx,
                    "requested_krw": desired,
                    "filled_krw": amount,
                    "cost": fee,
                    "status": "cash_limited" if desired > 0 and ratio < 1 else "filled",
                }
            )
        self.cash = starting_cash + cash_delta
        if self.cash < -1e-12 * max(1, starting_cash + sells):
            raise ArithmeticError("execution cash must remain non-negative")
        self.cash = max(0.0, self.cash)
        return total_gross, total_cost


class NextOpenPortfolioEnv(PortfolioEnv):
    """Opt-in timing environment, preserving the feature layout and reward functions."""

    def __init__(
        self,
        tape,
        decisions,
        *,
        period_start,
        period_end,
        lookback,
        reference_decisions=None,
        decision_market="KRX",
        mvo_observation=False,
        factor_beta_mode="off",
        **kwargs,
    ):
        decisions = _utc_index(decisions)
        seoul = decisions.tz_convert("Asia/Seoul")
        if not ((seoul.hour == 15) & (seoul.minute == 30) & (seoul.floor("min") == seoul)).all():
            raise ValueError("decisions must be at 15:30 Asia/Seoul")
        start, end = _utc_time(period_start), _utc_time(period_end)
        left, right = decisions.searchsorted([start, end])
        if left < lookback or right - left < 2:
            raise ValueError("split needs causal warmup context and at least two decisions")
        calendar = tape.sessions[decision_market].closes.tz_convert("Asia/Seoul")
        expected = (calendar.normalize() + pd.Timedelta(hours=15, minutes=30)).tz_convert("UTC")
        if reference_decisions is not None:
            reference_decisions = _utc_index(reference_decisions)
            if not reference_decisions.isin(expected).all():
                raise ValueError("reference decisions must use domestic trading sessions")
            expected = reference_decisions
        expected = expected[(expected >= decisions[0]) & (expected < end)]
        if not decisions[:right].equals(expected):
            raise ValueError(
                "decision timestamps must exactly cover the supplied reference sessions"
            )
        self.tape = tape
        self._submit_order = True
        self._target_override = None
        marks, self.observation_evidence = tape.closing_panel(decisions[:right])
        returns = marks.pct_change(fill_method=None)
        macd = marks.apply(lambda series: calculate_macd(series)["macd"])
        rsi = marks.apply(calculate_rsi)
        selected = slice(left - lookback + 1, right)
        self._sources_by_decision = {
            at: self.observation_evidence[i * len(tape.assets) : (i + 1) * len(tape.assets)]
            for i, at in enumerate(marks.index)
        }
        mvo = None
        if mvo_observation:
            # 잘린 관측 창이 아니라 테이프 처음부터의 수익률로 직전 252개 결정 구간을 쓴다(#194).
            from robo_advisor.baselines.mvo import markowitz_panel

            mvo = markowitz_panel(returns, returns.index[selected])
        base = None
        if kwargs.get("action_mode") == "mvo_tilt":
            # 비교 백테스트의 월간 MVO와 같도록 테이프 처음부터의 수익률로 계산한다(#199).
            from robo_advisor.baselines.mvo import monthly_markowitz_panel

            base = monthly_markowitz_panel(returns, returns.index[selected])
        factors = None
        if factor_beta_mode != "off":
            from robo_advisor.rl.factor_beta import factor_beta_panel

            factors = tuple(panel[selected] for panel in factor_beta_panel(returns))
        super().__init__(
            returns.iloc[selected],
            rsi.iloc[selected],
            macd.iloc[selected],
            lookback=lookback,
            n_assets=len(tape.assets),
            mvo_observation=mvo_observation,
            mvo_weights=mvo,
            mvo_base=base,
            factor_beta_mode=factor_beta_mode,
            factor_panel=factors,
            **kwargs,
        )

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        mark, stale = self.tape.valuation_prices(self._sources_by_decision[info["timestamp"]])
        self.book = PortfolioExecution(
            self.tape,
            mark,
            self._nav,
            self._weights,
            commission_rate=self._commission,
            slippage_rate=self._slippage,
        )
        self._record_stale_valuation(stale, info["timestamp"])
        return obs, {**info, "environment_version": ENVIRONMENT_VERSION}

    def _record_stale_valuation(self, assets, at):
        for name in assets:
            if self.book.units[name] > 0:
                self.book.complete = False
                self.book.events.append(
                    {"asset": name, "valuation_at": at, "status": "stale_valuation_missing_open"}
                )

    def _rebalance(self, target):
        decision = self._index[self._cursor]
        valuation = self._index[self._cursor + 1]
        order = target if self._target_override is None else self._target_override
        if self._submit_order and order is not None:
            self.book.submit(order, decision, self._nav)
        gross, cost = self.book.settle_due(valuation)
        mark, stale = self.tape.valuation_prices(self._sources_by_decision[valuation])
        self._record_stale_valuation(stale, valuation)
        nav, weights = self.book.mark(mark)
        return AccountingResult(nav, weights, gross / self._nav, cost)

    def step_target(self, target):
        """Apply an exact baseline allocation, or advance existing orders without a new one."""
        self._submit_order = target is not None
        self._target_override = target
        try:
            observation, reward, terminated, truncated, info = self.step(
                np.zeros(len(self.tape.assets) + 1)
            )
            return observation, reward, terminated, truncated, {**info, "target_weights": target}
        finally:
            self._submit_order = True
            self._target_override = None

    def step(self, action):
        start = len(self.book.events) if not self._done else 0
        obs, reward, terminated, truncated, info = super().step(action)
        status = self.book.complete and not ((terminated or truncated) and self.book.pending)
        return (
            obs,
            reward,
            terminated,
            truncated,
            {
                **info,
                "environment_version": ENVIRONMENT_VERSION,
                "evaluation_at": self._index[self._cursor - 1],
                "valuation_at": self._index[self._cursor],
                "decision_at": self._index[self._cursor - 1],
                "reward_start_at": self._index[self._cursor - 1],
                "reward_end_at": self._index[self._cursor],
                "execution_complete": status,
                "training_approved": False,
                "execution_events": self.book.events[start:],
                "pending_markets": sorted(self.book.pending),
            },
        )
