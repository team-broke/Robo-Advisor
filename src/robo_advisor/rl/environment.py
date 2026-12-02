"""Point-in-time portfolio environment using the shared NAV accounting contract."""

from collections.abc import Sequence

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from robo_advisor.rl.factor_beta import (
    BETA_LIMIT,
    FACTOR_NAMES,
    FACTOR_REWARD_WEIGHT,
    factor_beta_panel,
)
from robo_advisor.rl.accounting import rebalance_step
from robo_advisor.rl.rewards import RewardVariant, calculate_reward
from robo_advisor.rl.safeguard import MDDSafeguard
from robo_advisor.schemas.risk import RiskTag


def target_weights_from_logits(logits, n_assets, action_mode="softmax", max_tilt=0.03, base=None):
    """행동 logits([-20, 20])를 현금 포함 목표 비중으로 바꾼다. 학습 환경과 결정 내보내기가 같이 쓴다.

    - softmax: logits의 softmax(기존).
    - tilt: 동일가중(위험자산 균등, 현금 0)에 ``max_tilt × (z − mean(z))``를 더한다. z는 logits/20이고
      편차는 ±2 × max_tilt 안에 있어 몰빵이 구조적으로 불가능하다(#175).
    - mvo_tilt: ``base``(그달 MVO 비중, 현금 0)에 같은 기울기를 더하고, 음수는 0으로 잘라 합을 1로
      다시 맞춘다(#199).
    """
    logits = np.asarray(logits, dtype=np.float64)
    if action_mode == "softmax":
        target = np.exp(logits - logits.max())
        return target / target.sum()
    if action_mode not in ("tilt", "mvo_tilt"):
        raise ValueError("action_mode must be softmax, tilt or mvo_tilt")
    scaled = np.clip(logits[:n_assets], -20.0, 20.0) / 20.0
    tilt = max_tilt * (scaled - scaled.mean())
    if action_mode == "tilt":
        return np.r_[np.full(n_assets, 1 / n_assets) + tilt, 0.0]
    if base is None:
        raise ValueError("mvo_tilt requires base weights")
    target = np.clip(np.asarray(base, dtype=np.float64) + tilt, 0.0, None)
    return np.r_[target / target.sum(), 0.0]


class PortfolioEnv(gym.Env):
    """Allocate long-only weights to assets and zero-return cash.

    Inputs are aligned DataFrames with identical, unique asset columns and a
    strictly increasing timezone-aware DatetimeIndex (converted to UTC).
    returns[t] is the simple return ending at t; rsi[t] and macd[t] must be
    computed using information available by t. MACD is the normalized macd
    line from features.indicators, not its signal line. Market-close alignment
    and any overseas lag must be applied upstream before supplying the frames.

    By default reset uses t = lookback - 1. Observation is flattened oldest-first returns
    [t-N+1:t+1], current drift weights (assets then cash), RSI/100, MACD, and
    one risk_score per asset: A*(N+4)+1 float64 values. Missing tags are zero;
    the latest available event persists, with maximum score for timestamp ties.
    Only tags with available_at <= t are visible. Leading indicator warmup NaNs
    before the initial observation are allowed; no filling from the future occurs.

    Actions are A+1 logits in [-20, 20]. Stable softmax produces nonnegative
    weights summing to one, without an individual weight cap. step rebalances
    at t, deducts costs, applies returns[t+1], and observes at t+1. Reward and
    safeguard use that same net NAV. MDD termination takes precedence over
    exhaustion truncation; either requires reset before another step.

    random_start samples the reset cursor uniformly from the inclusive range
    [lookback-1, len(index)-1-min_episode_steps] using the seeded Gymnasium RNG.
    Observations use data through that cursor, never later rows. The minimum
    reserves available data steps; MDD or max_episode_steps may end an episode
    earlier. Termination priority is MDD, data exhaustion, then episode limit.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        returns: pd.DataFrame,
        rsi: pd.DataFrame,
        macd: pd.DataFrame,
        *,
        lookback: int,
        n_assets: int,
        risk_tags: Sequence[RiskTag] = (),
        initial_nav: float = 1.0,
        initial_weights=None,
        commission_rate: float = 0.00015,
        slippage_rate: float = 0.0005,
        reward_variant: RewardVariant | str = RewardVariant.RETURN,
        penalty_lambda: float = 1.0,
        mdd_limit: float = 0.15,
        trace_id: str = "portfolio-environment",
        random_start: bool = False,
        min_episode_steps: int = 1,
        max_episode_steps: int | None = None,
        action_mode: str = "softmax",
        max_tilt: float = 0.03,
        trade_band: float = 0.0,
        mvo_observation: bool = False,
        factor_beta_mode: str = "off",
        factor_panel: tuple[np.ndarray, np.ndarray] | None = None,
        mvo_weights=None,
        mvo_base=None,
    ):
        super().__init__()
        for name, value in (("lookback", lookback), ("n_assets", n_assets)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if action_mode not in ("softmax", "tilt", "mvo_tilt"):
            raise ValueError("action_mode must be softmax, tilt or mvo_tilt")
        # 기울기 편차가 ±2 × max_tilt이므로 1/n_assets 이하로 두면 비중이 음수가 되지 않는다.
        # mvo_tilt는 음수를 0으로 잘라 다시 맞추므로 더 큰 기울기도 받는다.
        tilt_cap = 0.5 if action_mode == "mvo_tilt" else 1 / (2 * n_assets)
        if not 0 < max_tilt <= tilt_cap:
            raise ValueError(f"max_tilt must be in (0, {tilt_cap:g}]")
        if not 0 <= trade_band < 1:
            raise ValueError("trade_band must be in [0, 1)")
        self._action_mode, self._max_tilt, self._trade_band = action_mode, max_tilt, trade_band
        if not isinstance(returns, pd.DataFrame):
            raise ValueError("returns must be a DataFrame")
        index = returns.index
        if (
            not isinstance(index, pd.DatetimeIndex)
            or index.tz is None
            or index.hasnans
            or not index.is_unique
            or not index.is_monotonic_increasing
            or len(index) <= lookback
        ):
            raise ValueError("index must be ordered, unique, timezone-aware and include a step")
        if not isinstance(random_start, bool):
            raise ValueError("random_start must be a bool")
        for name, value in (
            ("min_episode_steps", min_episode_steps),
            ("max_episode_steps", max_episode_steps),
        ):
            if name == "max_episode_steps" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if min_episode_steps > len(index) - lookback:
            raise ValueError("min_episode_steps must not exceed len(index) - lookback")
        self.random_start = random_start
        self.min_episode_steps = min_episode_steps
        self.max_episode_steps = max_episode_steps
        if (
            len(returns.columns) != n_assets
            or not returns.columns.is_unique
            or any(not isinstance(asset, str) or not asset.strip() for asset in returns.columns)
        ):
            raise ValueError("columns must contain n_assets unique asset names")
        matrices = []
        for name, frame in (("returns", returns), ("rsi", rsi), ("macd", macd)):
            if (
                not isinstance(frame, pd.DataFrame)
                or not frame.index.equals(index)
                or not frame.columns.equals(returns.columns)
            ):
                raise ValueError(f"{name} must match returns index and columns exactly")
            values = frame.to_numpy(dtype=np.float64, copy=True)
            active = values if name == "returns" else values[lookback - 1 :]
            if not np.isfinite(active).all():
                raise ValueError(f"{name} observations must be finite")
            if name == "returns" and np.any(values < -1):
                raise ValueError("simple returns must be at least -1")
            if name == "rsi" and np.any((active < 0) | (active > 100)):
                raise ValueError("RSI must be in [0, 100]")
            matrices.append(values)
        self._returns, self._rsi, self._macd = matrices
        self._index = index.tz_convert("UTC").copy()
        self._assets = tuple(returns.columns)
        self._tags = tuple(risk_tags)
        if any(not isinstance(tag, RiskTag) or tag.asset not in self._assets for tag in self._tags):
            raise ValueError("risk_tags must contain RiskTag objects for known assets")
        self._scores = self._risk_scores()
        # #194: 결정 시점의 MVO 추천 비중(자산 n개)을 관측 끝에 붙인다. 기본은 끈다.
        if not isinstance(mvo_observation, bool):
            raise ValueError("mvo_observation must be a bool")
        self._mvo = None
        if mvo_observation:
            if mvo_weights is None:
                from robo_advisor.baselines.mvo import markowitz_panel

                mvo_weights = markowitz_panel(returns, index)
            mvo_weights = np.asarray(mvo_weights, dtype=np.float64)
            if (
                mvo_weights.shape != (len(index), n_assets)
                or not np.isfinite(mvo_weights).all()
                or (mvo_weights < 0).any()
                or (mvo_weights > 1).any()
            ):
                raise ValueError("mvo_weights must be finite weights per step and asset")
            self._mvo = mvo_weights
        elif mvo_weights is not None:
            raise ValueError("mvo_weights requires mvo_observation")
        # #199: mvo_tilt의 출발점(그달 MVO 비중).
        self._mvo_base = None
        if action_mode == "mvo_tilt":
            if mvo_base is None:
                from robo_advisor.baselines.mvo import monthly_markowitz_panel

                mvo_base = monthly_markowitz_panel(returns, index)
            mvo_base = np.asarray(mvo_base, dtype=np.float64)
            if (
                mvo_base.shape != (len(index), n_assets)
                or not np.isfinite(mvo_base).all()
                or (mvo_base < 0).any()
                or not np.allclose(mvo_base.sum(axis=1), 1)
            ):
                raise ValueError("mvo_base must be fully invested weights per step and asset")
            self._mvo_base = mvo_base
        elif mvo_base is not None:
            raise ValueError("mvo_base requires action_mode mvo_tilt")
        if factor_beta_mode not in {"off", "observe", "reward"}:
            raise ValueError("factor_beta_mode must be off, observe or reward")
        self._factor_mode = factor_beta_mode
        self._betas = None
        if factor_beta_mode != "off":
            betas, scores = factor_beta_panel(returns) if factor_panel is None else factor_panel
            if (
                betas.shape != (len(index), n_assets, len(FACTOR_NAMES))
                or scores.shape != (len(index), n_assets)
                or not np.isfinite(betas).all()
                or not np.isfinite(scores).all()
                or (np.abs(betas) > BETA_LIMIT).any()
            ):
                raise ValueError("factor beta panel must match the environment dates and assets")
            self._betas = betas.reshape(len(index), -1)
            self._factor_scores = scores
        self.lookback = lookback
        self.n_assets = n_assets
        self._initial_nav = float(initial_nav)
        weights = np.zeros(n_assets + 1) if initial_weights is None else initial_weights
        if initial_weights is None:
            weights[-1] = 1
        # Reuse accounting validation without performing an initial trade.
        validated = rebalance_step(
            self._initial_nav, weights, weights, np.zeros(n_assets), commission_rate, slippage_rate
        )
        self._initial_weights = validated.weights.copy()
        self._commission = commission_rate
        self._slippage = slippage_rate
        self._variant = RewardVariant(reward_variant)
        calculate_reward(0, self._variant, penalty_lambda=penalty_lambda)
        self._penalty = penalty_lambda
        self._limit = mdd_limit
        self._trace_id = trace_id
        MDDSafeguard(self._initial_nav, trace_id, mdd_limit)
        self.action_space = spaces.Box(-20.0, 20.0, (n_assets + 1,), dtype=np.float64)
        size = n_assets * (lookback + 4) + 1
        extra = n_assets if self._mvo is not None else 0
        beta_size = 0 if self._betas is None else self._betas.shape[1]
        low = np.full(size + extra + beta_size, -np.inf)
        high = np.full(size + extra + beta_size, np.inf)
        if beta_size:
            low[-beta_size:] = -BETA_LIMIT
            high[-beta_size:] = BETA_LIMIT
        low[: lookback * n_assets] = -1
        offset = lookback * n_assets
        low[offset : offset + 2 * n_assets + 1] = 0
        high[offset : offset + 2 * n_assets + 1] = 1
        low[size - n_assets : size + extra] = 0
        high[size - n_assets : size + extra] = 1
        self.observation_space = spaces.Box(low, high, dtype=np.float64)
        self._done = True

    def _risk_scores(self):
        """Precompute each timestamp's latest available score so steps do not scan tags."""
        scores = np.zeros((len(self._index), len(self._assets)))
        times = self._index.as_unit("ns").asi8
        for i, asset in enumerate(self._assets):
            latest = {}
            for tag in self._tags:
                if tag.asset == asset:
                    at = pd.Timestamp(tag.available_at).value
                    latest[at] = max(latest.get(at, 0.0), tag.risk_score)
            if latest:
                available = np.array(sorted(latest))
                positions = np.searchsorted(available, times, side="right") - 1
                visible = positions >= 0
                scores[visible, i] = [latest[at] for at in available[positions[visible]]]
        return scores

    def _observation(self):
        return np.concatenate(
            (
                self._returns[self._cursor - self.lookback + 1 : self._cursor + 1].ravel(),
                self._weights,
                self._rsi[self._cursor] / 100,
                self._macd[self._cursor],
                self._scores[self._cursor],
                *(() if self._mvo is None else (self._mvo[self._cursor],)),
                *(() if self._betas is None else (self._betas[self._cursor],)),
            )
        )

    def reset(self, *, seed=None, options=None):
        """Reset at a seeded random cursor or the first complete window."""
        super().reset(seed=seed)
        if options:
            raise ValueError("reset options are not supported")
        self._cursor = self.lookback - 1
        if self.random_start:
            max_start = len(self._index) - 1 - self.min_episode_steps
            self._cursor = int(self.np_random.integers(self._cursor, max_start + 1))
        self._episode_step = 0
        self._nav = self._initial_nav
        self._weights = self._initial_weights.copy()
        self._history = []
        self._guard = MDDSafeguard(self._nav, self._trace_id, self._limit)
        self._done = False
        return self._observation(), {
            "nav": self._nav,
            "weights": self._weights.copy(),
            "timestamp": self._index[self._cursor],
            "start_index": self._cursor,
        }

    def target_weights(self, logits):
        """행동 logits를 목표 비중으로 바꾼다. tilt는 동일가중(현금 0)에서 자산별로 기울인다."""
        base = None if self._mvo_base is None else self._mvo_base[self._cursor]
        return target_weights_from_logits(
            logits, self.n_assets, self._action_mode, self._max_tilt, base
        )

    def _rebalance(self, target):
        # target이 None이면 거래 문턱 이하라 주문하지 않는다(현재 비중 유지).
        target = self._weights if target is None else target
        return rebalance_step(
            self._nav,
            self._weights,
            target,
            self._returns[self._cursor + 1],
            self._commission,
            self._slippage,
        )

    def step(self, action):
        """Return observation, reward, terminated, truncated, info."""
        if self._done:
            raise gym.error.ResetNeeded("reset is required before stepping")
        logits = np.asarray(action, dtype=np.float64)
        if not self.action_space.contains(logits):
            raise ValueError("action must be a finite vector of A+1 logits in [-20, 20]")
        target = self.target_weights(logits)
        held = self._trade_band > 0 and np.abs(target - self._weights).max() <= self._trade_band
        # 같은 전이의 동일가중(위험자산 균등, 현금 0) 로그수익률. excess_return 보상의 기준이다.
        benchmark = float(np.log1p(self._returns[self._cursor + 1].mean()))
        result = self._rebalance(None if held else target)
        log_return = float(np.log(result.nav) - np.log(self._nav))
        safeguard = self._guard.update(result.nav)
        reward = calculate_reward(
            log_return,
            self._variant,
            return_history=self._history,
            drawdown=safeguard.drawdown,
            penalty_lambda=self._penalty,
            benchmark_log_return=benchmark,
        )
        if self._factor_mode == "reward":
            reward += FACTOR_REWARD_WEIGHT * float(
                result.weights[:-1] @ self._factor_scores[self._cursor]
            )
        self._history.append(log_return)
        self._nav, self._weights = result.nav, result.weights
        self._cursor += 1
        self._episode_step += 1
        terminated = self._guard.termination_result is not None
        data_exhausted = self._cursor == len(self._index) - 1
        episode_limit = (
            self.max_episode_steps is not None and self._episode_step >= self.max_episode_steps
        )
        truncated = not terminated and (data_exhausted or episode_limit)
        if terminated:
            reason = "mdd_limit_exceeded"
        elif data_exhausted:
            reason = "data_exhausted"
        elif episode_limit:
            reason = "episode_limit"
        else:
            reason = None
        self._done = terminated or truncated
        return (
            self._observation(),
            reward,
            terminated,
            truncated,
            {
                "nav": self._nav,
                "weights": self._weights.copy(),
                "target_weights": target.copy(),
                "order_submitted": not held,
                "turnover": result.turnover,
                "cost": result.cost,
                "portfolio_log_return": log_return,
                "timestamp": self._index[self._cursor],
                "episode_step": self._episode_step,
                "safeguard": safeguard.model_dump(),
                "termination_result": (
                    self._guard.termination_result.model_dump() if terminated else None
                ),
                "reason": reason,
            },
        )
