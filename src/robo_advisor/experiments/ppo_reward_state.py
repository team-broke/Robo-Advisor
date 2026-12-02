"""Causal observation and reward variants for research ablations."""

from collections import deque

import gymnasium as gym
import numpy as np

from robo_advisor.experiments.ppo_bottleneck import RewardMoments


class RewardState(gym.Wrapper):
    """Append realized portfolio state; D alone replaces the scalar reward."""

    HISTORY = 20
    EXTRA_WIDTH = {"A": 0, "B": 21, "C": 22, "D": 25}

    def __init__(self, env, arm):
        if arm not in self.EXTRA_WIDTH:
            raise ValueError("unknown reward-state arm")
        super().__init__(env)
        self.arm = arm
        bounds = {
            "A": (),
            "B": ((-np.inf, np.inf),) * self.HISTORY + ((0, self.HISTORY),),
        }
        bounds["C"] = (*bounds["B"], (0, 1))
        bounds["D"] = (*bounds["C"], (-np.inf, np.inf), (0, np.inf), (0, self.HISTORY))
        if arm != "A":
            low, high = np.asarray(bounds[arm]).T
            box = env.observation_space
            self.observation_space = gym.spaces.Box(
                low=np.r_[box.low, low],
                high=np.r_[box.high, high],
                dtype=box.dtype,
            )
        self.history = deque(maxlen=self.HISTORY)
        self.moments = RewardMoments()

    def _observe(self, observation, drawdown):
        if self.arm == "A":
            return observation
        history = np.zeros(self.HISTORY)
        if self.history:
            history[-len(self.history) :] = np.asarray(self.history) * 100.0
        extra = [*history, len(self.history)]
        if self.arm in {"C", "D"}:
            extra.append(drawdown)
        if self.arm == "D":
            extra.extend(
                (
                    100.0 * self.moments.mean,
                    10_000.0 * self.moments.second,
                    min(self.moments.count, self.HISTORY),
                )
            )
        return np.r_[observation, extra].astype(self.observation_space.dtype, copy=False)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.history.clear()
        self.moments = RewardMoments()
        return self._observe(observation, 0.0), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if self.arm == "A":
            return observation, reward, terminated, truncated, info
        value = info["portfolio_log_return"]
        self.history.append(value)
        if self.arm == "D":
            # Use moments through the previous transition for this reward.
            reward = self.moments.reward(value, "differential_sharpe")
            self.moments.update(value)
        return (
            self._observe(observation, info["safeguard"]["drawdown"]),
            reward,
            terminated,
            truncated,
            info,
        )
