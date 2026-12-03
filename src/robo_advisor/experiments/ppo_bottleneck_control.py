"""A closed synthetic task with a known decision rule and no financial inputs."""

import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from robo_advisor.experiments.ppo_bottleneck import RewardMoments, distribution
from robo_advisor.rl.environment import PortfolioEnv

VARIANTS = ("return", "sharpe", "differential_sharpe", "mean_variance")
SEEDS = (42, 123, 2024)


class KnownSignal(gym.Wrapper):
    """The RSI slot encodes a signal at t, which identifies the winner at t+1."""

    def __init__(self, data_seed, variant):
        rng = np.random.default_rng(data_seed)
        # Consecutive regimes last eight observations. Shocks are independent of the signal.
        signal = np.repeat(rng.choice([-1, 1], 64), 8)
        spread = 0.004 * signal[:-1]
        noise = rng.uniform(-0.001, 0.001, (len(spread), 2))
        returns = np.vstack([[0.0, 0.0], np.column_stack([spread, -spread]) + noise])
        index = pd.date_range("2000-01-01", periods=len(signal), freq="D", tz="UTC")
        prices = pd.DataFrame(returns, index=index, columns=["CONTROL_A", "CONTROL_B"])
        rsi = prices.copy()
        rsi.iloc[:, 0] = np.where(signal > 0, 100.0, 0.0)
        rsi.iloc[:, 1] = 100.0 - rsi.iloc[:, 0]
        super().__init__(
            PortfolioEnv(
                prices,
                rsi,
                prices * 0.0,
                n_assets=2,
                lookback=1,
                reward_variant=variant if variant in {"return", "sharpe"} else "return",
            )
        )
        self.signal = signal
        self.variant = variant
        self.moments = RewardMoments()

    def reset(self, **kwargs):
        self.moments = RewardMoments()
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        value = info["portfolio_log_return"]
        if self.variant in {"differential_sharpe", "mean_variance"}:
            reward = self.moments.reward(value, self.variant)
        self.moments.update(value)
        return obs, reward, terminated, truncated, info


class UpdateProbe(BaseCallback):
    """Record actual minibatch global gradient norms before production PPO clipping."""

    def __init__(self):
        super().__init__()
        self.rewards = []
        self.squared = []
        self.norms = []

    def _on_step(self):
        self.rewards.extend(self.locals["rewards"].tolist())
        return True

    def gradient(self, value):
        self.squared.append(float(value.detach().double().square().sum().cpu()))

    def optimizer_step(self, *_):
        self.norms.append(float(np.sqrt(sum(self.squared))))
        self.squared.clear()


def _score(env, actor):
    obs, _ = env.reset(seed=0)
    returns, optimal_weight = [], []
    for step, state in enumerate(env.signal[:-1]):
        action = actor(obs, state)
        obs, _, terminated, truncated, info = env.step(action)
        returns.append(info["portfolio_log_return"])
        optimal_weight.append(info["target_weights"][0 if state > 0 else 1])
        if terminated or truncated:
            break
    r = np.expm1(returns)
    complete = len(r) == len(env.signal) - 1 and not terminated
    return {
        "complete": complete,
        "transitions": step + 1,
        "cumulative_return": float(np.expm1(sum(returns))) if complete else None,
        "winner_mean_target_weight": float(np.mean(optimal_weight)),
        "sharpe": float(r.mean() / r.std(ddof=1) * np.sqrt(252)) if complete and r.std() else None,
    }


def run_control(steps):
    """Evaluate all fixed candidates on a separate synthetic Validation stream."""
    if steps < 256 or steps % 256:
        raise ValueError("control steps must be a positive multiple of 256")
    validation = KnownSignal(9002, "return")
    results = {"train_data_seed": 9001, "validation_data_seed": 9002, "steps": steps}
    try:
        results["oracle"] = _score(
            validation, lambda obs, state: np.array([4 * state, -4 * state, -4])
        )
        results["uniform_including_cash"] = _score(validation, lambda *_: np.zeros(3))
        results["results"] = {}
        for variant in VARIANTS:
            rows = []
            for seed in SEEDS:
                with KnownSignal(9001, variant) as training:
                    model = PPO(
                        "MlpPolicy",
                        training,
                        seed=seed,
                        device="cpu",
                        n_steps=256,
                        batch_size=64,
                        n_epochs=4,
                        policy_kwargs={"net_arch": {"pi": [32, 32], "vf": [32, 32]}},
                    )
                    probe = UpdateProbe()
                    hooks = [p.register_hook(probe.gradient) for p in model.policy.parameters()]
                    hooks.append(
                        model.policy.optimizer.register_step_pre_hook(probe.optimizer_step)
                    )
                    rng = np.random.default_rng(seed)
                    random = _score(validation, lambda *_: rng.standard_normal(3))

                    def predict(obs, _):
                        return model.predict(obs, deterministic=True)[0]

                    initial = _score(validation, predict)
                    try:
                        model.learn(total_timesteps=steps, callback=probe)
                    finally:
                        for hook in hooks:
                            hook.remove()
                    final = _score(validation, predict)
                    last_logs = model.logger.name_to_value
                    rows.append(
                        {
                            "seed": seed,
                            "trained_timesteps": model.num_timesteps,
                            "random": random,
                            "initial": initial,
                            "trained": final,
                            "training_reward": distribution(probe.rewards),
                            "gradient_norm_preclip": distribution(probe.norms),
                            "gradient_clipped_fraction": float(
                                np.mean(np.array(probe.norms) > model.max_grad_norm)
                            ),
                            "last_update_approx_kl": float(last_logs["train/approx_kl"]),
                            "last_update_ratio_clip_fraction": float(
                                last_logs["train/clip_fraction"]
                            ),
                        }
                    )
            results["results"][variant] = rows
    finally:
        validation.close()
    return results
