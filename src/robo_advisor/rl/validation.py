"""학습 구간 끝의 검증 구간으로 주기적으로 평가하고 최적 모델을 고른다.

검증 구간은 학습 컷오프 안의 마지막 일부다. 학습 환경은 검증 시작 전 행만 쓰고,
검증 롤아웃은 관측 창을 채우는 직전 lookback-1행만 학습 구간에서 빌려 온다.
지표는 비용 차감 후 일별 단순수익률로 계산하며, 정의할 수 없는 지표는 선택에서 뺀다.
점수가 같으면 먼저 얻은 모델을 유지한다.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback

from robo_advisor.backtest.metrics import calculate_metrics
from robo_advisor.rl.evaluation import evaluate_policy
from robo_advisor.rl.progress import LOGGER


def split_validation(dataset, start, lookback: int):
    """학습용과 검증용 데이터셋을 나눈다. 검증용에는 관측 창 문맥 행이 앞에 붙는다."""
    from robo_advisor.rl.training import TrainingDataset

    index = dataset.returns.index
    position = int(index.searchsorted(pd.Timestamp(start)))
    if position <= lookback:
        raise ValueError("validation start leaves too few training rows for the lookback")
    if len(index) - position < 2:
        raise ValueError("validation period needs at least two rows")

    def rows(begin, end):
        return [
            frame.iloc[begin:end].copy() for frame in (dataset.returns, dataset.rsi, dataset.macd)
        ]

    train = TrainingDataset(
        *rows(0, position),
        tuple(tag for tag in dataset.risk_tags if tag.available_at < start),
        dataset.file_sha256,
        dataset.execution,
    )
    validation = TrainingDataset(
        *rows(position - (lookback - 1), len(index)),
        dataset.risk_tags,
        dataset.file_sha256,
        dataset.execution,
    )
    return train, validation


def score_rollout(model, dataset, env_config, metric: str) -> dict:
    """검증 구간을 처음부터 끝까지 결정론적으로 굴려 지표와 점수를 만든다."""
    rollout = evaluate_policy(model, dataset, env_config)
    metrics = {}
    if len(rollout.returns) >= 2 and (
        dataset.execution is None or (rollout.execution_complete and not rollout.terminated)
    ):
        reference = pd.Series(0.0, index=rollout.returns.index)
        metrics = {
            key: float(value) if np.isfinite(value) else None
            for key, value in calculate_metrics(rollout.returns, reference).items()
        }
    return {
        "score": metrics.get(metric),
        "metrics": metrics,
        "observation_count": rollout.observation_count,
        "terminated": rollout.terminated,
        "reason": rollout.reason,
    }


class ValidationCallback(BaseCallback):
    """eval_freq 스텝마다 검증하고 더 나은 점수면 best_path에 저장한다."""

    def __init__(
        self,
        dataset,
        env_config,
        *,
        eval_freq: int,
        n_envs: int,
        metric: str,
        higher_is_better: bool,
        best_path: Path,
        initial_rollout_steps: int | None = None,
    ):
        super().__init__()
        self.dataset = dataset
        self.env_config = env_config
        self.eval_calls = max(1, math.ceil(eval_freq / n_envs))
        self.metric = metric
        self.higher_is_better = higher_is_better
        self.best_path = Path(best_path)
        self.initial_rollout_steps = initial_rollout_steps
        self.history: list[dict] = []
        self.best: dict | None = None

    def _on_training_start(self) -> None:
        if self.initial_rollout_steps is not None:
            self.evaluate(trained_through=0)

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_calls == 0:
            if self.initial_rollout_steps is None:
                self.evaluate()
            else:
                # SB3 calls on_step during collection, before the rollout's gradient update.
                actual = int(self.model.num_timesteps)
                completed = (actual - 1) // self.initial_rollout_steps * self.initial_rollout_steps
                self.evaluate(trained_through=completed)
        return True

    def _better(self, score: float) -> bool:
        if self.best is None:
            return True
        best = self.best["score"]
        return score > best if self.higher_is_better else score < best

    def evaluate(self, *, trained_through: int | None = None) -> dict:
        """Evaluate once per step and training state."""
        timesteps = int(self.model.num_timesteps)
        if self.initial_rollout_steps is not None and trained_through is None:
            trained_through = timesteps
        if self.history:
            previous = self.history[-1]
            if (
                previous["timesteps"] == timesteps
                and previous.get("trained_through") == trained_through
            ):
                return previous
        record = {
            "timesteps": timesteps,
            **score_rollout(self.model, self.dataset, self.env_config, self.metric),
        }
        if trained_through is not None:
            record["trained_through"] = trained_through
        self.history.append(record)
        improved = record["score"] is not None and self._better(record["score"])
        if improved:
            self.model.save(str(self.best_path))
            self.best = {
                "timesteps": timesteps,
                "score": record["score"],
                "path": str(self.best_path),
            }
            if trained_through is not None:
                self.best["trained_through"] = trained_through
        score = "계산 불가" if record["score"] is None else f"{record['score']:.4f}"
        LOGGER.info(
            "검증 평가 %s 스텝: %s=%s, 관측 %d일, 종료 %s%s",
            f"{timesteps:,}",
            self.metric,
            score,
            record["observation_count"],
            record["reason"],
            " [최적 갱신]" if improved else "",
        )
        return record
