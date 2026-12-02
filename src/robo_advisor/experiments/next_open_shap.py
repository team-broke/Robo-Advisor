"""next-open PPO 체크포인트의 Test 구간 결정을 KernelSHAP으로 설명한다(학습 PC 전용).

비교 백테스트와 같은 스펙으로 게이트 승인을 다시 거친 뒤, Train 구간 재생 관측에서 배경을 뽑고
Test 구간에서 PPO가 실제로 본 관측을 설명한다. 저장 결과에는 관측(학습 입력에서 계산한 값)이
들어 있으므로 학습 PC 밖으로 옮기지 않는다. 공개용 기여도만 ``derived_serving --shap``으로 내보낸다.

    python -m robo_advisor.experiments.next_open_shap --root ~ \\
        --spec ~/ra-runs/w2-comparison-spec.json --output ~/ra-runs/w2-shap
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from robo_advisor.backtest.next_open_comparison import (
    _rollout,
    evaluation_environment,
    load_reviewed_checkpoint,
    replay_period,
)
from robo_advisor.explain.background import sample_training_background
from robo_advisor.explain.policy import ObservationLayout, PPOPolicyWrapper
from robo_advisor.explain.shap_values import compute_kernel_shap, save_shap_result
from robo_advisor.ops.ppo_preflight import object_json


def replay_observations(checked, model, environment, period, layout):
    """구간을 결정론적으로 재생하며 PPO가 결정에 쓴 관측을 시각별로 모은다."""
    subset, decisions = replay_period(checked, period)
    seen = []
    _, _, complete, reason = _rollout(
        subset, environment, decisions, model=model, observations=seen
    )
    if not complete:
        raise ValueError(f"{period.name} replay ended early: {reason}")
    index = pd.DatetimeIndex([at for at, _ in seen]).tz_convert("UTC")
    return layout.to_frame(np.asarray([observation for _, observation in seen]), index=index)


def explain_checkpoint(
    checked, model, *, model_id, background_rows=64, nsamples=1000, seed=0, max_rows=None
):
    environment, _ = evaluation_environment(checked)
    layout = ObservationLayout(list(checked.dataset.returns.columns), checked.config.env.lookback)
    wrapper = PPOPolicyWrapper(model, layout)
    periods = {period.name: period for period in checked.periods}
    # 배경은 Train 동안 PPO가 본 관측을 모으는 용도라 성과 평가가 아니다. 긴 Train(2018년부터, #187)은
    # 2020·2022년 하락으로 Safe-Guard에 걸려 재생이 끊기므로 배경 재생에서만 중단하지 않는다.
    # 설명 대상인 Test는 검토된 평가 정책을 그대로 따른다.
    background_environment = environment.model_copy(update={"mdd_limit": 1.0})
    train = replay_observations(checked, model, background_environment, periods["train"], layout)
    test = replay_observations(checked, model, environment, periods["test"], layout)
    if max_rows is not None:
        test = test.iloc[-max_rows:]
    # 계절·국면 라벨 없이 Train 전체에서 고르게 뽑는다(단일 층).
    background = sample_training_background(
        train,
        pd.Series("train", index=train.index),
        layout=layout,
        train_start=train.index[0],
        train_end=train.index[-1],
        n_samples=background_rows,
        seed=seed,
        expected_strata=("train",),
    )
    result = compute_kernel_shap(
        wrapper, background, test, model_id=model_id, nsamples=nsamples, seed=seed
    )
    result.metadata.update(background_strata="train_uniform", explained_period="test")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--background-rows", type=int, default=64)
    parser.add_argument("--nsamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=None, help="최근 N개 결정만(시간 측정용)")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    checked, model, run, provenance = load_reviewed_checkpoint(
        object_json(args.spec.read_bytes()), args.root.resolve()
    )
    result = explain_checkpoint(
        checked,
        model,
        model_id=provenance["checkpoint_sha256"],
        background_rows=args.background_rows,
        nsamples=args.nsamples,
        seed=args.seed,
        max_rows=args.max_rows,
    )
    result.metadata.update(run_id=run["run_id"], training_approved=False, status="unverified")
    print(save_shap_result(result, args.output))


if __name__ == "__main__":
    main()
