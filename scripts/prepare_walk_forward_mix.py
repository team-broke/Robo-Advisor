"""Pin the 11-asset monthly allocation protocol to reviewed W2 source evidence."""

import argparse
import json
from pathlib import Path

from robo_advisor.data.next_open_assets import MIX_FOLD_DATASETS
from robo_advisor.data.research_source_use import DERIVED_SERVING_POLICY
from robo_advisor.ops.ppo_preflight import json_bytes, object_json, pinned, sha256
from scripts.build_next_open_tape import WindowRecipe, write_window_recipe

WINDOWS = {
    "2018-2019": ("2017-01-01", "2018-01-01", "2020-01-01"),
    "2020-2021": ("2019-01-01", "2020-01-01", "2022-01-01"),
    "2022-2023": ("2021-01-01", "2022-01-01", "2024-01-01"),
    "2025-replay": ("2024-01-01", "2025-01-01", "2026-01-01"),
}
SEEDS = (42, 123, 2024)
MVO_SHARES = (1.0, 0.9, 0.75)
PROTOCOL = "w2-monthly-mvo-mix-v1"


def prepare(source, output, approval_ref):
    recipe = object_json(source.read_bytes())

    def read(name):
        return pinned(source.parent, recipe[name])

    source_audit = object_json(read("source_audit"))
    source_policy = object_json(read("evaluation_policy"))
    config = object_json(read("training_config"))
    config.update(device="cpu", n_envs=1, vec_env="dummy", total_timesteps=2048)
    config["env"].update(
        random_start=False,
        min_episode_steps=1,
        max_episode_steps=None,
        reward_variant="return",
        commission_rate=0.00015,
        slippage_rate=0.0005,
        mdd_limit=1.0,
    )
    config["validation"].update(eval_freq=512, evaluate_initial=True)
    config["ppo"].update(
        n_steps=128, batch_size=64, n_epochs=4, net_arch={"pi": [32, 32], "vf": [32, 32]}
    )
    config["checkpoint"]["save_freq"] = 512
    tape_bytes, lineage = read("execution_tape"), read("lineage")
    tape = object_json(tape_bytes)
    output.mkdir(parents=True, mode=0o700)
    for name, cutoffs in WINDOWS.items():
        dataset_id = MIX_FOLD_DATASETS[name]
        window = WindowRecipe(
            directory=name,
            window_id="W2",
            bounds=("2008-01-01", *cutoffs),
            dataset_id=dataset_id,
            calendar_source="2008 W2 next-open tape and its corrected XKRX/XNYS schedules",
            policy_version=PROTOCOL,
            source_policy=DERIVED_SERVING_POLICY,
            assumptions=source_policy["assumptions"],
            limitations=[
                "Retrospective walk-forward experiment with distinct chronological test slices.",
                (
                    "Only aggregate derived research metrics can be published; "
                    "provider rights unverified."
                ),
                *source_policy["limitations"][1:],
            ],
        )
        path = write_window_recipe(
            output,
            window,
            tape_bytes,
            tape,
            lineage,
            source_audit["source_use"]["sources"],
            approval_ref,
            config,
        )
        result = json.loads(path.read_bytes())
        policy_path = path.parent / result["evaluation_policy"]["path"]
        policy = object_json(policy_path.read_bytes())
        policy["monthly_mix"] = {
            "protocol": PROTOCOL,
            "fold": name,
            "mvo_shares": list(MVO_SHARES),
            "seeds": list(SEEDS),
            "reward": "monthly_net_log_excess_over_matched_mvo_x100",
            "decision_schedule": "first_common_session_of_each_month",
            "seed_aggregation": "mean_mvo_share_before_execution",
            "test_role": "replay" if name == "2025-replay" else "walk_forward",
        }
        adjusted = json_bytes(policy)
        policy_path.write_bytes(adjusted)
        result["evaluation_policy"]["sha256"] = sha256(adjusted)
        path.write_bytes(json_bytes(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="W2 2008 recipe.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--approval-ref", required=True)
    args = parser.parse_args()
    prepare(args.source, args.output, args.approval_ref)


if __name__ == "__main__":
    main()
