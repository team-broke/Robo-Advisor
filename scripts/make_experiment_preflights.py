"""검토된 연구 preflight를 기준으로 보상·seed만 바꾼 실험 preflight를 만든다(학습 PC 전용).

기준 preflight와 같은 폴더에 ``training_config-<보상>-s<seed>.json``과
``preflight-<보상>-s<seed>.json``을 쓴다. 학습 설정에서 ``env.reward_variant``와 ``seed`` 외의
값, preflight에서 ``training_config`` 외의 값은 기준과 같아야 하며 다르면 중단한다.
기준과 같은 조합은 새 파일을 만들지 않고 기준 preflight를 그대로 쓴다.
각 preflight를 기술 검사한 뒤 허용 목록에 넣을 해시 목록(YAML)을 출력한다.

    python scripts/make_experiment_preflights.py ~/w2-inputs/approved-W2-derived/preflight.json \\
        --rewards return sharpe mdd_penalty --seeds 42 123 2024
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from robo_advisor.ops.ppo_preflight import check_inputs, json_bytes, object_json
from robo_advisor.rl.rewards import RewardVariant


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def variant_config(base, reward, seed):
    config = copy.deepcopy(base)
    config["env"]["reward_variant"] = reward
    config["seed"] = seed
    # 보상·seed 외에는 아무것도 바뀌지 않았는지 스스로 확인한다.
    left, right = copy.deepcopy(base), copy.deepcopy(config)
    for value in (left, right):
        value["env"].pop("reward_variant", None)
        value.pop("seed", None)
    if left != right:
        raise ValueError("variant changed settings other than reward and seed")
    return config


def make_variants(base_path, rewards, seeds):
    base_path = Path(base_path).resolve()
    root = base_path.parent
    base_bytes = base_path.read_bytes()
    base_spec = object_json(base_bytes)
    descriptor = base_spec["training_config"]
    config_bytes = (root / descriptor["path"]).read_bytes()
    if sha256(config_bytes) != descriptor["sha256"]:
        raise ValueError("base training config does not match its preflight")
    base_config = object_json(config_bytes)
    # 설정 파일에 없는 값은 학습기 기본값이 적용되므로 기본값까지 해석한 실제 조합과 비교한다.
    effective = check_inputs(base_spec, root).config
    if effective is None:
        raise ValueError("base preflight did not pass the technical check")
    base_key = (effective.env.reward_variant.value, effective.seed)
    rows = []
    for reward in rewards:
        RewardVariant(reward)
        for seed in seeds:
            if (reward, seed) == base_key:
                path, content = base_path, base_bytes
            else:
                config = variant_config(base_config, reward, seed)
                config_path = root / f"training_config-{reward}-s{seed}.json"
                config_path.write_bytes(json_bytes(config))
                spec = {
                    **base_spec,
                    "training_config": {
                        "path": config_path.name,
                        "sha256": sha256(config_path.read_bytes()),
                    },
                }
                if {k: v for k, v in spec.items() if k != "training_config"} != {
                    k: v for k, v in base_spec.items() if k != "training_config"
                }:
                    raise ValueError("variant preflight changed fields other than training_config")
                path = root / f"preflight-{reward}-s{seed}.json"
                content = json_bytes(spec)
                path.write_bytes(content)
            report = check_inputs(object_json(content), root).result
            rows.append(
                {
                    "reward": reward,
                    "seed": seed,
                    "preflight": path.name,
                    "sha256": sha256(content),
                    "technical_status": report["technical_status"],
                    "source_use_policy": report.get("source_use_policy"),
                }
            )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="검토된 기준 preflight.json")
    parser.add_argument("--rewards", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    args = parser.parse_args(argv)
    rows = make_variants(args.base, args.rewards, args.seeds)
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    if any(row["technical_status"] != "passed" for row in rows):
        raise SystemExit("technical check failed for at least one preflight")
    print("\npreflight_spec_sha256:")
    for row in rows:
        print(f"  - {row['sha256']}  # {row['reward']}, seed {row['seed']}")


if __name__ == "__main__":
    main()
