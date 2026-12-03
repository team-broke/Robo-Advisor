"""검토된 연구 preflight를 기준으로 보상·seed만 바꾼 실험 preflight를 만든다(학습 PC 전용).

기준 preflight와 같은 폴더에 ``training_config-<보상>-s<seed>[-<tag>].json``과
``preflight-<보상>-s<seed>[-<tag>].json``을 쓴다. 학습 설정에서 ``env.reward_variant``·``seed``와
``--set``으로 지정한 예산 값(``total_timesteps``, ``validation.eval_freq``, ``checkpoint.save_freq``) 외의
값, preflight에서 ``training_config`` 외의 값은 기준과 같아야 하며 다르면 중단한다.
``--short-arch-width``는 대칭인 두 은닉층과 0스텝 검증을 지정하는 탐색 옵션이며 등록은 별도로 검토한다.
기준과 같은 조합은 새 파일을 만들지 않고 기준 preflight를 그대로 쓴다.
각 preflight를 기술 검사한 뒤 허용 목록에 넣을 해시 목록(YAML)을 출력한다.

    python scripts/make_experiment_preflights.py ~/w2-inputs/approved-W2-derived/preflight.json \\
        --rewards return sharpe mdd_penalty --seeds 42 123 2024

    # 예산만 바꾼 시험(파일 이름에 tag가 붙는다)
    python scripts/make_experiment_preflights.py ~/w2-inputs/approved-W2-derived/preflight.json \
        --rewards return --seeds 42 --tag 1m --set total_timesteps=1000000 \
        --set validation.eval_freq=25000 --set checkpoint.save_freq=250000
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


# 보상·seed 외에 바꿀 수 있는 값(학습 예산과 그 간격). 다른 키는 받지 않는다.
OVERRIDABLE = (
    "total_timesteps",
    "validation.eval_freq",
    "checkpoint.save_freq",
    # #175 기울기 행동·학습 중 거래 문턱
    "env.action_mode",
    "env.max_tilt",
    "env.trade_band",
    # #182 관측 기간(N)과 MDD 페널티 강도(λ)
    "env.lookback",
    "env.penalty_lambda",
    # #194 MVO 추천 비중 관측
    "env.mvo_observation",
    "env.factor_beta_mode",
    # #205 학습 중 Safe-Guard 관찰 모드
    "env.training_safeguard",
)


def _value(text):
    """--set 값: 불리언(true/false) → 정수 → 실수 → 문자열 순으로 해석한다."""
    if text in ("true", "false"):
        return text == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            continue
    return text


def _pop(value, dotted):
    """키를 지우고, 그 때문에 비게 된 상위 항목도 지운다(기본값으로 채워지는 항목 비교용)."""
    *parents, key = dotted.split(".")
    chain = [value]
    for parent in parents:
        chain.append(chain[-1].get(parent, {}))
    chain[-1].pop(key, None)
    for holder, parent in zip(reversed(chain[:-1]), reversed(parents)):
        if holder.get(parent) == {}:
            holder.pop(parent)


def _put(value, dotted, item):
    *parents, key = dotted.split(".")
    for parent in parents:
        value = value.setdefault(parent, {})
    value[key] = item


def variant_config(base, reward, seed, overrides=None, *, short_arch_width=None):
    overrides = dict(overrides or {})
    unknown = set(overrides) - set(OVERRIDABLE)
    if unknown:
        raise ValueError(f"only {OVERRIDABLE} may be overridden, got {sorted(unknown)}")
    config = copy.deepcopy(base)
    config["env"]["reward_variant"] = reward
    config["seed"] = seed
    for key, item in overrides.items():
        _put(config, key, item)
    changed = list(overrides)
    if short_arch_width is not None:
        if type(short_arch_width) is not int or short_arch_width <= 0:
            raise ValueError("short architecture width must be a positive integer")
        if not 0 < overrides.get("total_timesteps", 100000) < 100000:
            raise ValueError("short architecture needs an explicit short timestep budget")
        layers = [short_arch_width, short_arch_width]
        _put(config, "ppo.net_arch", {"pi": layers.copy(), "vf": layers.copy()})
        _put(config, "validation.evaluate_initial", True)
        changed.extend(("ppo.net_arch", "validation.evaluate_initial"))
    # 보상·seed·지정한 예산 값 외에는 아무것도 바뀌지 않았는지 스스로 확인한다.
    left, right = copy.deepcopy(base), copy.deepcopy(config)
    for value in (left, right):
        value["env"].pop("reward_variant", None)
        value.pop("seed", None)
        for key in changed:
            _pop(value, key)
    if left != right:
        raise ValueError(
            "variant changed settings other than reward, seed and the budget overrides"
        )
    return config


def make_variants(base_path, rewards, seeds, overrides=None, tag=None, *, short_arch_width=None):
    if tag is not None and not tag.replace("-", "").isalnum():
        raise ValueError("tag must be alphanumeric (dashes allowed)")
    if short_arch_width is not None and not tag:
        raise ValueError("short architecture requires a tag")
    suffix = f"-{tag}" if tag else ""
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
            if (reward, seed) == base_key and not overrides and short_arch_width is None:
                path, content = base_path, base_bytes
            else:
                config = variant_config(
                    base_config, reward, seed, overrides, short_arch_width=short_arch_width
                )
                config_path = root / f"training_config-{reward}-s{seed}{suffix}.json"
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
                path = root / f"preflight-{reward}-s{seed}{suffix}.json"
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
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=f"학습 예산·환경 옵션 변경. 허용 키: {', '.join(OVERRIDABLE)}",
    )
    parser.add_argument("--tag", help="파일 이름 접미사(예산을 바꾼 경우 필수)")
    parser.add_argument(
        "--short-arch-width", type=int, help="두 은닉층의 공통 폭을 적용하고 0스텝 검증을 추가"
    )
    args = parser.parse_args(argv)
    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        overrides[key] = _value(value)
    if overrides and not args.tag:
        parser.error("--set requires --tag so the variant files do not collide")
    rows = make_variants(
        args.base,
        args.rewards,
        args.seeds,
        overrides,
        args.tag,
        short_arch_width=args.short_arch_width,
    )
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    if any(row["technical_status"] != "passed" for row in rows):
        raise SystemExit("technical check failed for at least one preflight")
    print("\npreflight_spec_sha256:")
    for row in rows:
        note = f", {args.tag}" if args.tag else ""
        print(f"  - {row['sha256']}  # {row['reward']}, seed {row['seed']}{note}")


if __name__ == "__main__":
    main()
