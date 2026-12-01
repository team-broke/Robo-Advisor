"""Build a new PPO input directory from reviewed, pinned execution evidence."""

import argparse
from pathlib import Path
import tempfile

import pandas as pd

from robo_advisor.features.dataset import TEAM12_ASSETS
from robo_advisor.ops.ppo_preflight import check_inputs, json_bytes, object_json, pinned, sha256
from robo_advisor.rl.market_execution import ENVIRONMENT_VERSION
from robo_advisor.rl.market_execution_input import EXECUTION_FILE, read_execution


def _write(root, name, content):
    (root / name).write_bytes(content)
    return {"path": name, "sha256": sha256(content)}


def convert_next_open(recipe_path, output):
    recipe = object_json(recipe_path.read_bytes())
    evidence = {
        name: pinned(recipe_path.parent, recipe[name])
        for name in ("lineage", "source_audit", "calendar", "evaluation_policy", "training_config")
    }
    audit = object_json(evidence["source_audit"])
    if audit.get("source_use", {}).get("status") != "confirmed":
        raise ValueError("Research PPO source-use rights have not been confirmed")
    if audit.get("status") == "failed":
        raise ValueError("The source audit has unresolved failures")
    tape_bytes = pinned(recipe_path.parent, recipe["execution_tape"])
    execution = read_execution(object_json(tape_bytes), TEAM12_ASSETS)
    evaluation = object_json(evidence["calendar"])
    dates = pd.DatetimeIndex([pd.Timestamp(date) for date in evaluation["evaluation_at"]])
    dates = dates.tz_convert("UTC")
    frames = execution.frames()
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        root = Path(temporary) / "inputs"
        (root / "native").mkdir(parents=True)
        files = {EXECUTION_FILE: _write(root, f"native/{EXECUTION_FILE}", tape_bytes)}
        for name, frame in zip(("returns", "rsi", "macd"), frames):
            path = f"native/{name}.parquet"
            frame.reindex(dates).to_parquet(root / path)
            files[f"{name}.parquet"] = {"path": path, "sha256": sha256((root / path).read_bytes())}
        lineage = object_json(evidence["lineage"])
        manifest = {
            "conversion_version": ENVIRONMENT_VERSION,
            "dataset_kind": lineage["dataset_kind"],
            "source_lineage_sha256": sha256(evidence["lineage"]),
            "asset_order": list(TEAM12_ASSETS),
            "window_id": recipe["window_id"],
            "training_approved": False,
            "files": files,
        }
        spec = {
            "schema_version": 1,
            "kind": "research",
            "dataset_id": recipe["dataset_id"],
            "window_id": recipe["window_id"],
            "currency": "KRW",
            "periods": recipe["periods"],
            "dataset": files,
            "dataset_manifest": _write(root, "native/manifest.json", json_bytes(manifest)),
        }
        for name, content in evidence.items():
            spec[name] = _write(root, f"{name}.json", content)
        check = check_inputs(spec, root).result
        if check["technical_status"] != "passed" or check["source_status"] == "failed":
            raise ValueError(f"next-open preflight rejected the input: {check['reasons']}")
        _write(root, "preflight.json", json_bytes(spec))
        _write(root, "preflight-result.json", json_bytes(check))
        root.rename(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    print(convert_next_open(args.recipe, args.output))


if __name__ == "__main__":
    main()
