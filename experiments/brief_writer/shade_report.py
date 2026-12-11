"""Paired first-attempt development comparisons of iteration 17's arms at a registered step."""

import argparse
import json
from collections import Counter
from pathlib import Path

from records import file_sha256, read_jsonl, write_json, write_jsonl
from shade_schedule import SEED
from transfer_report import DETECTORS, answer_rows, paired

DEVELOPMENT = "321c0ba9b8037b78cd1683550313d06121dc3130f61020048442a219c276af86"
BASELINES = {
    "vanilla": "4ec9f0c548a0c1720700da363645e39e2d4b1f3791de881fbc0ca8f9cbaec916",
    "step-875": "f27aa4f999643fc835b7a7d6deee14353eca8b1b55cf1ae3352447eda36de156",
}
BASELINE_FOLDERS = {"vanilla": "vanilla", "step-875": "parent"}
COMPARISONS = (("B", "step-875"), ("B", "vanilla"), ("A", "step-875"), ("B", "A"))


def counts(rows):
    return {
        **{k: sum(r[k] for r in rows) for k in ("0.05", "0.01", "complete", "covered")},
        "assigned": len(rows),
        "quality_scored": sum(r["quality"] is not None for r in rows),
        "detectors": {
            d: {
                "flags": sum(r["detectors"][d]["flag"] is True for r in rows),
                "status": dict(Counter(r["detectors"][d]["status"] for r in rows)),
            }
            for d in DETECTORS
        },
    }


def development(root, update):
    """Rows and paired comparisons of both arms after ``update`` against vanilla, step 875 and each other."""
    iteration = root / "iteration-15"
    prompts_path = iteration / "data-v3/development.jsonl"
    if file_sha256(prompts_path) != DEVELOPMENT:
        raise ValueError("the development assignments differ from the frozen set")
    prompts = read_jsonl(prompts_path)
    writers = {}
    for name, digest in BASELINES.items():
        path = iteration / BASELINE_FOLDERS[name] / "development-rows.jsonl"
        if file_sha256(path) != digest:
            raise ValueError(f"{name}: verified development rows changed")
        writers[name] = read_jsonl(path)
    settings = {}
    for arm in ("A", "B"):
        folder = root / f"iteration-17/arm-{arm}/development-u{update:02d}"
        snapshot = json.loads((root / f"iteration-17/arm-{arm}/snapshots/u{update:02d}.json").read_text())
        writers[arm], settings[arm] = answer_rows(
            prompts,
            folder / "answers.jsonl",
            folder.with_name(folder.name + "-scored") / "instances.jsonl",
            {d: folder / d / "readings.jsonl" for d in DETECTORS},
            {d: iteration / f"{d}-thresholds.json" for d in DETECTORS},
            snapshot["adapter"],
        )
        write_jsonl(folder.parent / f"development-u{update:02d}-rows.jsonl", writers[arm])
    if settings["A"] != settings["B"]:
        raise ValueError("the arms' development answers used different generation settings")
    if any([r["group_id"] for r in rows] != [r["group_id"] for r in writers["vanilla"]] for rows in writers.values()):
        raise ValueError("writers cover different assignment orders")
    result = {
        "update": update,
        "counts": {name: counts(rows) for name, rows in writers.items()},
        "comparisons": {
            f"{a}-minus-{b}": {
                "all": paired(writers[b], writers[a], bootstrap_seed=SEED),
                "stories": paired(
                    [r for r in writers[b] if r["dataset"] == "tellmeastory"],
                    [r for r in writers[a] if r["dataset"] == "tellmeastory"],
                    bootstrap_seed=SEED,
                ),
            }
            for a, b in COMPARISONS
        },
    }
    write_json(root / f"iteration-17/development-u{update:02d}.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("update", type=int, choices=(16, 32))
    args = cli.parse_args()
    print(json.dumps(development(args.root, args.update)["counts"], indent=1))  # noqa: T201
