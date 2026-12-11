"""Audit iteration 15's registered Beemo inventory before fitting either pilot."""

import argparse
import json
from collections import Counter
from pathlib import Path

from paper_collection import reserved_group
from published_sources import beemo, fetch
from records import file_sha256, read_jsonl, write_json
from training_data import Overlap


def generator_family(generator):
    if generator.startswith("meta-llama/Llama-2-"):
        return "llama2"
    if generator in {"allenai/tulu-2-7b", "allenai/tulu-2-13b"}:
        return "tulu2"
    return "other_requires_review"


def audit(root):
    raw = root / "published-sources/raw"
    fetch(raw)
    eligible = {r["id"]: r for r in beemo(raw, Overlap())}
    catalog = root / "paper/published"
    counts = json.loads((catalog / "coverage.json").read_bytes())
    splits = {}
    seen_groups = set()
    seen_parents = set()
    for split in ("train", "validation"):
        path = catalog / "pool" / f"beemo-{split}.jsonl"
        rows = read_jsonl(path)
        if len(rows) != counts[f"beemo/{split}"]:
            raise ValueError(f"{split} pool size differs from the frozen inventory")
        generators = Counter()
        for row in rows:
            source = eligible[row["id"]]
            if any(row[key] != value for key, value in source.items()):
                raise ValueError(f"{row['id']} differs from its pinned source")
            group, parent = row["group_id"], row["parent_id"]
            if group in seen_groups or parent in seen_parents or reserved_group(group) != (split == "validation"):
                raise ValueError(f"{row['id']} violates the frozen group split")
            seen_groups.add(group)
            seen_parents.add(parent)
            generators[row["generator"]] += 1
        families = Counter()
        for generator, count in generators.items():
            families[generator_family(generator)] += count
        splits[split] = {
            "rows": len(rows),
            "sha256": file_sha256(path),
            "generators": dict(sorted(generators.items())),
            "families": dict(families),
        }
    valid = splits["validation"]
    return {
        "splits": splits,
        "registered_validation_pairs": 73,
        "validation_upper_bound_after_direct_llama2_exclusion": valid["rows"] - valid["families"].get("llama2", 0),
        "validation_upper_bound_after_llama2_and_tulu2_exclusion": valid["families"].get("other_requires_review", 0),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    write_json(args.receipt, result)
    if result["validation_upper_bound_after_direct_llama2_exclusion"] < result["registered_validation_pairs"]:
        raise SystemExit("Registered Beemo validation inventory failed. See the receipt.")
