"""Audit protected reference texts by their frozen assignment IDs without exporting any benchmark references."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from prepare import SOURCES
from records import file_sha256, read_jsonl, sha256_text, write_json
from shade_data import row_texts, verified
from splits import FROZEN_SPLIT_SHA256
from story import official_examples
from training_data import Overlap

ITERATION_16 = ("qualification", "round-1", "round-2", "round-3", "round-4", "validation", "human-controls")
PROBES = ("probes-1", "probes-2")


def reference_index(root):
    """Index the development and holdout reference texts by their frozen assignment IDs."""
    cache = root / "iteration-16/assets/protected"
    benchmark = root / "iteration-15/data-v3"
    wanted = defaultdict(set)
    story_hashes = {}
    for fname in ("development.jsonl", "holdout.jsonl"):
        for r in read_jsonl(verified(benchmark / fname, FROZEN_SPLIT_SHA256[fname])):
            wanted[r["dataset"]].add(r["source_id"])
            if r["dataset"] == "tellmeastory":
                story_hashes[r["source_id"]] = r["reference_sha256"]
    index = Overlap()
    counts = Counter()
    seen = defaultdict(set)

    def protect(dataset, group, text):
        if not text:
            return
        seen[dataset].add(group)
        counts[dataset] += 1
        index.check(text, insert=True)

    raid = verified(cache / SOURCES["raid"]["filename"], SOURCES["raid"]["sha256"])
    with raid.open(newline="") as src:
        for record in csv.DictReader(src):
            if record["source_id"] in wanted["raid"]:
                protect("raid", record["source_id"], record["generation"])
    beemo = verified(root / "published-sources/raw/Beemo/beemo.parquet", SOURCES["beemo"]["sha256"])
    cols = ("model_output", "human_output", "human_edits", "llama-3.1-70b_edits", "gpt-4o_edits")
    for batch in pq.ParquetFile(beemo).iter_batches(columns=["prompt_id", *cols]):
        for record in batch.to_pylist():
            if record["prompt_id"] in wanted["beemo"]:
                for k in cols:
                    protect("beemo", record["prompt_id"], record[k])
    for record in official_examples(cache):
        group = record["example_id"]
        if group in wanted["tellmeastory"]:
            if sha256_text(record["targets"]) != story_hashes[group]:
                raise ValueError("published story reference hash mismatch")
            protect("tellmeastory", group, record["targets"])
    if any(wanted[k] != seen[k] for k in ("raid", "beemo", "tellmeastory")):
        raise ValueError("missing protected reference groups")
    return index, counts, seen, {"raid": file_sha256(raid), "beemo": file_sha256(beemo)}


def partition_texts(name, row):
    if name == "human-controls":
        return [row["text"]]
    return row_texts(row) if "chosen" in row else [row["prompt"]]


def audit(root, iteration="iteration-16", partitions=ITERATION_16):
    dest = root / iteration
    index, counts, seen, sources = reference_index(root)
    hits = []
    total = 0
    for name in partitions:
        for row in read_jsonl(dest / "splits" / (name + ".jsonl")):
            texts = partition_texts(name, row)
            total += len(texts)
            if any(index.check(t) for t in texts):
                hits.append({"partition": name, "assignment_id": row["id"]})
    result = {
        "reference_counts": dict(counts),
        "reference_groups": {k: len(v) for k, v in seen.items()},
        "compared_training_side_texts": total,
        "exclusion_hits": hits,
        "final_premise_panel": "separate sealed check in shade_data.insert_sealed",
        "writingbench": "prompts protected, evaluation ballots excluded from training",
        "reference_sources_sha256": sources,
    }
    write_json(dest / "splits/reference-audit.json", result)
    if hits:
        raise ValueError("registered assignments overlap protected references; see audit")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--probes", action="store_true", help="audit the iteration-17 forgetting probes")
    args = cli.parse_args()
    result = audit(args.root, "iteration-17", PROBES) if args.probes else audit(args.root)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
