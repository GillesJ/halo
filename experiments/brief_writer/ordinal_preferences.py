"""Screen writing preferences derived from same-prompt human ratings on the original HelpSteer training split."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

from human_preferences import GENRE_REQUEST, training_overlap
from journal import Journal
from records import file_sha256, read_jsonl, sha256_text, write_json, write_jsonl
from training_data import DISALLOWED, EXCLUDE
from training_mage import training_scorer

REVISION = "3ca5d59c1bc1080af195b4254e7407db60b6f450"
TRAIN_SHA256 = "f0fa6f240622691ee2f2e9777f7d3dacf1b9f035223e6edf611dd4278a5cf519"


def preferred_pair(rows):
    pairs = []
    for (i, chosen), (j, rejected) in permutations(rows, 2):
        gap = chosen["helpfulness"] - rejected["helpfulness"]
        if gap < 2 or min(chosen[k] for k in ("helpfulness", "correctness", "coherence")) < 3:
            continue
        if any(chosen[k] < rejected[k] for k in ("correctness", "coherence")):
            continue
        a, b = chosen["response"].strip(), rejected["response"].strip()
        lo, hi = sorted((len(a.split()), len(b.split())))
        if a != b and 55 <= lo <= hi <= min(1000, lo * 2) and not any(DISALLOWED.search(t) for t in (a, b)):
            pairs.append((-gap, i, j, chosen, rejected))
    return min(pairs, key=lambda x: x[:3]) if pairs else None


def candidates(source):
    if file_sha256(source) != TRAIN_SHA256:
        raise ValueError("the HelpSteer training archive changed")
    groups = defaultdict(list)
    count = 0
    with gzip.open(source, "rt", encoding="utf-8") as lines:
        for i, line in enumerate(lines):
            row = json.loads(line)
            prompt = row["prompt"].strip()
            count += 1
            genre = next((name for name, rx in GENRE_REQUEST.items() if rx.search(prompt[:450])), None)
            if (
                genre
                and 4 <= len(prompt.split()) <= 360
                and not EXCLUDE.search(prompt)
                and not DISALLOWED.search(prompt)
            ):
                groups[prompt, genre].append((i, row))
    if count != 35331:
        raise ValueError("expected every publisher training response")
    for (prompt, genre), group in groups.items():
        if pair := preferred_pair(group):
            _, i, j, chosen, rejected = pair
            yield {
                "id": f"nvidia/HelpSteer:train:{i}-{j}",
                "dataset": "nvidia/HelpSteer",
                "source_split": "train",
                "source_id": [i, j],
                "revision": REVISION,
                "license": "CC-BY-4.0",
                "group_id": sha256_text(prompt),
                "prompt": prompt,
                "genre": genre,
                "chosen": chosen["response"].strip(),
                "rejected": rejected["response"].strip(),
                "ordinal_ratings": [
                    {k: r[k] for k in ("helpfulness", "coherence", "correctness", "complexity", "verbosity")}
                    for r in (chosen, rejected)
                ],
            }


def audit(source, benchmark, root):
    folders = root / "full/human-preferences"
    prior = folders / "helpsteer2"
    out = folders / "ordinal"
    overlap = training_overlap(benchmark, root, (folders, prior))
    trees = folders / "oasst2/candidate-trees.jsonl"
    if file_sha256(trees) != json.loads((trees.parent / "inventory.json").read_bytes())["candidates_sha256"]:
        raise ValueError("the inventory of ranked OpenAssistant trees changed")
    previous = prior / "prose-input.jsonl"
    if file_sha256(previous) != json.loads((prior / "selection.json").read_bytes())["inputs_sha256"]:
        raise ValueError("the previous screen differs from its receipt")
    inputs = read_jsonl(previous)
    score, protocol = training_scorer(Journal(out / "journal"))
    records = []
    for row in [*candidates(source), *read_jsonl(trees)]:
        texts = [row[k] for k in ("prompt", "chosen", "rejected")]
        if any(overlap.check(t) for t in texts):
            continue
        for text in texts:
            overlap.check(text, insert=True)
        readings = {side: score(row[side]) for side in ("chosen", "rejected")}
        eligible = (
            all(v["status"] == "ok" for v in readings.values())
            and readings["rejected"]["score"] - readings["chosen"]["score"] >= 1
        )
        record = {**row, "mage": readings, "require_fulfillment": True}
        records.append({**record, "eligible": eligible})
        if eligible:
            inputs.append(record)
    write_jsonl(out / "source-audit.jsonl", records)
    write_jsonl(out / "prose-input.jsonl", inputs)
    write_json(
        out / "audit.json",
        {
            "publisher_train": 35331,
            "source_sha256": TRAIN_SHA256,
            "earlier_sha256": file_sha256(previous),
            "candidates": dict(Counter(r["dataset"] for r in records)),
            "eligible": dict(Counter(r["dataset"] for r in records if r["eligible"])),
            "combined_by_genre": dict(Counter(r["genre"] for r in inputs)),
            "inputs_sha256": file_sha256(out / "prose-input.jsonl"),
            "audit_sha256": file_sha256(out / "source-audit.jsonl"),
            "protocol": protocol,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "benchmark", "root"):
        parser.add_argument(field, type=Path)
    audit(**vars(parser.parse_args()))
