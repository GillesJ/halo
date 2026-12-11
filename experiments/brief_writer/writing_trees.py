"""Count independent, human-ranked writing comparisons added in OpenAssistant 2."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from human_preferences import GENRE_REQUEST
from records import file_sha256, write_json, write_jsonl
from training_data import DISALLOWED, EXCLUDE, FILES, eligible

REVISION = "179dd21fc55192153d94adb0e0ce8f69e222bf75"
ARCHIVES = (
    "9638227b41b0a4fb69afa5d5c4b52e3fb6abfd56c9870d81bae32c9981e769b1",
    FILES["inkling-oasst-train.parquet"],
    "24002597bb13a7edd42d92f773762f25e285f72c31a70449393d0ded1dc7b416",
)


def quality(response):
    labels = response["labels"]
    if labels and "quality" in labels["name"]:
        i = labels["name"].index("quality")
        if labels["count"][i] >= 2:
            return labels["value"][i]
    return None


def compare_siblings(prompt, answers):
    genre = next((name for name, rx in GENRE_REQUEST.items() if rx.search(prompt[:450])), None)
    if not genre or not 4 <= len(prompt.split()) <= 360 or DISALLOWED.search(prompt) or EXCLUDE.search(prompt):
        return None
    valid = sorted(
        (a for a in answers if a["rank"] is not None and quality(a) is not None and not DISALLOWED.search(a["text"])),
        key=lambda a: (a["rank"], a["message_id"]),
    )
    if not valid or valid[0]["rank"] != 0 or quality(valid[0]) < 0.8:
        return None
    first = valid[0]
    for other in valid[1:]:
        lo, hi = sorted((len(first["text"].split()), len(other["text"].split())))
        if other["rank"] >= 2 and quality(first) - quality(other) >= 0.25 and 55 <= lo <= hi <= min(2 * lo, 1000):
            return genre, first, other
    return None


def inventory(source, old_train, old_validation, out):
    if tuple(file_sha256(p) for p in (source, old_train, old_validation)) != ARCHIVES:
        raise ValueError("the archive differs from the pinned publisher release")
    previous = set()
    for path in (old_train, old_validation):
        previous.update(pq.read_table(path, columns=["message_tree_id"]).column(0).unique().to_pylist())
    prompts, responses = {}, defaultdict(list)
    fields = [
        "message_tree_id",
        "message_id",
        "parent_id",
        "role",
        "lang",
        "review_result",
        "synthetic",
        "deleted",
        "rank",
        "labels",
        "text",
    ]
    archive = pq.ParquetFile(source)
    for batch in archive.iter_batches(batch_size=2048, columns=fields):
        for r in batch.to_pylist():
            if r["message_tree_id"] in previous or not eligible(r):
                continue
            if r["parent_id"] is None and r["role"] == "prompter":
                prompts[r["message_id"]] = r["text"].strip()
            elif r["role"] == "assistant" and r["parent_id"] == r["message_tree_id"]:
                responses[r["parent_id"]].append(r)
    candidates = []
    for tree, prompt in prompts.items():
        if pair := compare_siblings(prompt, responses[tree]):
            genre, chosen, rejected = pair
            candidates.append(
                {
                    "id": "OpenAssistant/oasst2:" + tree,
                    "group_id": tree,
                    "source_id": tree,
                    "dataset": "OpenAssistant/oasst2",
                    "revision": REVISION,
                    "license": "Apache-2.0",
                    "source_split": "train",
                    "prompt": prompt,
                    "genre": genre,
                    "chosen": chosen["text"],
                    "rejected": rejected["text"],
                    "message_ids": [chosen["message_id"], rejected["message_id"]],
                    "native_quality": [quality(chosen), quality(rejected)],
                }
            )
    write_jsonl(out / "candidate-trees.jsonl", candidates)
    write_json(
        out / "inventory.json",
        {
            "publisher_train_rows": archive.metadata.num_rows,
            "excluded_old_trees": len(previous),
            "new_english_first_turns": len(prompts),
            "candidate_groups": len(candidates),
            "genres": dict(Counter(r["genre"] for r in candidates)),
            "candidates_sha256": file_sha256(out / "candidate-trees.jsonl"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "old_train", "old_validation", "out"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    inventory(**vars(args))
