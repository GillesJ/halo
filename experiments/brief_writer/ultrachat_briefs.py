"""Inventory the two official UltraChat training splits and collect a prospective validation sample."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from paper_collection import reserved_group
from paper_data import GENRES, ULTRACHAT, eligible_prompt, genre_of, protect_inventory, protected_text, write_inventory
from records import file_sha256, sha256_text
from writing_requests import QUESTION

SHARDS = {
    "train_gen": (
        "8172417116ff18bb0d1ecc2166a658ebabf79a6c9cf02d8cad411fa764548663",
        "8b9e9ce202df576400e6727fcabb027bc92449767bec00871190d81f1b330de1",
        "1fe9ba24c1bc2be447041e93aaca4689342e25470e6dedd4101019decf151922",
    ),
    "train_sft": (
        "afa8fa7426081b2a0e732fb50dbb5cd402a28ad5f0dbe66c0d996d63e7220727",
        "c8230190bc8b29084c974ff32f05589b458fad1908fc4b2fb2b9e1e9f7921f03",
        "6fe7d2a5e95cf660f972ecaf304aa5632d7f53384e4b0e0d0f44d9c96733c03e",
    ),
}


def question_genre(prompt):
    if QUESTION.match(prompt) and eligible_prompt(prompt):
        return "explanatory"
    return None


def take_reserved(buckets):
    reserved = []
    for genre in GENRES:
        eligible = sorted(
            (r for r in buckets[genre] if reserved_group(r["group_id"])),
            key=lambda r: sha256_text("paper-17/" + r["group_id"]),
        )[:64]
        ids = {r["group_id"] for r in eligible}
        buckets[genre] = [r for r in buckets[genre] if r["group_id"] not in ids]
        reserved.extend(eligible)
    return reserved


def inventory(cache, benchmark, root, *, questions=False):
    protected = protected_text(benchmark, root)
    previous = ("intake", "marketing", "grounded")
    if questions:
        previous += ("ultrachat", "reserved")
    for name in previous:
        protect_inventory(root / "paper" / name, protected)
    buckets, seen, counts = defaultdict(list), set(), {}
    classify = question_genre if questions else genre_of
    for split, digests in SHARDS.items():
        counts[split] = 0
        for path, digest in zip(sorted(cache.glob(split + "-*.parquet")), digests, strict=True):
            if file_sha256(path) != digest:
                raise ValueError(f"{path.name} differs from the published UltraChat split")
            for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["prompt_id", "prompt"]):
                counts[split] += batch.num_rows
                for row in batch.to_pylist():
                    uid, prompt = row["prompt_id"], row["prompt"].strip()
                    genre = classify(prompt)
                    if not genre or uid in seen or protected.check(prompt):
                        continue
                    seen.add(uid)
                    protected.check(prompt, insert=True)
                    buckets[genre].append(
                        {
                            "id": f"ultrachat:{uid}",
                            "source_id": uid,
                            "group_id": sha256_text(prompt),
                            "prompt": prompt,
                            "genre": genre,
                            "source_split": split,
                            "dataset": "HuggingFaceH4/ultrachat_200k",
                            "revision": ULTRACHAT,
                            "license": "MIT",
                        }
                    )
    meta = {"revision": ULTRACHAT, "source_rows": counts}
    if questions:
        return write_inventory(root / "paper/questions", buckets, meta, ("explanatory",))
    reserved = take_reserved(buckets)
    return {
        "reserved": write_inventory(root / "paper/reserved", {"mixed": reserved}, meta, ("mixed",)),
        "ultrachat": write_inventory(root / "paper/ultrachat", buckets, meta, GENRES),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "benchmark", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument(
        "--questions", action="store_true", help="collect fresh explanatory questions after the ordinary intake"
    )
    args = cli.parse_args()
    print(json.dumps(inventory(args.cache, args.benchmark, args.root, questions=args.questions), indent=2))  # noqa: T201
