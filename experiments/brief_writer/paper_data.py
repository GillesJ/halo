"""Build and freeze independent writing briefs and screened DPO splits for Inkling Mini."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from human_preferences import GENRE_REQUEST
from paper_collection import GENRES, SPLIT_TARGETS, is_validation_group
from policy_data import protected
from records import file_sha256, index_by_id, read_jsonl, sha256_text, write_json, write_jsonl
from training_data import DISALLOWED, EXCLUDE
from writing_requests import direct_request

REVISION = "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa"
WIKINEWS = "b4c2ec3857fcac203c40b8d61586e934ed07c128"
NEWS_YEARS = tuple(str(y) for y in range(2006, 2018))
ULTRACHAT = "8049631c405ae6576f93f445c6b8166f76f5505a"
WIKIPEDIA = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
WRITINGPROMPTS = "35f0aa359452ba8147b34d925684fccee26679cc"
SHARDS = (
    "512cb90bf3c8a6772e97c43977d10177b2726118a107eaf8de4797a604e09df8",
    "abd9a7addee6a33448a887dfa8f2d405f3ad5ad25ed7a87b6bbebdce1232d0ab",
    "f4271506f5ece9c1c1a5bcbaa9c5a39c7334be6830a2a25c1597985578751172",
    "397604789df6e8c874a542a5f71db65838e829bdf0d61eeafeb119fed80bf517",
    "f270bf6178b6f157907ff267cd7fe7f175513eeda5340b5cf7dbb439faaa3bae",
    "da97a3af7cff06a6f29f7f3791cc319b2c31a1795d74cf22d9abf1a074bf31c7",
)
MARKETING = (
    (
        "suehuynh/marketing-instruct-4k",
        "7a46ef57d52954334f28df0a7b78f0d855bf6f14",
        "9eef2b112f703092315fff5444e37e375812675fb4f7e969d653e1c036b7344f",
        "original_prompt",
    ),
    (
        "marketeam/marketing_user_prompts_unfiltered",
        "b47344e90049d869378732a48aeb64e077cf5edd",
        "842200b6f5d3578b144c71f13f88e741df4ff730f80e278a4b8d824f19dfb29a",
        "user_input",
    ),
)
EXPLANATION = re.compile(r"\b(?:explain|describe how|write an explanation|write a tutorial)\b", re.I)


class InsufficientPairs(ValueError):
    """The screened data cannot yet form the registered split."""


def eligible_prompt(prompt):
    return 4 <= len(prompt.split()) <= 360 and not DISALLOWED.search(prompt) and not EXCLUDE.search(prompt)


def genre_of(prompt):
    if not eligible_prompt(prompt):
        return None
    for genre, regex in GENRE_REQUEST.items():
        if regex.search(prompt[:450]):
            return genre
    if EXPLANATION.search(prompt[:450]):
        return "explanatory"
    return None


def protected_text(benchmark, root):
    overlap = protected(root, benchmark)
    for r in read_jsonl(root / "full/policy-draws/assignments.jsonl"):
        overlap.check(r["prompt"], insert=True)
    for r in read_jsonl(root / "full/policy-draws/draws.jsonl"):
        for a in r["answers"]:
            overlap.check(a["text"], insert=True)
    return overlap


def inventory(cache, benchmark, root, output):
    overlap = protected_text(benchmark, root)
    buckets = defaultdict(list)
    total = 0
    for shard, expected in enumerate(SHARDS):
        path = cache / f"train-{shard:05}-of-00006.parquet"
        if file_sha256(path) != expected:
            raise ValueError(f"official train shard differs: {path.name}")
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=["messages"]):
            for i, turns in enumerate(batch.column(0).to_pylist(), offset):
                if not turns or turns[0]["role"] != "user":
                    continue
                prompt = turns[0]["content"].strip()
                genre = genre_of(prompt)
                if not genre or overlap.check(prompt):
                    continue
                overlap.check(prompt, insert=True)
                source = f"{path.name}:{i}"
                buckets[genre].append(
                    {
                        "id": f"smol-magpie-ultra:train:{source}",
                        "group_id": sha256_text(prompt),
                        "source_id": source,
                        "source_split": "train",
                        "dataset": "HuggingFaceTB/smoltalk",
                        "subset": "smol-magpie-ultra",
                        "revision": REVISION,
                        "license": "Apache-2.0",
                        "genre": genre,
                        "prompt": prompt,
                    }
                )
            offset += batch.num_rows
        total += offset
    return write_inventory(output, buckets, {"release": REVISION, "source_rows": total}, GENRES)


def marketing_inventory(files, benchmark, root, output):
    overlap = protected_text(benchmark, root)
    primary = root / "paper/intake"
    protect_inventory(primary, overlap)
    buckets, sources = defaultdict(list), {}
    for path, (dataset, revision, digest, column) in zip(files, MARKETING, strict=True):
        if file_sha256(path) != digest:
            raise ValueError(f"{dataset} CSV differs from its pinned release")
        count = 0
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for i, record in enumerate(csv.DictReader(stream)):
                count += 1
                prompt = record[column].strip()
                genre = genre_of(prompt)
                if genre not in ("copy", "article") or overlap.check(prompt):
                    continue
                overlap.check(prompt, insert=True)
                buckets[genre].append(
                    {
                        "id": f"{dataset}:train:{i}",
                        "source_id": i,
                        "source_split": "train",
                        "dataset": dataset,
                        "group_id": sha256_text(prompt),
                        "revision": revision,
                        "license": "Apache-2.0",
                        "genre": genre,
                        "prompt": prompt,
                    }
                )
        sources[dataset] = {"revision": revision, "sha256": digest, "source_rows": count}
    return write_inventory(
        output,
        buckets,
        {"sources": sources, "primary_sha256": file_sha256(primary / "inventory.json")},
        ("copy", "article"),
    )


def protect_inventory(folder, overlap):
    manifest = json.loads((folder / "inventory.json").read_bytes())
    for genre, value in manifest["inventory"].items():
        path = folder / genre / "inventory.jsonl"
        if file_sha256(path) != value["sha256"]:
            raise ValueError("the protected writing inventory changed")
        for r in read_jsonl(path):
            overlap.check(r["prompt"], insert=True)


def training_source(row):
    if row.get("dataset") == "euclaise/writingprompts":
        return row.get("revision") == WRITINGPROMPTS and row["source_split"] == "train"
    if row.get("dataset") == "wikimedia/wikipedia":
        return (
            row.get("revision") == WIKIPEDIA and row.get("subset") == "20231101.en" and row["source_split"] == "train"
        )
    if row.get("dataset") == "HuggingFaceH4/ultrachat_200k":
        return row.get("revision") == ULTRACHAT and row["source_split"] in ("train_sft", "train_gen")
    if row.get("dataset") == "malteos/wikinews":
        return (
            row.get("language") == row.get("subset") == "en"
            and row.get("revision") == WIKINEWS
            and row["source_split"] in NEWS_YEARS
        )
    return row["source_split"] == "train"


def write_inventory(output, buckets, metadata, genres):
    manifest = {**metadata, "inventory": {}, "pilot": {}}
    for genre in genres:
        rows = sorted(buckets[genre], key=lambda r: sha256_text("paper-17/" + r["group_id"]))
        dest = output / genre / "inventory.jsonl"
        write_jsonl(dest, rows)
        manifest["inventory"][genre] = {"count": len(rows), "sha256": file_sha256(dest)}
        manifest["pilot"][genre] = min(256, len(rows))
        for i in range(0, len(rows), 256):
            folder = output / genre / str(i // 256)
            assignments = folder / "assignments.jsonl"
            write_jsonl(assignments, rows[i : i + 256])
            write_json(
                folder / "source.json",
                {"count": min(256, len(rows) - i), "assignments_sha256": file_sha256(assignments)},
            )
    write_json(output / "inventory.json", manifest)
    return manifest


def freeze(pairs, output, *, size="full", tokenizer, overlap):
    """Use one independent group per pair. Reserve validation before training."""
    index_by_id(pairs)
    train, validation = [], []
    n_train, n_valid = SPLIT_TARGETS[size]
    counts, roles, lengths = {}, {}, {}
    for genre in GENRES:
        bucket = []
        for r in sorted(
            (p for p in pairs if p["genre"] == genre), key=lambda p: sha256_text("split-17/" + p["group_id"])
        ):
            if size != "pilot" and not direct_request(r):
                continue
            texts = [r[k] for k in ("prompt", "chosen", "rejected")]
            if not training_source(r) or any(overlap.check(t) for t in texts):
                continue
            sizes = []
            for answer in texts[1:]:
                dialog = [{"role": "user", "content": texts[0]}, {"role": "assistant", "content": answer}]
                ids = tokenizer.apply_chat_template(dialog, tokenize=True, reasoning_effort="low", return_dict=False)
                if not ids or ids[-1] != tokenizer.eos_token_id or len(ids) > 3072:
                    break
                sizes.append(len(ids))
            if len(sizes) != 2 or texts[1] == texts[2]:
                continue
            for t in texts:
                overlap.check(t, insert=True)
            bucket.append({**r, "dialog_tokens": sizes})
        counts[genre] = len(bucket)
        held = [r for r in bucket if is_validation_group(r)]
        roles[genre] = {"train": len(bucket) - len(held), "validation": len(held)}
        validation.extend(held[:n_valid])
        available = [r for r in bucket if not is_validation_group(r)]
        if size == "screened-pilot":
            # Reserve one of each preference-length direction before filling a small cohort by seeded rank.
            reserved = {}
            for r in available:
                preferred, rejected = r["dialog_tokens"]
                if preferred != rejected:
                    reserved.setdefault(preferred > rejected, r["group_id"])
            available.sort(key=lambda r: r["group_id"] not in reserved.values())
        selected = available[:n_train]
        train.extend(selected)
        lengths[genre] = {
            "longer": sum(r["dialog_tokens"][0] > r["dialog_tokens"][1] for r in selected),
            "shorter": sum(r["dialog_tokens"][0] < r["dialog_tokens"][1] for r in selected),
        }
    summary = {
        "eligible": counts,
        "roles": roles,
        "preferred_length": lengths,
        "required_per_genre": [n_train, n_valid],
    }
    ready = (
        len(train) == 4 * n_train
        and len(validation) == 4 * n_valid
        and all(n >= n_train + n_valid for n in counts.values())
        and (size == "pilot" or all(min(d.values()) > 0 for d in lengths.values()))
    )
    write_json(output / "coverage.json", {**summary, "ready": ready})
    if not ready:
        raise InsufficientPairs(f"insufficient independent screened pairs or length coverage: {summary}")
    hashes = {}
    for split, rows in (("train", train), ("validation", validation)):
        path = output / f"{split}.jsonl"
        write_jsonl(path, sorted(rows, key=lambda r: sha256_text("order-17/" + r["id"])))
        hashes[split] = file_sha256(path)
    write_json(
        output / "splits.json",
        {**summary, "hashes": hashes, "counts": {"train": len(train), "validation": len(validation)}},
    )


def load_splits(folder, size):
    manifest = json.loads((folder / "splits.json").read_bytes())
    parts = []
    used = set()
    for name, per_genre in zip(("train", "validation"), SPLIT_TARGETS[size], strict=True):
        path = folder / f"{name}.jsonl"
        if file_sha256(path) != manifest["hashes"][name]:
            raise ValueError(f"{name} split changed after freezing")
        rows = read_jsonl(path)
        if Counter(r["genre"] for r in rows) != dict.fromkeys(GENRES, per_genre):
            raise ValueError("incomplete genre coverage")
        for r in rows:
            if size != "pilot" and not direct_request(r):
                raise ValueError(f"{name} contains a prompt outside its writing genre")
            if r["group_id"] in used or not training_source(r) or is_validation_group(r) != (name == "validation"):
                raise ValueError("repeated group or non-training source")
            used.add(r["group_id"])
        parts.append(rows)
    return parts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("benchmark", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--marketing-csv", nargs=2, type=Path, help="pinned Marketing Instruct and MarkeTeam CSV files")
    args = cli.parse_args()
    result = (
        marketing_inventory(args.marketing_csv, args.benchmark, args.root, args.output)
        if args.marketing_csv
        else inventory(args.cache, args.benchmark, args.root, args.output)
    )
    print(json.dumps(result, indent=2))  # noqa: T201
