"""Freeze matched, published HelpSteer3 writing preferences for the detector-transfer arms."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import quantiles

from human_preferences import REVISION, TRAIN_SHA256, human_pair
from ifeval import assignments
from records import file_sha256, read_jsonl, sha256_text, write_json, write_jsonl
from training_data import benchmark_overlap

VAL_SHA = "cd0d8b6efd7869a44c1b5ff91701232062555829b3c838abfd770d7dab6c7861"
PARENT = "60f7833a6556556cddea020df4bd3c5f4939bd5a5fd7f9c44fd11b368ade248f"


def choose(rows, count):
    if len(rows) < count:
        raise ValueError(f"{len(rows)} distinct groups for {count} places")
    lengths = [len(r["rejected"].split()) for r in rows]
    cuts = quantiles(lengths, n=4, method="inclusive")
    buckets = defaultdict(list)
    for r, length in zip(rows, lengths, strict=True):
        ratio = len(r["chosen"].split()) / length
        buckets[sum(length > c for c in cuts), int(ratio >= 0.8) + int(ratio > 1.25)].append(r)
    quota = {k: len(v) * count // len(rows) for k, v in buckets.items()}
    for k in sorted(buckets, key=lambda k: (-(len(buckets[k]) * count % len(rows)), k))[: count - sum(quota.values())]:
        quota[k] += 1
    random, ranked = [], []
    for k, members in sorted(buckets.items()):
        members = sorted(members, key=lambda r: sha256_text("random-17/" + r["group_id"]))
        random.extend(members[: quota[k]])
        ranked.extend(sorted(members, key=lambda r: (-r["mage_gap"], r["group_id"]))[: quota[k]])
    return {"random": random, "ranked": ranked}


def freeze(root):
    out = root / "iteration-15"
    write_jsonl(out / "data-v3/ifeval-full.jsonl", assignments(root / "ifeval-cache", local_files_only=True))
    protected = benchmark_overlap(out / "data-v3")
    old = root / "full/human-preferences"
    if file_sha256(old / "source-audit.jsonl") != "7577d3ef0839153ed711070de1bb123ff58b11754dc92ff166cae2247308b5fa":
        raise ValueError("unrecognized historical full-text MAGE audit")
    cached = {r["id"]: r for r in read_jsonl(old / "source-audit.jsonl")}
    pool, validation = [], []
    # Exclude every official validation prompt from training, including prompts filtered out below.
    for split, expected in (("validation", VAL_SHA), ("train", TRAIN_SHA256)):
        src = out / "sources" / f"{split}.jsonl.gz"
        if file_sha256(src) != expected:
            raise ValueError(f"{split} archive checksum mismatch")
        with gzip.open(src, "rt") as stream:
            for i, raw in enumerate(map(json.loads, stream)):
                row = human_pair(raw, i)
                if row is None:
                    if split == "validation" and raw["context"]:
                        protected.check(raw["context"][0]["content"], insert=True)
                    continue
                texts = [row[k] for k in ("prompt", "chosen", "rejected")]
                if any(protected.check(t) for t in texts):
                    continue
                if split == "validation":
                    row.update(source_split=split, id=row["id"].replace(":train:", ":validation:"))
                    validation.append(row)
                else:
                    measured = cached.get(row["id"])
                    if measured is None:
                        continue
                    if any(measured[k] != v for k, v in row.items()):
                        raise ValueError("cached observation differs from the released preference")
                    scores = measured["mage"]
                    if any(v["status"] != "ok" for v in scores.values()):
                        continue
                    row["mage_gap"] = scores["rejected"]["score"] - scores["chosen"]["score"]
                    pool.append(row)
                for t in texts:
                    protected.check(t, insert=True)
    if not validation:
        raise ValueError("empty publisher validation panel")
    replay_path = root / "paper/published/dpo-pedrotti/full/train.jsonl"
    if file_sha256(replay_path) != "7cb48ce35ba086395326580ff9b5ab2fbe550a2b0ea959b9c6e3e8c76e371144":
        raise ValueError("replay must be the verified parent training file")
    replay = []
    for r in sorted(read_jsonl(replay_path), key=lambda r: sha256_text("replay-17/" + r["group_id"])):
        if any(protected.check(r[k]) for k in ("prompt", "chosen", "rejected")):
            continue
        replay.append(r)
        if len(replay) == 128:
            break
    if len(replay) != 128:
        raise ValueError("insufficient replay")
    arms = choose(pool, 128)
    manifest = {
        "parent": PARENT,
        "revision": REVISION,
        "pool": len(pool),
        "validation": len(validation),
        "common_experimental_groups": len({r["id"] for r in arms["random"]} & {r["id"] for r in arms["ranked"]}),
        "selection": "MAGE-only",
        "files": {},
    }
    for arm, members in arms.items():
        dest = out / "splits" / arm
        for split, data in (
            ("train", sorted(members + replay, key=lambda r: sha256_text("order-17/" + r["id"]))),
            ("validation", validation),
        ):
            path = dest / f"{split}.jsonl"
            write_jsonl(path, data)
            manifest["files"][f"{arm}/{split}.jsonl"] = file_sha256(path)
    write_json(out / "splits/manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(freeze(cli.parse_args().root))  # noqa: T201
