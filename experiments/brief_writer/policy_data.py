"""Freeze fresh writing briefs and screen paired vanilla outputs before editorial grading."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from human_preferences import GENRE_REQUEST, REVISION, TRAIN_SHA256, training_overlap
from journal import Journal
from records import file_sha256, read_jsonl, sha256_text, write_json, write_jsonl
from training_data import DISALLOWED, EXCLUDE
from training_mage import training_scorer
from writer_release import REVISION as WRITER


def protected(root, benchmark):
    p = root / "full/human-preferences"
    return training_overlap(benchmark, root, (p, p / "helpsteer2", p / "ordinal"))


def prepare(source, benchmark, root):
    if file_sha256(source) != TRAIN_SHA256:
        raise ValueError("use the pinned HelpSteer3 train file")
    overlap = protected(root, benchmark)
    buckets = defaultdict(list)
    with gzip.open(source, "rt", encoding="utf-8") as lines:
        for i, line in enumerate(lines):
            item = json.loads(line)
            turns = item["context"]
            if (item["domain"], item["language"], len(turns)) != ("general", "english", 1) or turns[0][
                "role"
            ] != "user":
                continue
            prompt = turns[0]["content"].strip()
            genre = next((name for name, rx in GENRE_REQUEST.items() if rx.search(prompt[:450])), None)
            if not genre or not 4 <= len(prompt.split()) <= 360 or DISALLOWED.search(prompt) or EXCLUDE.search(prompt):
                continue
            group = sha256_text(prompt)
            buckets[genre].append(
                {
                    "id": f"nvidia/HelpSteer3:prompt:train:{i}",
                    "source_id": i,
                    "source_split": "train",
                    "dataset": "nvidia/HelpSteer3",
                    "license": "CC-BY-4.0",
                    "revision": REVISION,
                    "genre": genre,
                    "group_id": group,
                    "prompt": prompt,
                }
            )
    selected = []

    def available(rows):
        for r in sorted(rows, key=lambda x: sha256_text("17/" + x["group_id"])):
            if not overlap.check(r["prompt"]):
                overlap.check(r["prompt"], insert=True)
                yield r

    for group in zip_longest(*(available(buckets[g]) for g in GENRE_REQUEST)):
        selected.extend(r for r in group if r is not None)
        if len(selected) >= 256:
            break
    selected = selected[:256]
    if not selected:
        raise ValueError("no independent writing prompts")
    out = root / "full/policy-draws"
    write_jsonl(out / "assignments.jsonl", selected)
    write_json(
        out / "source.json",
        {
            "source_sha256": TRAIN_SHA256,
            "count": len(selected),
            "genres": dict(Counter(r["genre"] for r in selected)),
            "assignments_sha256": file_sha256(out / "assignments.jsonl"),
        },
    )


def label(draw, overlap, score):
    a, b = draw["answers"]
    if [a["seed"], b["seed"]] != [17, 29] or draw["writer_revision"] != WRITER:
        raise ValueError("different writer or seeds in paired training draws")
    texts = [a["text"].strip(), b["text"].strip()]
    lo, hi = sorted(len(t.split()) for t in texts)
    if not (a["status"] == b["status"] == "ok" and 55 <= lo <= hi <= min(1000, 2 * lo)):
        return None
    if texts[0] == texts[1] or any(DISALLOWED.search(t) or overlap.check(t) for t in texts):
        return None
    overlap.check(texts[0], insert=True)
    if overlap.check(texts[1]):
        return None
    overlap.check(texts[1], insert=True)
    readings = [score(t) for t in texts]
    if any(v["status"] != "ok" for v in readings):
        return {"eligible": False, "readings": readings}
    winner = int(readings[1]["score"] < readings[0]["score"])
    loser = 1 - winner
    return {
        "eligible": readings[loser]["score"] - readings[winner]["score"] >= 1,
        "readings": readings,
        "chosen": texts[winner],
        "rejected": texts[loser],
        "chosen_seed": (17, 29)[winner],
        "mage": {"chosen": readings[winner], "rejected": readings[loser]},
    }


def screen(benchmark, root):
    from generate import assignment_seed  # noqa: PLC0415 -- verify the writer's native per-brief seeds

    folder = root / "full/policy-draws"
    homes = root / "full/human-preferences"
    out = homes / "derived"
    source = json.loads((folder / "source.json").read_bytes())
    receipt = json.loads((folder / "draws-receipt.json").read_bytes())
    if (
        source["assignments_sha256"] != file_sha256(folder / "assignments.jsonl")
        or source["assignments_sha256"] != receipt["assignments_sha256"]
        or receipt["draws_sha256"] != file_sha256(folder / "draws.jsonl")
    ):
        raise ValueError("training draws differ from frozen assignments or their receipt")
    overlap = protected(root, benchmark)
    rows = read_jsonl(folder / "assignments.jsonl")
    if len(rows) != source["count"] or len(rows) != receipt["count"]:
        raise ValueError("the number of vanilla pairs differs from the frozen source")
    for r in rows:
        if overlap.check(r["prompt"]):
            raise ValueError("training prompt overlaps its exclusions")
        overlap.check(r["prompt"], insert=True)
    prev = homes / "helpsteer2/prose-input.jsonl"
    ordinal = homes / "ordinal/prose-input.jsonl"
    audit = json.loads((homes / "ordinal/audit.json").read_bytes())
    if file_sha256(prev) != audit["earlier_sha256"] or file_sha256(ordinal) != audit["inputs_sha256"]:
        raise ValueError("earlier writing inputs changed")
    earlier = read_jsonl(prev)
    combined = read_jsonl(ordinal)
    if earlier != combined[: len(earlier)]:
        raise ValueError("ordinal intake changed prior grades")
    combined = earlier + [dict(r, require_fulfillment=True) for r in combined[len(earlier) :]]
    score, protocol = training_scorer(Journal(out / "journal"))
    records = []
    for r, d in zip(rows, read_jsonl(folder / "draws.jsonl"), strict=True):
        if r["id"] != d["id"] or sha256_text(r["prompt"]) != d["prompt_sha256"]:
            raise ValueError("unmatched vanilla training pair")
        if any(
            a["text_sha256"] != sha256_text(a["text"]) or a["item_seed"] != assignment_seed(a["seed"], r["id"])
            for a in d["answers"]
        ):
            raise ValueError("the saved draft text or its sampling seed changed")
        decision = label(d, overlap, score)
        if decision:
            record = {**r, **decision, "writer_revision": WRITER, "require_fulfillment": True}
            records.append(record)
            if decision["eligible"]:
                combined.append(record)
    write_jsonl(out / "source-audit.jsonl", records)
    write_jsonl(out / "prose-input.jsonl", combined)
    write_json(
        out / "audit.json",
        {
            "source_sha256": receipt["draws_sha256"],
            "earlier_sha256": file_sha256(prev),
            "combined_by_genre": dict(Counter(r["genre"] for r in combined)),
            "assigned": len(rows),
            "scoreable": len(records),
            "eligible_by_genre": dict(Counter(r["genre"] for r in records if r["eligible"])),
            "inputs_sha256": file_sha256(out / "prose-input.jsonl"),
            "audit_sha256": file_sha256(out / "source-audit.jsonl"),
            "protocol": protocol,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["prepare", "screen"])
    cli.add_argument("benchmark", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("--source", type=Path)
    args = cli.parse_args()
    if args.stage == "prepare":
        if not args.source:
            cli.error("prepare needs --source")
        prepare(args.source, args.benchmark, args.root)
    else:
        screen(args.benchmark, args.root)
