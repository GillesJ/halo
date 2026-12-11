"""Screen the official HelpSteer preference training splits for independently ranked writing pairs."""

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

from journal import Journal
from records import file_sha256, read_jsonl, sha256_text, write_json, write_jsonl
from training_data import DISALLOWED, EXCLUDE, GENRES, benchmark_overlap
from training_mage import training_scorer

REVISION = "f6d145777bcbde96137596340fab89793acd1031"
TRAIN_SHA256 = "32b52e1d378f8dab1e4c9ae549da49a5d6fc0875aeafe3f9139e6053beb906bb"
HELPSTEER2_REVISION = "990b2711a36180dd19d9c94b8627844866f8982a"
HELPSTEER2_SHA256 = "a5cd48600fb7a330cf0ccc8f59051e24e8f236907c379f42eff1ba18da55204b"
GENRE_REQUEST = {
    genre: re.compile(
        r"\b(?:write|draft|compose|craft|tell|create|generate|give|produce|imagine|make|prepare|invent|share)\b[^.!?\n]{0,80}?"
        + pattern,
        re.I,
    )
    for genre, pattern in GENRES.items()
}


def human_pair(row, index, *, genre_requests=None):
    turns = row["context"]
    if (row["domain"], row["language"], len(turns)) != ("general", "english", 1) or turns[0]["role"] != "user":
        return None
    prompt = turns[0]["content"].strip()
    requests = GENRE_REQUEST if genre_requests is None else genre_requests
    genre = next((name for name, rx in requests.items() if rx.search(prompt[:450])), None)
    pref = row["overall_preference"]
    if not genre or abs(pref) < 2 or sum(v["score"] * pref > 0 for v in row["individual_preference"]) < 2:
        return None
    a, b = (row["response1"].strip(), row["response2"].strip())
    lo, hi = sorted((len(a.split()), len(b.split())))
    if (
        not 4 <= len(prompt.split()) <= 360
        or lo < 55
        or hi > min(1000, 2 * lo)
        or a == b
        or EXCLUDE.search(prompt)
        or any(DISALLOWED.search(t) for t in (prompt, a, b))
    ):
        return None
    return {
        "id": f"nvidia/HelpSteer3:preference:train:{index}",
        "group_id": sha256_text(prompt),
        "dataset": "nvidia/HelpSteer3",
        "revision": REVISION,
        "license": "CC-BY-4.0",
        "source_split": "train",
        "source_id": index,
        "genre": genre,
        "prompt": prompt,
        "chosen": a if pref < 0 else b,
        "rejected": b if pref < 0 else a,
        "overall_preference": pref,
        "individual_preference": row["individual_preference"],
    }


def helpsteer2_pair(row, index):
    if row["split"] != "train":
        return None
    pair = human_pair(
        {
            "domain": "general",
            "language": "english",
            "context": [{"role": "user", "content": row["prompt"]}],
            "overall_preference": row["preference_strength"],
            "response1": row["response_1"],
            "response2": row["response_2"],
            "individual_preference": [
                {"score": a["strength"], "statement": a["statement"], "elaboration": a["elaboration"]}
                for a in row["three_most_similar_preferences"]
            ],
        },
        index,
    )
    if pair:
        pair.update(
            dataset="nvidia/HelpSteer2", revision=HELPSTEER2_REVISION, id=f"nvidia/HelpSteer2:preference:train:{index}"
        )
    return pair


def training_overlap(benchmark, root, prior_audits=()):
    overlap = benchmark_overlap(benchmark)
    for file in ("sft", "preference", "extra-preference"):
        for r in read_jsonl(root / "data" / f"{file}.jsonl"):
            for k in ("prompt", "human"):
                overlap.check(r[k], insert=True)
    for folder in (root / "full", root / "full/extra"):
        for r in read_jsonl(folder / "draws.jsonl"):
            overlap.check(r["text"], insert=True)
    for prior in prior_audits:
        earlier = json.loads((prior / "audit.json").read_bytes())
        if file_sha256(prior / "source-audit.jsonl") != earlier["audit_sha256"]:
            raise ValueError("previous human-preference audit changed")
        for r in read_jsonl(prior / "source-audit.jsonl"):
            for k in ("prompt", "chosen", "rejected"):
                overlap.check(r[k], insert=True)
    return overlap


def audit(source, benchmark, root, *, supplement=False):
    digest = HELPSTEER2_SHA256 if supplement else TRAIN_SHA256
    if file_sha256(source) != digest:
        raise ValueError("expected the pinned HelpSteer preference archive")
    prior = root / "full/human-preferences"
    out = prior / "helpsteer2" if supplement else prior
    overlap = training_overlap(benchmark, root, [prior] if supplement else [])
    score, protocol = training_scorer(Journal(out / "journal"))
    candidates, eligible, counts = [], [], Counter()
    with gzip.open(source, "rt", encoding="utf-8") as lines:
        for i, line in enumerate(lines):
            raw = json.loads(line)
            if supplement and raw["split"] != "train":
                counts["publisher_validation_skipped"] += 1
                continue
            counts["publisher_train"] += 1
            row = helpsteer2_pair(raw, i) if supplement else human_pair(raw, i)
            if not row:
                continue
            counts["writing_with_votes_and_length"] += 1
            texts = [row[k] for k in ("prompt", "chosen", "rejected")]
            if any(overlap.check(t) for t in texts):
                continue
            for t in texts:
                overlap.check(t, insert=True)
            readings = {side: score(row[side]) for side in ("chosen", "rejected")}
            accepted = (
                all(v["status"] == "ok" for v in readings.values())
                and readings["rejected"]["score"] - readings["chosen"]["score"] >= 1
            )
            record = {**row, "mage": readings}
            candidates.append({**record, "eligible": accepted})
            if accepted:
                eligible.append(record)
    if counts["publisher_train"] != (8677 if supplement else 38459) or (
        supplement and counts["publisher_validation_skipped"] != 448
    ):
        raise ValueError("incomplete preference train split")
    older = root / "full/agreement"
    scored = older / "scored.jsonl"
    if file_sha256(scored) != json.loads((older / "audit.json").read_bytes())["scored_sha256"]:
        raise ValueError("original training-data audit changed")
    old = [] if supplement else [r for r in read_jsonl(scored) if r["eligible"]]
    human_count = len(eligible)
    if supplement:
        scored = prior / "prose-input.jsonl"
        if file_sha256(scored) != json.loads((prior / "audit.json").read_bytes())["inputs_sha256"]:
            raise ValueError("previous human preference inputs changed")
        eligible = read_jsonl(scored) + eligible
    for r in old:
        other = "draft" if r["preferred"] == "human" else "human"
        eligible.append(
            {
                **{
                    k: r[k]
                    for k in (
                        "id",
                        "group_id",
                        "dataset",
                        "revision",
                        "license",
                        "source_id",
                        "source_split",
                        "genre",
                        "prompt",
                    )
                },
                "chosen": r[r["preferred"]],
                "rejected": r[other],
                "chosen_side": r["preferred"],
                "fulfillment": r["fulfillment"],
                "mage": {"chosen": r["mage"][r["preferred"]], "rejected": r["mage"][other]},
            }
        )
    write_jsonl(out / "source-audit.jsonl", candidates)
    write_jsonl(out / "prose-input.jsonl", eligible)
    write_json(
        out / "audit.json",
        {
            "source_sha256": digest,
            "earlier_sha256": file_sha256(scored),
            "counts": dict(counts),
            "unique_writing_groups": len(candidates),
            "human_ranked_eligible": human_count,
            "human_by_genre": dict(Counter(r["genre"] for r in candidates if r["eligible"])),
            "combined_by_genre": dict(Counter(r["genre"] for r in eligible)),
            "protocol": protocol,
            "inputs_sha256": file_sha256(out / "prose-input.jsonl"),
            "audit_sha256": file_sha256(out / "source-audit.jsonl"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "benchmark", "root"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--helpsteer2",
        action="store_true",
        help="extend the existing screen from the publisher's HelpSteer2 train entries",
    )
    args = parser.parse_args()
    audit(args.source, args.benchmark, args.root, supplement=args.helpsteer2)
