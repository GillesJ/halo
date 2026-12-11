"""Measure agreement between strict brief-fulfillment preferences and MAGE on the saved training draws."""

import argparse
import json
from collections import Counter
from pathlib import Path

from journal import Journal
from preference_draws import EXTRA_SHA256, eligible_draws
from records import file_sha256, json_digest, read_jsonl, write_json, write_jsonl
from training_mage import training_scorer


def agreement(rating, human, draft, score):
    a, b = rating["human"], rating["draft"]
    if not a or not b or a["score"] == b["score"] or max(a["score"], b["score"]) < 8:
        return None
    preferred = "human" if a["score"] > b["score"] else "draft"
    readings = {"human": score(human), "draft": score(draft)}
    lower = "draft" if preferred == "human" else "human"
    eligible = all(v["status"] == "ok" for v in readings.values())
    return {
        "preferred": preferred,
        "mage": readings,
        "eligible": eligible and readings[lower]["score"] - readings[preferred]["score"] >= 1,
    }


def audit(root):
    parent = root / "full"
    out = parent / "agreement"
    scores, protocol = training_scorer(Journal(out / "journal"))
    manifest = json.loads((root / "data/manifest.json").read_bytes())
    policy = json_digest(json.loads((parent / "sft/packed-manifest.json").read_bytes())["files"])
    inputs, counts, collected, groups, hashes = [], Counter(), [], set(), {}
    for source, folder, digest in (
        ("preference", parent, manifest["digests"]["preference"]),
        ("extra-preference", parent / "extra", EXTRA_SHA256),
    ):
        data = root / "data" / f"{source}.jsonl"
        if file_sha256(data) != digest:
            raise ValueError("training brief hash mismatch")
        for path in (data, folder / "draws.jsonl", folder / "ratings.jsonl"):
            hashes[str(path.relative_to(root))] = file_sha256(path)
        rows = read_jsonl(data)
        if any(r["split"] != "preference" or r["group_id"] in groups for r in rows):
            raise ValueError("unexpected training group")
        groups.update(r["group_id"] for r in rows)
        paired = eligible_draws(rows, read_jsonl(folder / "draws.jsonl"), policy)
        for (row, draw), rating in zip(paired, read_jsonl(folder / "ratings.jsonl"), strict=True):
            if row["id"] != rating["id"]:
                raise ValueError("training rating and brief differ")
            inputs.append(row["id"])
            result = agreement(rating, row["human"], draw["text"], scores)
            if result:
                collected.append({**row, "draft": draw["text"], "fulfillment": rating, **result})
                if result["eligible"]:
                    counts[row["genre"]] += 1
    if len(groups) != 608 or len(set(inputs)) != len(inputs) or len(inputs) != 438:
        raise ValueError("unexpected source or rated assignment count")
    path = out / "scored.jsonl"
    write_jsonl(path, collected)
    write_json(
        out / "audit.json",
        {
            "inputs": hashes,
            "strict_pairs": len(collected),
            "agree_by_genre": dict(counts),
            "protocol": protocol,
            "scored_sha256": file_sha256(path),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing data/ and full/ from the first experiment")
    audit(parser.parse_args().root)
