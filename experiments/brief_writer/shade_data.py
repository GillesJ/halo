"""Freeze publisher writing groups before observing either grader or detector scores."""

import argparse
import gzip
import json
import re
import sys
import tarfile
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from human_preferences import GENRE_REQUEST, REVISION, TRAIN_SHA256, human_pair
from records import file_sha256, read_jsonl, sha256_text, write_json, write_jsonl
from training_data import benchmark_overlap
from transfer_holdout import ARCHIVE, TAG
from transfer_pairs import PARENT, VAL_SHA

HERE = Path(__file__).parent
PANEL = "eb158835c087b16511061fc3d576d3eb17f3942e2c6a7ae4406be0800385799b"
# Expand genre recognition within the publisher split, keeping all published preference eligibility checks.
EXPANDED = {
    **GENRE_REQUEST,
    "other": re.compile(
        r"\b(write|draft|compose|craft|prepare|create|generate)\b[^.!?\n]{0,80}"
        r"\b(paragraph|note|memo|blurb|abstract|report|op.ed|press statement|announcement|"
        r"introduction|tagline|caption|invitation|eulogy|toast|book description|cover letter|"
        r"haiku|vignette|parable|novella|narrative|tale|debate|opening statement|mission statement|"
        r"letter of recommendation|recipe|obituary|press kit|sermon|overview|proposal|"
        r"covering letter|job description|commercial|manifesto|petition|tutorial|foreword|"
        r"handbook|broadcast|conference abstract|recommendation letter|brochure|travel itinerary)\b",
        re.I,
    ),
}
NARRATIVE = re.compile(
    r"\b(story|stories|scene|fiction|fable|tale|novella|vignette|screenplay|episode|narrative|"
    r"chapter|short film|sitcom|script|fanfic)\b",
    re.I,
)
NONSTORY = re.compile(r"\b(news story|learning story|poem|poems|sonnet|haiku|review|literary critic)\b", re.I)
SHORT = re.compile(
    r"\b(haiku|sonnet|limerick|one.liner|tagline|slogan|one sentence|single sentence|"
    r"(?:brief|short|small) (?:goodbye |welcome )?(note|paragraph|email|letter|message|introduction)|couplet)\b",
    re.I,
)
SOURCE_TASK = re.compile(
    r"\b(summariz\w*|summaris\w*|rewrite|rephrase|transcrib\w*|song lyrics|episode transcript|"
    r"verbatim|continue the (given|above|following) (text|passage)|quote in the book)\b",
    re.I,
)
WORD_TARGET = re.compile(
    r"\b(\d[\d,]*)[ -]*(?:to |[–-] *)(\d[\d,]*)\s*w(?:o)?rds?\b|\b(\d[\d,]*)[ -]*w(?:o)?rds?\b", re.I
)


def verified(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f"source hash mismatch: {path}")
    return path


def row_texts(row):
    return [row[k] for k in ("prompt", "chosen", "rejected")]


def insert_sealed(index, previous):
    # Read the registered source indices inside this check. Only exclusions leave it.
    panel = read_jsonl(verified(previous / "holdout/prompts.jsonl", PANEL))
    archive = verified(previous / "sources/writingPrompts.tar.gz", ARCHIVE)
    with tarfile.open(archive) as source:
        for filename in ("test.wp_source", "test.wp_target"):
            lines = source.extractfile("writingPrompts/" + filename).read().decode().splitlines()
            for item in panel:
                for i in item["source_rows"]:
                    index.check(TAG.sub("", lines[i]).strip(), insert=True)


def classify(prompt, genre):
    target = WORD_TARGET.search(prompt)
    number = int(next(i for i in target.groups() if i).replace(",", "")) if target else None
    short = number < 150 if number is not None else bool(SHORT.search(prompt))
    narrative = genre in ("creative", "other") and bool(NARRATIVE.search(prompt)) and not NONSTORY.search(prompt)
    return narrative, short, number


def protected_index(root, previous):
    index = benchmark_overlap(previous / "data-v3")
    insert_sealed(index, previous)
    parent = root / "paper/published/dpo-pedrotti/full/train.jsonl"
    verified(parent, "7cb48ce35ba086395326580ff9b5ab2fbe550a2b0ea959b9c6e3e8c76e371144")
    for row in read_jsonl(parent):
        for text in [*row_texts(row), row["group_text"]]:
            index.check(text, insert=True)
    with gzip.open(verified(previous / "sources/validation.jsonl.gz", VAL_SHA), "rt") as source:
        for row in map(json.loads, source):
            for text in [*(turn["content"] for turn in row["context"]), row["response1"], row["response2"]]:
                if text.strip():
                    index.check(text, insert=True)
    return index


def select_groups(pool):
    """Allocate qualification first, then matched rounds; never replace a missing slot with another stratum."""
    rows = sorted(pool, key=lambda r: sha256_text("shade-16/17/" + r["group_id"]))
    picked = {}
    used = set()

    def take(count, predicate):
        batch = [r for r in rows if r["group_id"] not in used and predicate(r)][:count]
        used.update(r["group_id"] for r in batch)
        return batch

    stories = take(16, lambda r: r["narrative"] and not r["short_request"])
    other = take(16, lambda r: not r["narrative"] and not r["short_request"])
    picked["qualification"] = [r for pair in zip_longest(stories, other) for r in pair if r is not None]
    if min(len(stories), len(other)) < 16:
        return picked, "qualification_source_quota"
    for first in (1, 3):
        stories = take(32, lambda r: r["narrative"])
        articles = take(16, lambda r: r["genre"] in {"article", "copy"} and not r["narrative"])
        remaining = take(16, lambda r: not r["narrative"])
        if (len(stories), len(articles), len(remaining)) != (32, 16, 16):
            return picked, f"rounds_{first}_{first + 1}_source_quota"
        for parity in (0, 1):
            batch = []
            for group in (stories, articles, remaining):
                # Alternation balances short-form status and requested length across paired rounds.
                group.sort(key=lambda r: (r["short_request"], r["requested_words"] or 0, sha256_text("17/" + r["id"])))
                batch.extend(group[parity::2])
            picked[f"round-{first + parity}"] = sorted(batch, key=lambda r: sha256_text("order-17/" + r["group_id"]))
    return picked, None


def freeze(root, *, review=HERE / "shade-brief-review.json"):
    prev = root / "iteration-15"
    dest = root / "iteration-16"
    schema = json.loads((HERE / "shade-protocol.json").read_bytes())
    verified(root / "full/dpo-pedrotti/checkpoints/checkpoint-875/adapter_model.safetensors", PARENT)
    manifest = json.loads((prev / "splits/manifest.json").read_bytes())
    prior = set()
    for arm in ("random", "ranked"):
        name = f"{arm}/train.jsonl"
        prior.update(
            r["group_id"]
            for r in read_jsonl(verified(prev / "splits" / name, manifest["files"][name]))
            if r["dataset"] == "nvidia/HelpSteer3"
        )
    index = protected_index(root, prev)
    # The iteration-15 screen selected on MAGE; membership orders candidates, its scores never enter this experiment.
    audited = read_jsonl(
        verified(
            root / "full/human-preferences/source-audit.jsonl",
            "7577d3ef0839153ed711070de1bb123ff58b11754dc92ff166cae2247308b5fa",
        )
    )
    screened = {r["group_id"] for r in audited}
    candidates = []
    with gzip.open(verified(prev / "sources/train.jsonl.gz", TRAIN_SHA256), "rt") as source:
        for i, raw in enumerate(map(json.loads, source)):
            row = human_pair(raw, i, genre_requests=EXPANDED)
            if row:
                candidates.append(row)
    decisions = {} if review is None else json.loads(Path(review).read_bytes())
    accepted, exclusions = [], []
    for r in sorted(candidates, key=lambda r: (r["group_id"] not in screened, r["source_id"])):
        prompt = r["prompt"]
        decision = decisions.get(r["group_id"], {})
        narrative, short, target = classify(prompt, r["genre"])
        reason = decision.get("exclude")
        if not reason and SOURCE_TASK.search(prompt):
            reason = "requires_source_transformation_or_quotation"
        if not reason and any(index.check(t) for t in row_texts(r)):
            reason = "protected_or_duplicate"
        if reason:
            exclusions.append({"id": r["id"], "group_id": r["group_id"], "reason": reason})
            continue
        r.update(
            genre=decision.get("genre", r["genre"]),
            narrative=decision.get("narrative", narrative),
            short_request=decision.get("short", short),
            requested_words=target,
            seen_prior_pilot=r["group_id"] in prior,
        )
        accepted.append(r)
        for t in row_texts(r):
            index.check(t, insert=True)
    parts, failure = select_groups(accepted)
    dest.mkdir(parents=True, exist_ok=True)
    write_jsonl(dest / "inventory.jsonl", accepted)
    write_jsonl(dest / "exclusions.jsonl", exclusions)
    hashes = {}
    for name, rows in parts.items():
        path = dest / "splits" / (name + ".jsonl")
        write_jsonl(path, rows)
        hashes[name] = file_sha256(path)
    name = "random/validation.jsonl"
    val_file = verified(prev / "splits" / name, manifest["files"][name])
    validation = [r for r in read_jsonl(val_file) if r["dataset"] == "nvidia/HelpSteer3"]
    if len(validation) != 19 or any(r["source_split"] != "validation" for r in validation):
        raise ValueError("unexpected common validation groups")
    write_jsonl(dest / "splits/validation.jsonl", validation)
    hashes["validation"] = file_sha256(dest / "splits/validation.jsonl")
    result = {
        "protocol_sha256": file_sha256(HERE / "shade-protocol.json"),
        "source_revision": REVISION,
        "official_train_sha256": TRAIN_SHA256,
        "official_validation_sha256": VAL_SHA,
        "holdout_sha256": PANEL,
        "parent_sha256": schema["parent_adapter_sha256"],
        "review_sha256": file_sha256(review) if review else None,
        "source_candidates": len(candidates),
        "unique_candidates": len({r["group_id"] for r in candidates}),
        "accepted": len(accepted),
        "narratives": sum(r["narrative"] for r in accepted),
        "exclusions": dict(Counter(r["reason"] for r in exclusions)),
        "counts": {k: len(v) for k, v in parts.items()},
        "hashes": hashes,
        "quota_failure": failure,
    }
    write_json(dest / "splits/manifest.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--review", type=Path, default=HERE / "shade-brief-review.json")
    args = cli.parse_args()
    sys.stdout.write(json.dumps(freeze(args.root, review=args.review), indent=2) + "\n")
