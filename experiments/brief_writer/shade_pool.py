"""Freeze the online runs' training briefs and held-out validation briefs before any writer samples them.

Stories come from WritingPrompts' official train split, worded as the sealed final panel's briefs; other writing from
RAID's train prompts; plan 19a adds long-form marketing copy briefs. All are screened against every benchmark, the
sealed panel and earlier training text, and training briefs are grouped at one prompt length so a generation batch
needs no padding.
"""

import argparse
import csv
import json
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from generate import render_prompt
from prepare import RAID_SHA256
from records import file_sha256, read_jsonl, sha256_text, write_json, write_jsonl
from shade_data import protected_index, verified
from transfer_holdout import ARCHIVE, TAG, words
from transformers import PreTrainedTokenizerFast

STORY_BRIEF = "Write an original short story from this premise.\n\n"
RAID_DOMAINS = ("news", "wiki", "books", "reviews")
RAID_CONFIGURATION = {"model": "llama-chat", "decoding": "greedy", "repetition_penalty": "no", "attack": "none"}
VALIDATION_PER_SOURCE = 16
TRAIN_PAIRS_PER_SOURCE = 256
PREMISE_WORDS = (8, 120)
ORDER = "shade-18/"
# Plan 19a's copy slice: plan 13's screened marketing copy prompts, kept where they ask for prose of a length GPTTrace
# can read, and refused where they ask for tables, lists, plans, short forms or fewer than 250 words.
COPY_INVENTORY_SHA256 = "2a668815dbb9cc9b51a1219a12b3a2bce21eb74b318a5b38a99e4e1b23b6da09"
COPY_PROSE = re.compile(
    r"\b(emails?|newsletters?|product descriptions?|blog posts?|blog|landing pages?|press releases?|articles?"
    r"|web ?pages?|website copy|about (us|page)|sales letters?|brochures?|case stud(y|ies)|stor(y|ies))\b",
    re.IGNORECASE,
)
COPY_REFUSED = re.compile(
    r"\b(tables?|checklists?|step-by-step|strateg(y|ies)|outlines?|brainstorm|ideas|taglines?|slogans?|headlines?"
    r"|tweets?|hashtags?|a/b|variants?|calendar|plans?|bullet|lists?|concise|short|sentences?|subject lines?|sms"
    r"|captions?|scripts?|segment|set up|setup|metrics|kpis?|analy[sz]e|analysis|guide|tips|framework|template)\b",
    re.IGNORECASE,
)
COPY_WORD_LIMIT = re.compile(
    r"(?:under|below|less than|max(?:imum)?(?: of)?|no more than|up to|within)\s+(\d+)\s+words|(\d+)[- ]words?",
    re.IGNORECASE,
)
COPY_MIN_WORD_LIMIT = 250
CAPPED_ORDER = "shade-19a/"
# Held out of plan 19a's training, in this order of the copy stream: validation, the reward calibration, and the
# copy panel the final reports beside the sealed premises.
COPY_HELD_OUT = {"validation": 16, "calibration": 16, "copy-panel": 100}
CALIBRATION_PER_SOURCE = 16
CAPPED_BATCHES = 66
# Thirty percent of the generation batches are RAID briefs; the copy briefs' batches are topped up with stories of
# their prompt length, and the rest are stories.
CAPPED_RAID_BATCHES = 20
BRIEFS_PER_BATCH = 8
# At most half of a copy batch is copy, so stories, the sealed panel's register, stay near 40% of training briefs.
COPY_PER_BATCH = 4
# Screened stories read ahead to top up the copy briefs' batches; a copy length none of them shares is dropped.
STORY_RESERVE = 6000


def story_candidates(archive):
    """One brief per unique [WP] premise of the official train split, in the frozen order."""
    verified(archive, ARCHIVE)
    with tarfile.open(archive) as source:
        lines = source.extractfile("writingPrompts/train.wp_source").read().decode().splitlines()
    first = {}
    for i, line in enumerate(lines):
        tag = line.lstrip()[:6].replace(" ", "").upper()
        premise = TAG.sub("", line).strip()
        if not tag.startswith("[WP]") or "http" in premise.lower():
            continue
        if not PREMISE_WORDS[0] <= len(premise.split()) <= PREMISE_WORDS[1]:
            continue
        group = sha256_text(" ".join(words(line)))
        first.setdefault(group, (i, premise))
    for group in sorted(first, key=lambda g: sha256_text(ORDER + g)):
        i, premise = first[group]
        yield {
            "id": "writingprompts-train:" + group,
            "group_id": "writingprompts-train:" + group,
            "dataset": "writingprompts",
            "revision": ARCHIVE,
            "source_id": str(i),
            "source_split": "train",
            "domain": "story",
            "premise": premise,
            "prompt": STORY_BRIEF + premise,
        }


def raid_candidates(path):
    """One brief per RAID source document of the long-form domains, in the frozen order."""
    verified(path, RAID_SHA256)
    csv.field_size_limit(sys.maxsize)
    found = {}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["domain"] in RAID_DOMAINS and all(row[k] == v for k, v in RAID_CONFIGURATION.items()):
                found.setdefault(row["source_id"], row)
    for source_id in sorted(found, key=lambda s: sha256_text(ORDER + s)):
        row = found[source_id]
        yield {
            "id": "raid:" + source_id,
            "group_id": "raid:" + source_id,
            "dataset": "raid",
            "revision": f"sha256:{RAID_SHA256}",
            "source_id": source_id,
            "source_row_id": row["id"],
            "source_split": "train",
            "domain": row["domain"],
            "prompt": row["prompt"],
        }


def long_form_copy(prompt):
    """Whether a copy prompt asks for prose GPTTrace can read: a long-form genre, no refused form, no word limit
    under ``COPY_MIN_WORD_LIMIT``."""
    if not COPY_PROSE.search(prompt) or COPY_REFUSED.search(prompt):
        return False
    return all(int(m.group(1) or m.group(2)) >= COPY_MIN_WORD_LIMIT for m in COPY_WORD_LIMIT.finditer(prompt))


def copy_candidates(path):
    """One brief per long-form copy prompt of plan 13's marketing inventory, in plan 19a's frozen order."""
    verified(path, COPY_INVENTORY_SHA256)
    rows = [r for r in read_jsonl(path) if long_form_copy(r["prompt"])]
    for row in sorted(rows, key=lambda r: sha256_text(CAPPED_ORDER + r["group_id"])):
        yield {
            "id": "copy:" + row["group_id"],
            "group_id": "copy:" + row["group_id"],
            "dataset": row["dataset"],
            "revision": row["revision"],
            "license": row["license"],
            "source_id": str(row["source_id"]),
            "source_split": row["source_split"],
            "domain": "copy",
            "prompt": row["prompt"],
        }


def kind_of(row):
    """The register a brief's reward statistics are kept for: ``story``, ``raid`` or ``copy``."""
    return {"writingprompts": "story", "raid": "raid"}.get(row["dataset"], "copy")


def screened(candidates, index, exclusions):
    """Candidates clear of every protected text and of each other; each accepted brief joins the index."""
    for row in candidates:
        texts = [row["prompt"], *([row["premise"]] if "premise" in row else [])]
        if any(index.check(t) for t in texts):
            exclusions[row["dataset"]] += 1
            continue
        for t in texts:
            index.check(t, insert=True)
        yield row


def balanced(rows, count, key):
    """The first ``count`` rows taking an equal share of each ``key`` value, in input order."""
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    share, values = divmod(count, len(groups))
    if values or any(len(v) < share for v in groups.values()):
        raise ValueError("not enough rows for an equal share of every value")
    chosen = {id(r) for v in groups.values() for r in v[:share]}
    return [r for r in rows if id(r) in chosen]


def length_pairs(rows, count):
    """The first ``count`` pairs of consecutive-arriving rows that share ``prompt_tokens``."""
    waiting, pairs = {}, []
    for row in rows:
        mate = waiting.pop(row["prompt_tokens"], None)
        if mate is None:
            waiting[row["prompt_tokens"]] = row
            continue
        pairs.append((mate, row))
        if len(pairs) == count:
            return pairs
    raise ValueError(f"only {len(pairs)} of {count} equal-length pairs")


def take(stream, count, tokenizer):
    out = []
    for row in stream:
        out.append({**row, "prompt_tokens": len(render_prompt(tokenizer, row, return_dict=False))})
        if len(out) == count:
            return out
    raise ValueError(f"only {len(out)} of {count} candidates")


def measured(stream, tokenizer):
    for row in stream:
        yield {**row, "kind": kind_of(row), "prompt_tokens": len(render_prompt(tokenizer, row, return_dict=False))}


def anchored_batches(anchors, spare, chunk_size, size=BRIEFS_PER_BATCH):
    """Batches of ``size`` briefs of one prompt length: each anchor length's anchors in chunks of ``chunk_size``, topped up
    in arrival order from the ``spare`` fillers of that length, which lose the rows used. A chunk the fillers of its
    length cannot complete is dropped."""
    by_length = defaultdict(list)
    for row in anchors:
        by_length[row["prompt_tokens"]].append(row)
    batches = []
    for length, rows in by_length.items():
        for start in range(0, len(rows), chunk_size):
            chunk = rows[start : start + chunk_size]
            need = size - len(chunk)
            if len(spare[length]) >= need:
                batches.append(chunk + spare[length][:need])
                del spare[length][:need]
    return batches


def bucketed_batches(stream, count, spare=None, size=BRIEFS_PER_BATCH):
    """The first ``count`` batches of ``size`` briefs completed at one prompt length, in arrival order, starting from
    the ``spare`` rows already read."""
    waiting = defaultdict(list, {k: list(v) for k, v in (spare or {}).items()})
    batches = []
    for length in list(waiting):
        while len(waiting[length]) >= size and len(batches) < count:
            batches.append(waiting[length][:size])
            del waiting[length][:size]
    for row in stream:
        if len(batches) == count:
            break
        group = waiting[row["prompt_tokens"]]
        group.append(row)
        if len(group) == size:
            batches.append(waiting.pop(row["prompt_tokens"]))
    if len(batches) < count:
        raise ValueError(f"only {len(batches)} of {count} equal-length batches")
    return batches


def interleaved(*kinds):
    """Batches of several sources spread evenly: each batch sorted by its position's fraction of its own source."""
    order = [((i + 0.5) / len(batches), k, i) for k, batches in enumerate(kinds) for i in range(len(batches))]
    return [kinds[k][i] for _, k, i in sorted(order)]


def freeze_capped(root, tokenizer_dir):
    """Write plan 19a's pool under ``root``/iteration-19a/pool and return its manifest.

    Validation keeps plan 18's 32 briefs and adds 16 copy briefs; 16 briefs per source calibrate the reward on the
    parent; 100 copy briefs are held for the final's copy panel. Training is ``CAPPED_BATCHES`` generation batches."""
    previous = root / "iteration-15"
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)
    index = protected_index(root, previous)
    for path in sorted((root / "iteration-16/splits").glob("*.jsonl")):
        for row in read_jsonl(path):
            index.check(row.get("prompt") or row["text"], insert=True)
    earlier = root / "iteration-18/pool/validation.jsonl"
    verified(earlier, "209516dcc5352dd209d288f9c3feebd61a716576291b21b97b29dfd1f95bff4f")
    validation = [{**r, "kind": kind_of(r)} for r in read_jsonl(earlier)]
    for row in validation:
        for text in (row["prompt"], *([row["premise"]] if "premise" in row else [])):
            index.check(text, insert=True)
    exclusions = Counter()
    stories = measured(
        screened(story_candidates(previous / "sources/writingPrompts.tar.gz"), index, exclusions), tokenizer
    )
    raid = measured(
        screened(raid_candidates(root / "iteration-16/assets/protected/raid-clean.csv"), index, exclusions), tokenizer
    )
    copy = measured(
        screened(copy_candidates(root / "paper/marketing/copy/inventory.jsonl"), index, exclusions), tokenizer
    )
    held = {name: [next(copy) for _ in range(count)] for name, count in COPY_HELD_OUT.items()}
    validation += held["validation"]
    calibration = [next(stories) for _ in range(CALIBRATION_PER_SOURCE)]
    calibration += [next(raid) for _ in range(CALIBRATION_PER_SOURCE)] + held["calibration"]
    spare = defaultdict(list)
    for _ in range(STORY_RESERVE):
        row = next(stories)
        spare[row["prompt_tokens"]].append(row)
    copy_batches = anchored_batches(copy, spare, COPY_PER_BATCH)[: CAPPED_BATCHES - CAPPED_RAID_BATCHES]
    raid_batches = bucketed_batches(raid, CAPPED_RAID_BATCHES)
    story_batches = bucketed_batches(stories, CAPPED_BATCHES - CAPPED_RAID_BATCHES - len(copy_batches), spare)
    train = [
        {**row, "batch": b, "split": "train"}
        for b, batch in enumerate(interleaved(copy_batches, raid_batches, story_batches))
        for row in batch
    ]
    validation = [{**r, "split": "validation"} for r in validation]
    calibration = [{**r, "split": "calibration"} for r in calibration]
    panel = [{**r, "split": "copy-panel"} for r in held["copy-panel"]]
    dest = root / "iteration-19a/pool"
    files = {"train": train, "validation": validation, "calibration": calibration, "copy-panel": panel}
    for name, rows in files.items():
        write_jsonl(dest / f"{name}.jsonl", rows)
    manifest = {
        "writingprompts_archive_sha256": ARCHIVE,
        "raid_sha256": RAID_SHA256,
        "copy_inventory_sha256": COPY_INVENTORY_SHA256,
        "tokenizer_template_sha256": sha256_text(tokenizer.get_chat_template()),
        "story_brief": STORY_BRIEF,
        **{f"{name}_sha256": file_sha256(dest / f"{name}.jsonl") for name in files},
        **{f"{name}_briefs": len(rows) for name, rows in files.items()},
        **{f"{name}_kinds": dict(Counter(r["kind"] for r in rows)) for name, rows in files.items()},
        "train_batches": {"copy_anchored": len(copy_batches), "raid": len(raid_batches), "story": len(story_batches)},
        "protected_or_duplicate_exclusions": dict(exclusions),
        **{f"{name}_ids_sha256": sha256_text(json.dumps([r["id"] for r in rows])) for name, rows in files.items()},
    }
    write_json(dest / "manifest.json", manifest)
    return manifest


def freeze(root, tokenizer_dir):
    """Write the pool under ``root``/iteration-18/pool and return its manifest."""
    previous = root / "iteration-15"
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)
    index = protected_index(root, previous)
    for path in sorted((root / "iteration-16/splits").glob("*.jsonl")):
        for row in read_jsonl(path):
            index.check(row.get("prompt") or row["text"], insert=True)
    exclusions = Counter()
    sources = {
        "story": screened(story_candidates(previous / "sources/writingPrompts.tar.gz"), index, exclusions),
        "raid": screened(raid_candidates(root / "iteration-16/assets/protected/raid-clean.csv"), index, exclusions),
    }
    # Validation first: the training pairs come after it in each source's order, so no brief serves both.
    validation, pairs = [], {}
    stories = take(sources["story"], VALIDATION_PER_SOURCE, tokenizer)
    raid_head = take(sources["raid"], 4 * VALIDATION_PER_SOURCE, tokenizer)
    validation = stories + balanced(raid_head, VALIDATION_PER_SOURCE, key=lambda r: r["domain"])
    used = {r["group_id"] for r in validation}
    spare_raid = (r for r in raid_head if r["group_id"] not in used)
    pairs["story"] = length_pairs(
        ({**r, "prompt_tokens": len(render_prompt(tokenizer, r, return_dict=False))} for r in sources["story"]),
        TRAIN_PAIRS_PER_SOURCE,
    )

    def raid_stream():
        yield from spare_raid
        for r in sources["raid"]:
            yield {**r, "prompt_tokens": len(render_prompt(tokenizer, r, return_dict=False))}

    pairs["raid"] = length_pairs(raid_stream(), TRAIN_PAIRS_PER_SOURCE)
    train = []
    for k in range(TRAIN_PAIRS_PER_SOURCE):
        for source in ("story", "raid"):
            for row in pairs[source][k]:
                train.append({**row, "pair": len(train) // 2, "split": "train"})
    validation = [{**r, "split": "validation"} for r in validation]
    dest = root / "iteration-18/pool"
    write_jsonl(dest / "train.jsonl", train)
    write_jsonl(dest / "validation.jsonl", validation)
    manifest = {
        "writingprompts_archive_sha256": ARCHIVE,
        "raid_sha256": RAID_SHA256,
        "tokenizer_template_sha256": sha256_text(tokenizer.get_chat_template()),
        "story_brief": STORY_BRIEF,
        "raid_domains": list(RAID_DOMAINS),
        "premise_words": list(PREMISE_WORDS),
        "train_sha256": file_sha256(dest / "train.jsonl"),
        "validation_sha256": file_sha256(dest / "validation.jsonl"),
        "train_briefs": len(train),
        "validation_briefs": len(validation),
        "train_domains": dict(Counter(r["domain"] for r in train)),
        "validation_domains": dict(Counter(r["domain"] for r in validation)),
        "protected_or_duplicate_exclusions": dict(exclusions),
        "train_ids_sha256": sha256_text(json.dumps([r["id"] for r in train])),
        "validation_ids_sha256": sha256_text(json.dumps([r["id"] for r in validation])),
    }
    write_json(dest / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="the private artifact root, out/inkling-writing-v1")
    cli.add_argument("--tokenizer", type=Path, required=True, help="Mini's tokenizer folder")
    cli.add_argument("--plan", choices=("18", "19a"), default="18")
    args = cli.parse_args()
    build = freeze_capped if args.plan == "19a" else freeze
    sys.stdout.write(json.dumps(build(args.root, args.tokenizer), indent=2) + "\n")
