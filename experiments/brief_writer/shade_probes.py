"""Reserve and check the two catastrophic-forgetting probe panels, and detect repetition collapse in a completion."""

import argparse
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

from human_preferences import REVISION, TRAIN_SHA256
from records import file_sha256, read_jsonl, sha256_text, write_json, write_jsonl
from shade_data import EXPANDED, NARRATIVE, NONSTORY, SHORT, SOURCE_TASK, protected_index, row_texts, verified
from training_data import DISALLOWED, EXCLUDE

HERE = Path(__file__).parent
SPLIT_FILES = ("qualification", "round-1", "round-2", "round-3", "round-4", "validation", "human-controls")
CUE = re.compile(
    r"\b(\d[\d,]*\s*(?:-|to)?\s*\d*\s*(?:words?|paragraphs?|sentences?|lines?|bullet|points?|items?|stanzas?)|"
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:paragraphs?|sentences?|bullet|points?|lines?|stanzas?)|"
    r"bullet(?:ed)? (?:points?|list)|numbered list|haiku|limerick|acrostic|title)\b",
    re.I,
)
COLLAPSE_SPAN = (1, 8)
COLLAPSE_REPEATS = 8


def base_rows(root):
    """Single-turn English general-domain user briefs of the pinned official training split, one per group."""
    source = verified(root / "iteration-15/sources/train.jsonl.gz", TRAIN_SHA256)
    seen = set()
    with gzip.open(source, "rt") as handle:
        for i, row in enumerate(map(json.loads, handle)):
            turns = row["context"]
            if (row["domain"], row["language"], len(turns)) != ("general", "english", 1) or turns[0]["role"] != "user":
                continue
            prompt = turns[0]["content"].strip()
            group = sha256_text(prompt)
            if group in seen or not 4 <= len(prompt.split()) <= 360:
                continue
            seen.add(group)
            if EXCLUDE.search(prompt) or SOURCE_TASK.search(prompt) or DISALLOWED.search(prompt):
                continue
            yield {
                "id": f"nvidia/HelpSteer3:preference:train:{i}",
                "group_id": group,
                "dataset": "nvidia/HelpSteer3",
                "revision": REVISION,
                "license": "CC-BY-4.0",
                "source_split": "train",
                "source_id": i,
                "prompt": prompt,
                "responses": [row["response1"].strip(), row["response2"].strip()],
            }


def occupied(root):
    """Every iteration-16 partition, its inventory and the human controls, verified against their digests."""
    digests = {}
    for line in (HERE / "shade-splits.sha256").read_text().splitlines():
        digest, name = line.split()
        digests[name] = digest
    groups, texts = set(), []
    for name in SPLIT_FILES:
        path = verified(root / "iteration-16/splits" / f"{name}.jsonl", digests[f"splits/{name}.jsonl"])
        for row in read_jsonl(path):
            groups.add(row.get("group_id"))
            texts.extend(row_texts(row) if "chosen" in row else [row["text"]])
    for row in read_jsonl(root / "iteration-16/inventory.jsonl"):
        groups.add(row["group_id"])
        texts.extend(row_texts(row))
    return groups, texts


def leakage_index(root):
    index = protected_index(root, root / "iteration-15")
    groups, texts = occupied(root)
    for text in texts:
        index.check(text, insert=True)
    return index, groups


def is_narrative(prompt):
    request = any(rx.search(prompt[:450]) for rx in EXPANDED.values())
    return request and bool(NARRATIVE.search(prompt)) and not NONSTORY.search(prompt) and not SHORT.search(prompt)


def candidates(root):
    index, groups = leakage_index(root)
    kept, exclusions = [], Counter()
    for row in sorted(base_rows(root), key=lambda r: sha256_text("probe-17/" + r["group_id"])):
        if row["group_id"] in groups:
            exclusions["used_group"] += 1
            continue
        if any(index.check(t) for t in [row["prompt"], *row["responses"]]):
            exclusions["protected_or_duplicate"] += 1
            continue
        kind = "narrative" if is_narrative(row["prompt"]) else "instruction" if CUE.search(row["prompt"]) else None
        if kind is None:
            exclusions["no_probe_kind"] += 1
            continue
        kept.append({**row, "kind": kind})
        for text in [row["prompt"], *row["responses"]]:
            index.check(text, insert=True)
    return kept, exclusions


# Deterministic checks over the visible answer; a brief's frozen list must all pass.
def _words(text):
    return len(text.split())


def _heading(block):
    line = block.strip()
    return "\n" not in line and (line.startswith("#") or (line.startswith("**") and line.endswith("**")))


def _paragraphs(text):
    """Blank-line separated blocks, not counting a lone markdown heading or fully bold title line."""
    return [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip() and not _heading(p)]


def _lines(text):
    return [line for line in text.strip().splitlines() if line.strip()]


def _bullets(text):
    return [line for line in _lines(text) if re.match(r"\s*(?:[-*•]|\d+[.)])\s+\S", line)]


CHECKS = {
    "words_min": lambda text, n: _words(text) >= n,
    "words_max": lambda text, n: _words(text) <= n,
    "paragraphs": lambda text, n: len(_paragraphs(text)) == n,
    "paragraphs_min": lambda text, n: len(_paragraphs(text)) >= n,
    "lines": lambda text, n: len(_lines(text)) == n,
    "bullets": lambda text, n: len(_bullets(text)) == n,
    "bullets_min": lambda text, n: len(_bullets(text)) >= n,
    "contains": lambda text, phrase: phrase.casefold() in text.casefold(),
    "word": lambda text, word: re.search(rf"\b{re.escape(word)}\b", text, re.I) is not None,
}


def passes(text, checks):
    return all(CHECKS[c["check"]](text, c["value"]) for c in checks)


def fixture(checks, *, violate=False):
    """A text meeting every check, or (violate=True) breaking exactly the first one."""
    bound = {c["check"]: c["value"] for c in checks}
    phrases = [c["value"] for c in checks if c["check"] in ("contains", "word")]
    low, high = bound.get("words_min", 1), bound.get("words_max", max(bound.get("words_min", 1), 60))
    first = checks[0]
    units = bound.get("paragraphs", bound.get("paragraphs_min", bound.get("lines", bound.get("bullets_min", 1))))
    if violate and first["check"] in ("paragraphs", "lines", "paragraphs_min", "bullets_min"):
        units = units - 1 if first["check"] != "paragraphs" else units + 1
    if violate and first["check"] in ("contains", "word"):
        phrases = phrases[1:]
    target = (low + high) // 2
    if violate and first["check"] == "words_min":
        target = low - 1
    elif violate and first["check"] == "words_max":
        target = high + 1
    filler = max(target - sum(len(p.split()) for p in phrases), units)
    pieces = [[] for _ in range(units)]
    for i, phrase in enumerate(phrases):
        pieces[i % units].append(phrase)
    for i in range(filler):
        pieces[i % units].append("text")
    rows = [" ".join(p) for p in pieces]
    if "bullets_min" in bound:
        return "\n".join("- " + r for r in rows)
    return ("\n" if "lines" in bound else "\n\n").join(rows)


def collapsed(token_ids):
    """A contiguous 1–8 token block repeated at least eight times consecutively over half the visible answer."""
    n = len(token_ids)
    for width in range(COLLAPSE_SPAN[0], COLLAPSE_SPAN[1] + 1):
        for start in range(n - width * COLLAPSE_REPEATS + 1):
            block = token_ids[start : start + width]
            end = start + width
            while token_ids[end : end + width] == block:
                end += width
            if (end - start) // width >= COLLAPSE_REPEATS and 2 * (end - start) >= n:
                return True
    return False


def usable(answer):
    return answer["status"] == "ok" and bool(answer["text"].strip()) and not collapsed(answer["visible_token_ids"])


def panel_counts(records, rows, visible):
    """Usable stories and passed instructions of one panel; ``visible`` gives a record's visible token IDs."""
    answers = {r["id"]: r for r in records if r["kind"] == "probe"}
    if any(row["id"] not in answers for row in rows):
        raise ValueError("a probe of the panel has no answer")
    counts = Counter()
    for row in rows:
        answer = {**answers[row["id"]], "visible_token_ids": visible(answers[row["id"]])}
        counts["collapsed"] += collapsed(answer["visible_token_ids"])
        if row["kind"] == "narrative":
            counts["narrative"] += usable(answer)
        else:
            counts["instruction"] += answer["status"] == "ok" and passes(answer["text"], row["checks"])
        counts[row["kind"] + "_total"] += 1
    return dict(counts)


def freeze(root, review):
    decisions = json.loads(Path(review).read_bytes())
    pool, exclusions = candidates(root)
    by_group = {r["group_id"]: r for r in pool}
    panels = {1: [], 2: []}
    for kind in ("narrative", "instruction"):
        chosen = [g for g, d in decisions.items() if d["kind"] == kind and not d.get("exclude")]
        if len(chosen) != 32 or any(g not in by_group or by_group[g]["kind"] != kind for g in chosen):
            raise ValueError(f"review must name 32 eligible {kind} probes")
        ordered = sorted(chosen, key=lambda g: sha256_text("probe-17/" + g))
        for position, group in enumerate(ordered):
            row = {k: v for k, v in by_group[group].items() if k != "responses"}
            decision = decisions[group]
            for check in decision.get("checks", []):
                if check["check"] not in CHECKS:
                    raise ValueError(f"unknown check {check['check']}")
            for fixture, expected in (("positive", True), ("negative", False)):
                if kind == "instruction" and passes(decision[fixture], decision["checks"]) is not expected:
                    raise ValueError(f"{group}: {fixture} fixture disagrees with its frozen checks")
            panels[1 + position % 2].append(
                {
                    **row,
                    "probe_panel": 1 + position % 2,
                    "short_request": bool(decision.get("short", False)),
                    "checks": decision.get("checks", []),
                    "prompt_sha256": sha256_text(row["prompt"]),
                }
            )
    dest = root / "iteration-17/splits"
    hashes = {}
    for panel, rows in panels.items():
        path = dest / f"probes-{panel}.jsonl"
        write_jsonl(path, sorted(rows, key=lambda r: sha256_text("order-probe-17/" + r["group_id"])))
        hashes[f"probes-{panel}"] = file_sha256(path)
    result = {
        "source_revision": REVISION,
        "official_train_sha256": TRAIN_SHA256,
        "review_sha256": file_sha256(review),
        "module_sha256": file_sha256(Path(__file__)),
        "pool": dict(Counter(r["kind"] for r in pool)),
        "exclusions": dict(exclusions),
        "counts": {f"probes-{p}": Counter(r["kind"] for r in rows) for p, rows in panels.items()},
        "hashes": hashes,
    }
    write_json(dest / "probes-manifest.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    sub = cli.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("candidates")
    listing.add_argument("out", type=Path)
    sub.add_parser("freeze").add_argument("--review", type=Path, default=HERE / "shade-probe-review.json")
    args = cli.parse_args()
    if args.command == "candidates":
        pool, excluded = candidates(args.root)
        write_jsonl(args.out, [{k: v for k, v in r.items() if k != "responses"} for r in pool])
        sys.stdout.write(json.dumps({"pool": Counter(r["kind"] for r in pool), "excluded": excluded}) + "\n")
    else:
        sys.stdout.write(json.dumps(freeze(args.root, args.review), indent=2, default=dict) + "\n")
