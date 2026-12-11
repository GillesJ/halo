"""GPTTrace readings of human text in the writer's registers, and plan 18's pass rates at register-matched cuts.

Each source is a seeded sample of local human documents, scored as training scores a draw. The outputs keep ids,
word counts and text hashes, never text.
"""

import argparse
import csv
import json
import math
import random
import re
import statistics
import sys
import tarfile
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq
from prepare import RAID_SHA256, SOURCES
from published_sources import PARQUET, XSUM_FILES
from records import read_jsonl, sha256_text, write_json, write_jsonl
from shade_data import verified
from shade_detector import load_gpttrace
from shade_scoring import score_documents
from transfer_holdout import ARCHIVE, words
from transfer_scoring import threshold

SEED = 17
MIN_WORDS = 150
SAMPLE = 200
RAID_SAMPLE = 50
# The archive was released in 2018, so a later story is in neither it nor a corpus built from it.
LITBENCH_FROM = 2019
# Plan 18's answers stay under this length; a source's cut is also read on its documents up to it.
ANSWER_WORDS = 1000
QUOTE = {"``": '"', "''": '"'}
OPENER = frozenset({"``", "“", "‘", "(", "[", "{", "$", "#"})
TRAILER = re.compile(r"n't|'(?:s|m|d|re|ve|ll)|[.,!?;:%)\]}…]+|''|”|’", re.I)
CLITIC = re.compile(r"(?:s|t|m|d|re|ve|ll)\W*", re.I)
# Scored for contrast only: a machine draft a person edited is no human control.
EDITED = "beemo-human-edited"
TOKENIZED = "writingprompts-valid-tokenized"
# Sources no release note of the detector lists among its training data.
UNTRAINED_ARTICLES = ("beemo-human-written", "iteration-16-article", "iteration-16-copy")
COLUMNS = {
    "n": "n",
    "scored": "scored",
    "median_words": "words",
    "min": "min",
    "p5": "p5",
    "p25": "p25",
    "p50": "median",
    "p75": "p75",
    "p95": "p95",
    "max": "max",
    "at_or_below_zero": "<=0",
    "at_or_below_pooled": "<=pooled",
    "slope_per_ln_words": "slope",
    "correlation": "corr",
    "cut_5pct": "cut 5%",
    "cut_1pct": "cut 1%",
    "cut_5pct_answer_length": "5% <=1kw",
}


def detokenized(story):
    """A WritingPrompts target with the archive's token spacing undone; its two-character quote tokens become ``"``."""
    paragraphs = []
    for line in story.split("<newline>"):
        tokens = line.split()
        text, glued = "", True
        for i, token in enumerate(tokens):
            text += ("" if glued or TRAILER.fullmatch(token) else " ") + QUOTE.get(token, token)
            glued = token in OPENER or (token == "’" and i + 1 < len(tokens) and bool(CLITIC.fullmatch(tokens[i + 1])))
        paragraphs.append(text)
    return "\n".join(paragraphs).strip()


def record(source, key, text):
    return {"source": source, "id": key, "words": len(text.split()), "text_sha256": sha256_text(text), "text": text}


def sampled(source, candidates, count=SAMPLE):
    """Up to ``count`` seeded picks among the distinct ``(id, text)`` candidates of at least ``MIN_WORDS`` words."""
    unique = {}
    for key, text in candidates:
        row = record(source, key, text)
        if row["words"] >= MIN_WORDS:
            unique.setdefault(row["text_sha256"], row)
    ordered = [unique[digest] for digest in sorted(unique)]
    return random.Random(SEED).sample(ordered, min(count, len(ordered)))


def archive_stories(archive, pool):
    """The valid split's [WP] stories by row, tokenized as archived, whose premise is in neither plan-18 pool."""
    verified(archive, ARCHIVE)
    with tarfile.open(archive) as source:
        prompts, stories = (
            source.extractfile(f"writingPrompts/valid.wp_{side}").read().decode().splitlines()
            for side in ("source", "target")
        )
    found = {}
    for i, (prompt, story) in enumerate(zip(prompts, stories, strict=True)):
        tagged = prompt.lstrip()[:6].replace(" ", "").upper().startswith("[WP]")
        if tagged and "writingprompts-train:" + sha256_text(" ".join(words(prompt))) not in pool:
            found[f"valid:{i}"] = story
    return found


def litbench_stories(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            for side in ("chosen", "rejected"):
                if row[side + "_timestamp"].year >= LITBENCH_FROM:
                    yield sha256_text(row[side + "_story"])[:16], row[side + "_story"]


def raid_humans(path, domains):
    """RAID's human rows of ``domains`` as ``(id, text)`` lists by domain."""
    verified(path, RAID_SHA256)
    csv.field_size_limit(sys.maxsize)
    found = {domain: [] for domain in domains}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["model"] == "human" and row["domain"] in found:
                found[row["domain"]].append((row["id"], row["generation"]))
    return found


def xsum_articles(folder):
    """The human articles of Pedrotti's XSum test partition, which supplied no preference pair."""
    held = set(json.loads((folder / "splits/split.100000.json").read_bytes())["te"])
    name = "data/xsum/vanilla/xsum.zip"
    with ZipFile(verified(folder / "vanilla/xsum.zip", XSUM_FILES[name])) as archive, archive.open("xsum") as stream:
        for row in map(json.loads, stream):
            if row["doc-id"] in held:
                yield str(row["doc-id"]), row["human"]


def controls(root, pool, domains):
    """Every sampled human document, text included, in source order."""
    raw = root / "published-sources/raw"
    stories = archive_stories(root / "iteration-15/sources/writingPrompts.tar.gz", pool)
    rows = sampled("writingprompts-valid", ((key, detokenized(story)) for key, story in stories.items()))
    rows += [record(TOKENIZED, r["id"], stories[r["id"]].replace("<newline>", "\n")) for r in rows]
    rows += sampled("litbench-2019+", litbench_stories(raw / "LitBench-Train" / PARQUET))
    humans = raid_humans(root / "iteration-16/assets/protected/raid-clean.csv", domains)
    for domain in domains:
        rows += sampled(f"raid-human-{domain}", humans[domain], RAID_SAMPLE)
    beemo = pq.read_table(
        verified(raw / "Beemo/beemo.parquet", SOURCES["beemo"]["sha256"]),
        columns=["id", "human_output", "human_edits"],
    ).to_pylist()
    rows += sampled("beemo-human-written", ((str(r["id"]), r["human_output"]) for r in beemo if r["human_output"]))
    rows += sampled(EDITED, ((str(r["id"]), r["human_edits"]) for r in beemo if r["human_edits"]))
    rows += sampled("xsum-test", xsum_articles(raw / "control_mgt/data/xsum"))
    return rows


def cut(rows, fpr):
    """The ``transfer_scoring.threshold`` of ``rows`` at ``fpr``, or None where they are too few for it."""
    scored = [r for r in rows if r["status"] == "ok"]
    return threshold(scored, fpr) if len(scored) >= math.ceil(1 / fpr) else None


def distribution(rows, pooled):
    scored = [r for r in rows if r["status"] == "ok"]
    scores = [r["score"] for r in scored]
    logs = [math.log(r["words"]) for r in scored]
    cents = statistics.quantiles(scores, n=100, method="inclusive")
    return {
        "n": len(rows),
        "scored": len(scored),
        "median_words": statistics.median(r["words"] for r in scored),
        "min": min(scores),
        **{f"p{p}": cents[p - 1] for p in (5, 25, 50, 75, 95)},
        "max": max(scores),
        "at_or_below_zero": sum(s <= 0 for s in scores) / len(scores),
        "at_or_below_pooled": sum(s <= pooled for s in scores) / len(scores),
        "slope_per_ln_words": statistics.linear_regression(logs, scores).slope,
        "correlation": statistics.correlation(logs, scores),
        "cut_5pct": cut(rows, 0.05),
        "cut_1pct": cut(rows, 0.01),
        "cut_5pct_answer_length": cut([r for r in rows if r["words"] <= ANSWER_WORDS], 0.05),
    }


def cut_families(sources, pooled, domains):
    """Named ``{domain: cut}`` maps; an answer is judged by a family that names its domain."""
    five = {name: stats["cut_5pct"] for name, stats in sources.items()}
    by_domain = {domain: five[f"raid-human-{domain}"] for domain in domains}
    families = {
        "pooled": dict.fromkeys(("story", *domains), pooled),
        "zero": dict.fromkeys(("story", *domains), 0.0),
        **{f"story/{n}": {"story": five[n]} for n in ("litbench-2019+", "writingprompts-valid", TOKENIZED)},
        **{
            f"raid/{n}": dict.fromkeys(domains, five[n])
            for n in ("articles-untrained", "xsum-test", "raid-human-pooled")
        },
        "raid/raid-human-by-domain": by_domain,
    }
    families["matched/untrained"] = {**families["story/litbench-2019+"], **families["raid/articles-untrained"]}
    families["matched/detector-corpora"] = {**families["story/writingprompts-valid"], **by_domain}
    return families


def pass_rates(answers, family):
    """The answers in the family's domains, and how many carry a margin at or below their domain's cut."""
    scope = [a for a in answers if a["domain"] in family]
    scored = [a for a in scope if a["gpttrace"] is not None]
    passing = sum(a["gpttrace"] <= family[a["domain"]] for a in scored)
    return {
        "answers": len(scope),
        "scored": len(scored),
        "passing": passing,
        "of_all": passing / len(scope),
        "of_scored": passing / len(scored),
    }


def report(summary):
    def cell(value):
        return f"{value:9.3f}" if isinstance(value, float) else f"{value!s:>9}"

    lines = [
        f"GPTTrace document margins of human text; pooled iteration-16 cut {summary['pooled_cut']:.3f}.",
        "A cut is the order statistic transfer_scoring.threshold returns; a document is flagged strictly above it.",
        "",
    ]
    keys = list(COLUMNS)
    for start in range(0, len(keys), 9):
        part = keys[start : start + 9]
        lines.append(f"{'source':32}" + "".join(f"{COLUMNS[k]:>10}" for k in part))
        for name, stats in summary["sources"].items():
            lines.append(f"{name:32}" + "".join(" " + cell(stats[k]) for k in part))
        lines.append("")
    lines.append("Plan 18 validation answers passing each cut family: passing / scored / answers, of all, of scored.")
    for family, cuts in summary["cut_families"].items():
        lines += ["", f"{family}: " + ", ".join(f"{d} {c:.3f}" for d, c in cuts.items())]
        for writer, rates in summary["writers"].items():
            r = rates[family]
            lines.append(
                f"  {writer:14}{r['passing']:4} /{r['scored']:4} /{r['answers']:4}"
                f"   of all {r['of_all']:6.1%}   of scored {r['of_scored']:6.1%}"
            )
    return "\n".join(lines) + "\n"


def measure(root, device):
    pool = root / "iteration-18/pool"
    domains = json.loads((pool / "manifest.json").read_bytes())["raid_domains"]
    briefs = {r["id"]: r["domain"] for name in ("train", "validation") for r in read_jsonl(pool / f"{name}.jsonl")}
    pooled = json.loads((root / "iteration-16/gpttrace/human-audit.json").read_bytes())["threshold"]
    rows = controls(root, briefs, domains)
    components = load_gpttrace(root / "iteration-16/assets/gpttrace", device)
    readings = score_documents([r.pop("text") for r in rows], components, device)
    rows = [
        {**r, "status": v["status"], "score": v["score"], "windows": len(v["windows"]), "scored_in": "iteration-19"}
        for r, v in zip(rows, readings, strict=True)
    ]
    rows += [
        {
            "source": "iteration-16-" + r["genre"],
            **{k: r[k] for k in ("id", "words", "text_sha256", "status", "score")},
            "windows": len(r["windows"]),
            "scored_in": "iteration-16",
        }
        for r in read_jsonl(root / "iteration-16/gpttrace/human-readings.jsonl")
    ]
    groups = {}
    for r in rows:
        groups.setdefault(r["source"], []).append(r)
    pools = {"articles-untrained": UNTRAINED_ARTICLES, "raid-human-pooled": [f"raid-human-{d}" for d in domains]}
    for name, members in pools.items():
        groups[name] = [r for member in members for r in groups[member]]
    sources = {name: distribution(members, pooled) for name, members in groups.items()}
    families = cut_families(sources, pooled, domains)
    writers = {}
    for path in sorted((root / "iteration-18/validation").glob("*/rows.jsonl")):
        answers = [{**a, "domain": briefs[a["brief_id"]]} for a in read_jsonl(path)]
        writers[path.parent.name] = {name: pass_rates(answers, family) for name, family in families.items()}
    summary = {
        "seed": SEED,
        "min_words": MIN_WORDS,
        "answer_words": ANSWER_WORDS,
        "device": device,
        "pooled_cut": pooled,
        "rule": "flag if score > cut",
        "pooled_sources": pools,
        "excluded_from_cuts": [EDITED],
        "sources": sources,
        "cut_families": families,
        "writers": writers,
    }
    out = root / "iteration-19/human-baseline"
    write_jsonl(out / "readings.jsonl", rows)
    write_json(out / "summary.json", summary)
    (out / "REPORT.txt").write_text(report(summary))
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="the private artifact root, out/inkling-writing-v1")
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = cli.parse_args()
    sys.stdout.write(report(measure(args.root, args.device)))
