"""Freeze an unseen WritingPrompts panel without inspecting model outcomes."""

import argparse
import json
import re
import tarfile
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from records import file_sha256, sha256_text, write_json, write_jsonl

ARCHIVE = "4b8d0415c450fe1ceadec667bdf73c185268bc3d9e1f6ddf64edac0481cb71f4"
TAG = re.compile(r"^\s*\[\s*\w+\s*\]\s*")


def words(text):
    return re.findall(r"\w+", re.sub(r"\d+", " number ", TAG.sub("", text).casefold()))


def shingles(tokens):
    return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:], strict=False))


def previous(root):
    lit = root / "published-sources/raw/LitBench-Train/data/train-00000-of-00001.parquet"
    for batch in pq.ParquetFile(lit).iter_batches(
        batch_size=128, columns=["prompt", "chosen_story", "rejected_story"]
    ):
        for row in batch.to_pylist():
            yield from row.values()
    paths = set((root / "paper/published/pool").glob("*.jsonl"))
    paths.update((root / "data").glob("*.jsonl"))
    paths.update((root / "iteration-15/data-v3").glob("*.jsonl"))
    paths.update((root / "iteration-15/splits").glob("*/*.jsonl"))
    for pattern in (
        "**/pairs.jsonl",
        "**/draws.jsonl",
        "**/answers.jsonl",
        "**/source-audit.jsonl",
        "**/train-pairs.jsonl",
    ):
        paths.update((root / "full").glob(pattern))
        paths.update((root / "screened-pilot").glob(pattern))
    for path in sorted(paths):
        with path.open() as stream:
            for row in map(json.loads, stream):
                for key in ("prompt", "group_text", "text", "human", "draft", "chosen", "rejected"):
                    if isinstance(row.get(key), str):
                        yield row[key]


def test_groups(path):
    """The official test premises and targets, and the rows of each premise group with a nonempty pair."""
    if file_sha256(path) != ARCHIVE:
        raise ValueError(f"{path} is not the pinned WritingPrompts archive")
    with tarfile.open(path) as archive:
        prompts = archive.extractfile("writingPrompts/test.wp_source").read().decode().splitlines()
        answers = archive.extractfile("writingPrompts/test.wp_target").read().decode().splitlines()
    by_group = defaultdict(list)
    for i, (p, a) in enumerate(zip(prompts, answers, strict=True)):
        if p.strip() and a.strip():
            by_group[sha256_text(" ".join(words(p)))].append(i)
    return prompts, answers, by_group


def panel_rows(prompts, by_group, groups):
    """Final-panel assignments for ``groups`` in order, each a story brief built from its group's first premise."""
    rows = []
    for g in groups:
        i = by_group[g][0]
        rows.append(
            {
                "id": "writingprompts:" + g,
                "group_id": g,
                "dataset": "writingprompts",
                "revision": ARCHIVE,
                "source_id": str(i),
                "source_split": "test",
                "split": "holdout",
                "language": "en",
                "prompt": "Write an original short story from this premise.\n\n" + TAG.sub("", prompts[i]).strip(),
                "source_rows": by_group[g],
            }
        )
    return rows


def freeze(root):
    out = root / "iteration-15"
    prompts, answers, by_group = test_groups(out / "sources/writingPrompts.tar.gz")
    order = sorted(by_group, key=lambda g: sha256_text("wp-test-17/" + g))
    # Scan all known history against only the earliest candidates in the seeded order.
    # Extend deterministically if overlap leaves fewer than the required 300.
    for limit in range(600, len(order) + 600, 600):
        exact, prefix = defaultdict(set), defaultdict(list)
        sizes, documents, removed = [], [], set()
        for g in order[:limit]:
            i = by_group[g][0]
            for t in (prompts[i], *(answers[j] for j in by_group[g])):
                tokens = words(t)
                exact[sha256_text(" ".join(tokens))].add(g)
                grams = shingles(tokens)
                if not grams:
                    continue
                # A Jaccard >= .8 match must share at least one of any floor(.2*n)+1 shingles.
                for gram in sorted(grams)[: len(grams) // 5 + 1]:
                    prefix[gram].append(len(documents))
                documents.append((g, grams))
                sizes.append(len(grams))
        for t in previous(root):
            tokens = words(t)
            removed.update(exact.get(sha256_text(" ".join(tokens)), ()))
            grams = shingles(tokens)
            for k in {i for gram in grams for i in prefix.get(gram, ())}:
                g, cand = documents[k]
                if g not in removed and 5 * min(sizes[k], len(grams)) >= 4 * max(sizes[k], len(grams)):
                    n = len(grams.intersection(cand))
                    if 5 * n >= 4 * (len(grams) + sizes[k] - n):
                        removed.add(g)
        keep = [g for g in order[:limit] if g not in removed][:300]
        if len(keep) == 300 or limit >= len(order):
            break
    rows = panel_rows(prompts, by_group, keep)
    dest = out / "holdout"
    write_jsonl(dest / "prompts.jsonl", rows)
    manifest = {
        "sha256": file_sha256(dest / "prompts.jsonl"),
        "archive_sha256": ARCHIVE,
        "official_rows": len(prompts),
        "candidate_groups_checked": min(limit, len(order)),
        "overlap_exclusions": len(removed),
        "groups": len(rows),
    }
    write_json(dest / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(freeze(cli.parse_args().root))  # noqa: T201
