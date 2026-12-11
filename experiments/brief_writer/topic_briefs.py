"""Build fiction and nonfiction training briefs from pinned WritingPrompts premises and Wikipedia leads."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from paper_data import WIKIPEDIA, WRITINGPROMPTS, eligible_prompt, protect_inventory, protected_text, write_inventory
from records import file_sha256, sha256_text
from training_data import Overlap

WIKI_SHA = "382e7f6f09e488b24793a7f7cfc659879d5a22da2cf2efec6491665f0c019677"
WP_FILES = {
    "validation": (
        "validation-00000-of-00001-137b93e1e979d138.parquet",
        "6788aed05fdae8dd971f61502ff0a6c726e88f5fb6fc78a02e7efda47e746897",
    ),
    "test": (
        "test-00000-of-00001-16503b0c26ed00c6.parquet",
        "c394cb0e5c53fa245fb93af941e4c52052d3cf28f9eacd76b5e27dba1dd4badc",
    ),
    "train": (
        "train-00000-of-00002-105e07cb0d199464.parquet",
        "eacbd9de95a4f1570ad1c0e65fdaee53d1586c1708dcf3a56572c44b53d19d2d",
    ),
}
WP_TAG = re.compile(r"^\s*\[\s*([a-z]+)\s*\]\s*", re.I)


def stories(cache):
    protected = Overlap()
    for split, (name, digest) in WP_FILES.items():
        path = cache / name
        if file_sha256(path) != digest:
            raise ValueError(f"{split} WritingPrompts shard differs from its pinned source")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["prompt"]):
            for raw in batch.column(0).to_pylist():
                premise = WP_TAG.sub("", raw).strip()
                if split != "train":
                    protected.check(premise, insert=True)
                    continue
                tag = WP_TAG.match(raw)
                if not tag or tag[1].lower() != "wp" or protected.check(premise):
                    continue
                yield (
                    premise,
                    {
                        "dataset": "euclaise/writingprompts",
                        "revision": WRITINGPROMPTS,
                        "license": "MIT (dataset card)",
                        "source_id": sha256_text(raw),
                        "source_file": name,
                        "genre": "creative",
                        "source_split": "train",
                        "prompt": "Write a short story using this premise.\n\n" + premise,
                    },
                )


def articles(path):
    if file_sha256(path) != WIKI_SHA:
        raise ValueError("the English Wikipedia training shard differs from its pinned source")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
        for row in batch.to_pylist():
            title = row["title"].strip()
            lead = row["text"].strip().split("\n", 1)[0].strip()
            if (
                not 12 <= len(lead.split()) <= 80
                or not title
                or not row["url"].startswith("https://en.wikipedia.org/wiki/")
            ):
                continue
            uid = row["id"]
            explanation = int(sha256_text("wiki-genre/" + uid)[:8], 16) % 4 == 0
            request = "Explain" if explanation else "Write a short magazine article about"
            yield (
                title + "\n" + lead,
                {
                    "dataset": "wikimedia/wikipedia",
                    "revision": WIKIPEDIA,
                    "subset": "20231101.en",
                    "source_split": "train",
                    "source_id": uid,
                    "source_url": row["url"],
                    "credit": "English Wikipedia contributors",
                    "license": "CC-BY-SA-3.0 (dataset card)",
                    "genre": "explanatory" if explanation else "article",
                    "prompt": f"{request} {title} for a general reader. Use this background note and your own wording.\n\n{lead}",
                },
            )


def inventory(wiki, writingprompts, benchmark, root):
    protected = protected_text(benchmark, root)
    for name in ("intake", "marketing", "grounded", "reserved", "ultrachat", "questions"):
        protect_inventory(root / "paper" / name, protected)
    seen = Overlap()
    buckets = defaultdict(list)
    for stream in (stories(writingprompts), articles(wiki)):
        for source, row in stream:
            if (
                not eligible_prompt(source)
                or seen.check(source)
                or protected.check(source)
                or protected.check(row["prompt"])
            ):
                continue
            seen.check(source, insert=True)
            uid = f"{row['dataset']}:{row['source_id']}"
            buckets[row["genre"]].append(
                {
                    **row,
                    "id": uid,
                    "group_id": sha256_text(uid),
                    "brief_origin": "project_instruction_with_publisher_source",
                }
            )
    return write_inventory(
        root / "paper/topics",
        buckets,
        {"wiki_sha256": WIKI_SHA, "writingprompts_files": WP_FILES},
        ("creative", "article", "explanatory"),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("wiki", "writingprompts", "benchmark", "root"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    print(json.dumps(inventory(args.wiki, args.writingprompts, args.benchmark, args.root), indent=2))  # noqa: T201
