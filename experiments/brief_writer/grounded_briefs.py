"""Prepare product copy and news briefs from pinned source facts for the same two-draft DPO screen."""

import argparse
import json
import re
from collections import defaultdict
from html import unescape
from pathlib import Path

import pyarrow.parquet as pq
from paper_data import NEWS_YEARS, WIKINEWS, protect_inventory, protected_text, write_inventory
from records import file_sha256, sha256_text
from training_data import DISALLOWED, EXCLUDE, Overlap

ESCI = "385abcc98a42982605a5785943eacbb1b43c1cfa"
ESCI_TRAIN_0 = "cbbb484e26ca26511fa9a2d1128258a073f3f3a99845e52318ca7d732d1301f8"
NEWS_ANNUAL_DIGEST = "b2b85d24e1e6efc7428f93e31f4bfeaaf2fc27826e40c03e1dea6730d9949cd2"


def plain(text):
    return " ".join(unescape(re.sub(r"<[^>]*>", " ", text or "")).split())


def products(path):
    if file_sha256(path) != ESCI_TRAIN_0:
        raise ValueError("use products/train-00000-of-00004 from the pinned ESCI release")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        for r in batch.to_pylist():
            if (r["split"], r["product_locale"]) != ("train", "us"):
                continue
            title, bullets, desc = (
                plain(r[k]) for k in ("product_title", "product_bullet_point", "product_description")
            )
            if not (
                4 <= len(title.split()) <= 45 and 10 <= len(bullets.split()) <= 120 and 55 <= len(desc.split()) <= 600
            ):
                continue
            if len(set(desc.split())) < 30 or desc.casefold() in bullets.casefold():
                continue
            facts = f"{title}\n{bullets}"
            yield (
                facts,
                {
                    "dataset": "milistu/amazon-esci-data",
                    "subset": "products",
                    "revision": ESCI,
                    "source_split": "train",
                    "source_id": r["product_id"],
                    "license": "Apache-2.0",
                    "genre": "copy",
                    "prompt": "Write product-page copy for a shopper using the product facts below. Explain what the item is "
                    "and what it offers. Use only supported claims and write in your own words.\n\n" + facts,
                },
            )


def news(directory):
    paths = [directory / f"{year}-00000-of-00001.parquet" for year in NEWS_YEARS]
    if sha256_text("".join(file_sha256(p) + "\n" for p in paths)) != NEWS_ANNUAL_DIGEST:
        raise ValueError("the twelve original English annual partitions differ from the pinned Wikinews release")
    for path in paths:
        year = path.name[:4]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            for r in batch.to_pylist():
                if r["language"] != "en" or str(r["article_year"]) != year or not r["sources"]:
                    continue
                paragraphs = [plain(p) for p in r["cleaned_text"].split("\n\n") if 12 <= len(p.split()) <= 100]
                if len(paragraphs) < 2:
                    continue
                facts = "\n".join([r["title"], *paragraphs[:3]])
                if not 50 <= len(facts.split()) <= 240:
                    continue
                yield (
                    facts,
                    {
                        "dataset": "malteos/wikinews",
                        "subset": "en",
                        "revision": WIKINEWS,
                        "source_split": year,
                        "language": "en",
                        "source_id": str(r["wiki_page_id"]),
                        "source_revision": str(r["wiki_revision_id"]),
                        "source_url": r["url"],
                        "credit": "English Wikinews contributors",
                        "license": "CC-BY-2.5",
                        "genre": "article",
                        "prompt": "Write a short news article for a general reader using these reporting "
                        "notes from " + year + ". Keep quotations attributed and use your own wording.\n\n" + facts,
                    },
                )


def inventory(product_file, news_dir, benchmark, root):
    protected = protected_text(benchmark, root)
    for intake in ("intake", "marketing"):
        protect_inventory(root / "paper" / intake, protected)
    seen = set()
    facts_index, buckets = Overlap(), defaultdict(list)
    for stream in (products(product_file), news(news_dir)):
        for facts, r in stream:
            uid = f"{r['dataset']}:{r['source_id']}"
            if uid in seen or DISALLOWED.search(facts) or EXCLUDE.search(facts):
                continue
            if facts_index.check(facts) or protected.check(facts) or protected.check(r["prompt"]):
                continue
            seen.add(uid)
            facts_index.check(facts, insert=True)
            buckets[r["genre"]].append(
                {
                    **r,
                    "id": uid,
                    "group_id": sha256_text(uid),
                    "brief_origin": "project_instruction_with_publisher_facts",
                }
            )
    return write_inventory(
        root / "paper/grounded",
        buckets,
        {
            "product_train_shard_sha256": ESCI_TRAIN_0,
            "wikinews_annual_shas_digest": NEWS_ANNUAL_DIGEST,
            "product_revision": ESCI,
            "wikinews_revision": WIKINEWS,
        },
        ("copy", "article"),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("products", "news", "benchmark", "root"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    print(json.dumps(inventory(args.products, args.news, args.benchmark, args.root), indent=2))  # noqa: T201
