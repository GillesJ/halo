"""Freeze disjoint, attributed human controls for the training detector."""

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from human_preferences import GENRE_REQUEST
from records import file_sha256, read_jsonl, sha256_text, write_json, write_jsonl
from shade_data import protected_index, row_texts, verified
from training_data import DOLLY, FILES

PG_INDEX_SHA = "145b5f0896cc2fff3231222874a0f324ee04559144ecf25a873d294eb161719c"
CATALOG_SHA = "8c06ec1c46751dc184b640b8a8ed5842c873ae3b621d575f8e76837f12f33eb6"
PG_REV = "4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b"
FED_TRAIN = "d26755fe51581ae3f64bf828c4c93ad04a999723363c4fd0f10c57e436823066"


def fiction_sources(assets, excluded):
    train = {Path(n).stem for n in verified(assets / "pg19-train.txt", PG_INDEX_SHA).read_text().splitlines()}
    rows = read_jsonl(Path(__file__).with_name("shade-fiction-sources.jsonl"))
    if (
        len(rows) != 150
        or len({r["author"] for r in rows}) != 150
        or len({r["source_id"] for r in rows}) != 150
        or not {r["source_id"] for r in rows} <= train - excluded
    ):
        raise ValueError("frozen fiction sources differ from the official training partition")
    return rows


def fiction_document(assets, item):
    identifier = item["source_id"]
    url = f"https://storage.googleapis.com/deepmind-gutenberg/train/{identifier}.txt"
    path = assets / "pg19" / (identifier + ".txt")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with urlopen(url, timeout=90) as response:
            data = response.read()
        if len(data) < 2000:
            raise ValueError(f"incomplete PG-19 source {identifier}")
        partial = path.with_suffix(".partial")
        partial.write_bytes(data)
        partial.replace(path)
    verified(path, item["source_sha256"])
    text = path.read_text().strip()
    # Use contiguous prose well inside the book. Retain the source text and offsets.
    offset = text.find("\n\n", len(text) // 3)
    if offset == -1:
        offset = text.find(". ", len(text) // 3)
    if offset == -1:
        return None
    start = offset + 2
    word = list(re.finditer(r"\S+", text[start : start + 24000]))
    target = (190, 325, 550)[int(identifier) % 3]
    if len(word) <= target:
        return None
    stop = re.search(r'[.!?][”"’\']?(?=\s)', text[start + word[target].end() : start + word[target].end() + 700])
    if not stop:
        return None
    end = start + word[target].end() + stop.end()
    return {
        "id": "pg19:" + identifier,
        "source_id": identifier,
        "dataset": "deepmind/pg19",
        "source_split": "train",
        "revision": PG_REV,
        "source_url": url,
        "author": item["author"],
        "title": item["title"],
        "genre": "narrative",
        "source_sha256": item["source_sha256"],
        "text": text[start:end],
        "offsets": [start, end],
        "license": "PG-19 Apache-2.0 packaging; original pre-1919 public-domain book",
    }


def nonfiction(assets, root):
    candidates = []
    dolly = verified(assets / "inkling-dolly.jsonl", FILES["inkling-dolly.jsonl"])
    for i, r in enumerate(read_jsonl(dolly)):
        genre = next((g for g in ("copy", "article") if GENRE_REQUEST[g].search(r["instruction"])), None)
        if r["category"] == "creative_writing" and genre and not r["context"] and len(r["response"].split()) >= 150:
            candidates.append(
                {
                    "id": f"dolly:{i}",
                    "source_id": i,
                    "dataset": "databricks/databricks-dolly-15k",
                    "revision": DOLLY,
                    "source_split": "train",
                    "source_url": "https://huggingface.co/datasets/databricks/databricks-dolly-15k",
                    "document_id": sha256_text(r["instruction"]),
                    "author": "Databricks contributor",
                    "genre": genre,
                    "text": r["response"],
                    "license": "CC-BY-SA-3.0",
                }
            )
    federal = verified(root / "paper/published/gohumanize/train.jsonl", FED_TRAIN)
    for r in read_jsonl(federal):
        text = r["messages"][1]["content"]
        if r["source"] == "us-federal" and len(text.split()) >= 150:
            candidates.append(
                {
                    "id": "gohumanize:" + r["source_id"],
                    "dataset": r["dataset"],
                    "revision": r["revision"],
                    "source_id": r["source_id"],
                    "source_split": "train",
                    "source_url": r["source_url"],
                    "document_id": r["source_url"],
                    "author": r["author"],
                    "genre": "copy" if "/speech/" in r["source_url"] else "article",
                    "text": text,
                    "license": r["license"],
                }
            )
    return sorted(candidates, key=lambda r: (r["dataset"] == "gohumanize", sha256_text("16/selection/" + r["id"])))


def controls(root):
    dest = root / "iteration-16"
    assets = dest / "assets"
    index = protected_index(root, root / "iteration-15")
    for r in read_jsonl(dest / "inventory.jsonl"):
        for t in row_texts(r):
            index.check(t, insert=True)
    for name in ("sft", "preference", "extra-preference"):
        for r in read_jsonl(root / "data" / (name + ".jsonl")):
            for k in ("human", "prompt"):
                index.check(r[k], insert=True)
    excluded = set()
    for name in ("train", "test"):
        for r in read_jsonl(root / "published-sources/raw/GoHumanize" / (name + ".jsonl")):
            excluded.add(str(r["gutenberg_id"]))
    chosen = []
    used = set()

    def assign(rows, count):
        selected = []
        for r in rows:
            if not r:
                continue
            doc = r.get("document_id", r["id"])
            if doc in used or not 150 <= len(r["text"].split()) <= 1000 or index.check(r["text"]):
                continue
            index.check(r["text"], insert=True)
            selected.append({**r, "words": len(r["text"].split()), "text_sha256": sha256_text(r["text"])})
            used.add(doc)
            if len(selected) == count:
                break
        if len(selected) != count:
            raise ValueError(f"human controls quota short: {len(selected)}/{count}")
        ordered = sorted(selected, key=lambda r: (r["genre"], r["words"], sha256_text("16/audit/" + r["id"])))
        for i, r in enumerate(ordered):
            chosen.append({**r, "split": "audit" if i % 3 == 2 else "calibration"})

    editorial = nonfiction(assets, root)
    for genre, count in (("copy", 30), ("article", 120)):
        assign((r for r in editorial if r["genre"] == genre), count)
    candidates = fiction_sources(assets, excluded)
    with ThreadPoolExecutor(max_workers=6) as pool:
        assign(pool.map(lambda row: fiction_document(assets, row), candidates), 150)
    path = dest / "splits/human-controls.jsonl"
    write_jsonl(path, chosen)
    result = {
        "sha256": file_sha256(path),
        "source_documents": len(used),
        "length_range": [min(r["words"] for r in chosen), max(r["words"] for r in chosen)],
        "by_split_genre": dict(Counter(r["split"] + "/" + r["genre"] for r in chosen)),
        "sources": {
            "pg19_training_index": PG_INDEX_SHA,
            "gutenberg_catalog": CATALOG_SHA,
            "dolly": FILES["inkling-dolly.jsonl"],
            "federal": FED_TRAIN,
        },
    }
    write_json(dest / "splits/human-controls-manifest.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    sys.stdout.write(json.dumps(controls(cli.parse_args().root), indent=2) + "\n")
