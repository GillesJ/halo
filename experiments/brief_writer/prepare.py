"""Rebuild the writing benchmark and its separate human controls from pinned releases."""

import argparse
import csv
import errno
import json
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

from records import file_sha256, source_file, write_jsonl
from splits import FROZEN_SPLIT_SHA256, PROTOCOL, development_rubric
from story import STORY_SOURCES, story_rows
from transfer import PARENT_SOURCES, beemo_rows

SELECTION = Path(__file__).with_name("prompt-selection.json")
WRITINGBENCH_REV = "ae2d5176449b7b769815482641d35926f26793eb"
BEEMO_REV = "9c014107fe9b85c4c784c1ce3a43b0b7b0a6d162"
RAID_SHA256 = "c5467bca6fc7f5c728c676450c7f84ce401df6c6ccc6d82c47e3b5f3c6d6fce4"
SOURCES = {
    "writingbench": {
        "filename": "benchmark_all.jsonl",
        "revision": WRITINGBENCH_REV,
        "sha256": "18fee37c645166eb2e206b36366b2e354265b1e4201db2c86e759e825eaddcbe",
        "url": f"https://raw.githubusercontent.com/X-PLUG/WritingBench/{WRITINGBENCH_REV}/benchmark_query/benchmark_all.jsonl",
    },
    "raid": {
        "filename": "raid-clean.csv",
        "revision": f"sha256:{RAID_SHA256}",
        "sha256": RAID_SHA256,
        "url": "https://dataset.raid-bench.xyz/train_none.csv",
    },
    "beemo": {
        "filename": "beemo.parquet",
        "revision": BEEMO_REV,
        "sha256": "5df88f7941e873db3c6e2be4e4085db50fa824f7fc626685f0e317e935a188db",
        "url": f"https://huggingface.co/datasets/toloka/beemo/resolve/{BEEMO_REV}/data/train-00000-of-00001.parquet",
    },
}
SCORE_BANDS = ("1-2", "3-4", "5-6", "7-8", "9-10")
CONTROL_SPLITS = ("calibration", "audit")


def writingbench_rows(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            source_id = str(record["index"])
            criteria = record["checklist"]
            if len(criteria) != 5 or any(
                not all(isinstance(c[k], str) and c[k].strip() for k in ("name", "criteria_description", *SCORE_BANDS))
                for c in criteria
            ):
                raise ValueError(f"incomplete WritingBench rubric at {source_id}")
            yield (
                source_id,
                source_id,
                record["domain1"],
                {
                    "prompt": record["query"],
                    "language": record["lang"],
                    "subcategory": record["domain2"],
                    "rubric_source": "WritingBench/checklist",
                    "rubric": [
                        {"name": c["name"], "description": c["criteria_description"], **{k: c[k] for k in SCORE_BANDS}}
                        for c in criteria
                    ],
                },
            )


def raid_rows(path, roles):
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            row_id = row["id"]
            if row_id not in roles:
                continue
            if row["attack"] != "none":
                raise ValueError(f"unexpected RAID attack for {row_id}")
            if roles[row_id] in CONTROL_SPLITS:
                if row["model"] != "human" or row["source_id"] != row_id:
                    raise ValueError(f"RAID control {row_id} lacks a human source row")
                payload = {"text": row["generation"]}
            else:
                if (row["model"], row["decoding"], row["repetition_penalty"]) != ("llama-chat", "greedy", "no"):
                    raise ValueError(f"unexpected RAID prompt configuration for {row_id}")
                payload = {"prompt": row["prompt"]}
            yield row_id, row["source_id"], row["domain"], payload


def assemble(cache, selection):
    if set(selection) != {"raid", "beemo"}:
        raise ValueError("only RAID and Beemo use a project row selection")
    splits = {name: [] for name in ("smoke", "development", "holdout", "controls")}
    groups, texts = set(), set()
    for dataset, release in {**SOURCES, "tellmeastory": STORY_SOURCES["tellmeastory"]}.items():
        ids = selection.get(dataset, {})
        roles = {row_id: split for split, keys in ids.items() for row_id in keys}
        if len(roles) != sum(map(len, ids.values())):
            raise ValueError(f"repeated {dataset} row in frozen selection")
        if dataset == "writingbench":
            source_split, native_role = "benchmark_all", "holdout"
            records = writingbench_rows(source_file(cache, release))
        elif dataset == "tellmeastory":
            source_split, native_role = "validation", "development"
            records = story_rows(cache)
        else:
            source_split, native_role = "train", None
            path = source_file(cache, release)
            records = raid_rows(path, roles) if dataset == "raid" else beemo_rows(path, roles, cache)
        rows = {}
        for row_id, source_id, stratum, payload in records:
            split = native_role or roles[row_id]
            if dataset == "raid" and split == "holdout":
                raise ValueError("RAID-train cannot supply generator test prompts")
            group = f"{dataset}:{source_id}"
            text = payload["text" if split in CONTROL_SPLITS else "prompt"]
            normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
            if row_id in rows or group in groups or not normalized or normalized in texts:
                raise ValueError(f"empty or repeated group, row or normalized text at {group}")
            groups.add(group)
            texts.add(normalized)
            rows[row_id] = {
                "id": group,
                "group_id": group,
                "dataset": dataset,
                "revision": release["revision"],
                "source_id": source_id,
                "source_row_id": row_id,
                "source_split": source_split,
                "stratum": stratum,
                "split": split,
                "language": "en",
                **payload,
            }
            if split == "development":
                rows[row_id]["rubric"] = development_rubric
                rows[row_id]["rubric_source"] = "halo-editorial-v1"
        missing = roles.keys() - rows.keys()
        if missing:
            raise ValueError(f"{dataset} is missing {len(missing)} frozen source rows")
        ordered_ids = roles if roles else rows
        development = []
        for key in ordered_ids:
            row = rows[key]
            split = row["split"]
            splits["controls" if split in CONTROL_SPLITS else split].append(row)
            if split == "development":
                development.append(row)
        splits["smoke"].extend(development[:8])
    return splits


def prepare(cache, out):
    splits = assemble(cache, json.loads(SELECTION.read_bytes()))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "prepared"
        staging.mkdir(mode=0o700)
        for split, rows in splits.items():
            write_jsonl(staging / f"{split}.jsonl", rows)
        digests = {p.name: file_sha256(p) for p in sorted(staging.iterdir())}
        if digests != FROZEN_SPLIT_SHA256:
            raise ValueError(f"rebuilt splits differ from the frozen {PROTOCOL} benchmark")
        manifest = {
            "protocol": PROTOCOL,
            "sources": {**SOURCES, **STORY_SOURCES, **PARENT_SOURCES},
            "selection_sha256": file_sha256(SELECTION),
            "counts": {name: dict(Counter(r["dataset"] for r in rows)) for name, rows in splits.items()},
            "human_controls": {
                split: dict(Counter(r["dataset"] for r in splits["controls"] if r["split"] == split))
                for split in CONTROL_SPLITS
            },
            "files_sha256": digests,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if not out.exists():
            try:
                staging.rename(out)
                return manifest
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
        if any(not (out / p.name).is_file() or file_sha256(out / p.name) != file_sha256(p) for p in staging.iterdir()):
            raise FileExistsError(f"{out} contains different benchmark files; choose a fresh directory")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="directory for benchmark JSONL files")
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path.home() / ".cache/halo-writing-eval",
        help="verified original releases, downloaded once on cache miss",
    )
    args = parser.parse_args()
    prepare(args.cache, args.out)
