"""Publish the writer's training rows on the Hub and restore the text the public copy withholds.

``build`` writes both stages' frozen rows with the text of sources that grant no right to republish replaced by a
digest of each row. ``restore`` refills that text from the pinned public sources and refuses any row or file that
differs from the trained one.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from final_panel import ARCHIVE_URL
from published_sources import fetch, litbench, pedrotti
from records import atomic_writer, file_sha256, read_jsonl, sha256_text, source_file, write_json
from shade_data import insert_sealed, verified
from shade_pool import story_candidates
from training_data import benchmark_overlap
from transfer_holdout import ARCHIVE

HERE = Path(__file__).parent
PUBLISHED_SPLITS = HERE / "published-splits.sha256"
CAPPED_PROTOCOL = HERE / "capped-reward-protocol.json"
# Each config's frozen split files under the private artifact root.
FROZEN = {
    "dpo-pairs": (Path("paper/published/dpo-pedrotti/full"), ("train", "validation")),
    "grpo-prompts": (Path("iteration-19a/pool"), ("train", "validation", "calibration")),
}
# XSum's BBC articles and control_mgt's generations carry no reuse licence; LitBench and WritingPrompts are Reddit posts.
WITHHELD = {
    "pedrotti": ("group_text", "prompt", "chosen", "rejected"),
    "litbench": ("group_text", "prompt", "chosen", "rejected"),
    "writingprompts": ("premise", "prompt"),
}
TEXT_FIELDS = ("group_text", "premise", "prompt", "chosen", "rejected")
RESTORE_FIELDS = ("withheld", "frozen_keys", "line_sha256")


def frozen_line(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False)


def committed_digests():
    """SHA-256 of each frozen split file, from the digests committed beside the code."""
    published = {name: digest for digest, name in map(str.split, PUBLISHED_SPLITS.read_text().splitlines())}
    pool = json.loads(CAPPED_PROTOCOL.read_bytes())["pool"]
    found = {("dpo-pairs", s): published[f"dpo-pedrotti/full/{s}.jsonl"] for s in FROZEN["dpo-pairs"][1]}
    found.update({("grpo-prompts", s): pool[f"{s}_sha256"] for s in FROZEN["grpo-prompts"][1]})
    return found


def withheld_row(row):
    """``row`` with its source's withheld text set to ``None`` and what ``rebuilt_lines`` needs to refill it."""
    fields = [k for k in row if k in WITHHELD.get(row["dataset"], ())]
    public = {k: None if k in fields else v for k, v in row.items()}
    return {**public, "withheld": fields, "frozen_keys": list(row), "line_sha256": sha256_text(frozen_line(row))}


def public_tables(splits):
    """Each split's withheld rows as an Arrow table, all of one schema so the Hub reads one per config; a column no
    row fills is typed as text."""
    rows = {name: [withheld_row(r) for r in split] for name, split in splits.items()}
    columns = [*dict.fromkeys(k for split in splits.values() for r in split for k in r), *RESTORE_FIELDS]
    rows = {name: [{k: r.get(k) for k in columns} for r in split] for name, split in rows.items()}
    schema = pa.Table.from_pylist([r for split in rows.values() for r in split]).schema
    schema = pa.schema([pa.field(f.name, pa.string()) if pa.types.is_null(f.type) else f for f in schema])
    return {name: pa.Table.from_pylist(split, schema=schema) for name, split in rows.items()}


def rebuilt_lines(rows, sources):
    """The frozen JSONL lines of public ``rows`` (dicts), withheld text taken from ``sources`` (dataset to id to source row).

    Raises when a source lacks a row or a rebuilt line differs from the digest recorded at release."""
    for row in rows:
        source = {}
        if row["withheld"]:
            source = sources.get(row["dataset"], {}).get(row["id"])
            if source is None:
                raise ValueError(f"{row['id']} is not in the pinned {row['dataset']} source")
        frozen = {k: source[k] if k in row["withheld"] else row[k] for k in row["frozen_keys"]}
        line = frozen_line(frozen)
        if sha256_text(line) != row["line_sha256"]:
            raise ValueError(f"{row['id']}: the rebuilt row differs from the trained one; check the source's pin")
        yield line


def write_verified(path, lines, digest):
    """Write ``lines`` as JSONL at ``path`` only if the file's SHA-256 is ``digest``; raises otherwise."""
    data = "".join(line + "\n" for line in lines)
    if sha256_text(data) != digest:
        raise ValueError(f"{path.name} would differ from the trained split {digest}")
    with atomic_writer(path) as file:
        file.write(data)


def eval_matches(root, rows):
    """IDs of ``rows`` with a text that exactly or nearly matches the evaluation: the benchmark suites, the sealed
    final panel's premises and stories, and plan 19a's copy panel (``training_data.Overlap``'s 5-gram rule)."""
    previous = root / "iteration-15"
    index = benchmark_overlap(previous / "data-v3")
    insert_sealed(index, previous)
    copy_panel = json.loads(CAPPED_PROTOCOL.read_bytes())["pool"]["copy-panel_sha256"]
    panel = verified(root / FROZEN["grpo-prompts"][0] / "copy-panel.jsonl", copy_panel)
    for row in read_jsonl(panel):
        index.check(row["prompt"], insert=True)
    return [r["id"] for r in rows if any(index.check(r[k]) for k in TEXT_FIELDS if isinstance(r.get(k), str))]


def build(root, out):
    """Write the public layout of both stages under ``out`` and return its manifest.

    Raises when a frozen split differs from its committed digest, when the DPO run's request names another split, or
    when a training text matches the evaluation."""
    digests = committed_digests()
    request = json.loads((root / "full/dpo-pedrotti/request.json").read_bytes())
    splits_json = root / FROZEN["dpo-pairs"][0] / "splits.json"
    if request["splits_sha256"] != file_sha256(splits_json):
        raise ValueError("the DPO run's request names another frozen split")
    manifest = {"configs": {}}
    checked = []
    for config, (folder, names) in FROZEN.items():
        splits = {s: read_jsonl(verified(root / folder / f"{s}.jsonl", digests[config, s])) for s in names}
        checked += [r for rows in splits.values() for r in rows]
        if config == "dpo-pairs" and request["groups"] != [r["id"] for r in splits["train"]]:
            raise ValueError("the DPO run trained on other rows than the frozen split")
        (out / config).mkdir(parents=True, exist_ok=True)
        for name, table in public_tables(splits).items():
            pq.write_table(table, out / config / f"{name}.parquet")
        manifest["configs"][config] = {
            s: {
                "rows": len(rows),
                "by_dataset": dict(Counter(r["dataset"] for r in rows)),
                "withheld_rows": sum(r["dataset"] in WITHHELD for r in rows),
                "frozen_sha256": digests[config, s],
            }
            for s, rows in splits.items()
        }
    matches = eval_matches(root, checked)
    if matches:
        raise ValueError(f"{len(matches)} training rows match the evaluation, first {matches[0]}")
    manifest["eval_overlap"] = {"rows_checked": len(checked), "matches": 0}
    write_json(out / "manifest.json", manifest)
    return manifest


def restore(dataset, sources, out):
    """Rebuild every frozen split under ``out`` from the public ``dataset`` folder and the pinned sources, downloaded
    into ``sources`` when absent. Raises on a source that differs from its pin or a row or file that differs from the
    trained one."""
    digests = committed_digests()
    fetch(sources)
    archive = source_file(sources, {"filename": "writingPrompts.tar.gz", "url": ARCHIVE_URL, "sha256": ARCHIVE})
    readers = {
        "pedrotti": lambda: pedrotti(sources),
        "litbench": lambda: litbench(sources),
        "writingprompts": lambda: story_candidates(archive),
    }
    public = {key: pq.read_table(dataset / key[0] / f"{key[1]}.parquet").to_pylist() for key in digests}
    needed = {r["dataset"] for rows in public.values() for r in rows if r["withheld"]}
    texts = {name: {r["id"]: r for r in readers[name]()} for name in needed}
    for (config, split), rows in public.items():
        write_verified(out / config / f"{split}.jsonl", rebuilt_lines(rows, texts), digests[config, split])
    return {f"{c}/{s}": d for (c, s), d in digests.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    built = commands.add_parser("build", help="write the public layout from the frozen rows")
    built.add_argument("--root", type=Path, required=True, help="the private artifact root, out/inkling-writing-v1")
    built.add_argument("--out", type=Path, required=True)
    restored = commands.add_parser("restore", help="rebuild the trained rows from the public layout")
    restored.add_argument("--dataset", type=Path, required=True, help="a local copy of the Hub dataset")
    restored.add_argument("--sources", type=Path, required=True, help="cache for the pinned public sources")
    restored.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = build(args.root, args.out) if args.command == "build" else restore(args.dataset, args.sources, args.out)
    print(json.dumps(result, indent=2))  # noqa: T201
