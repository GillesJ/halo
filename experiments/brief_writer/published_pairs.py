"""Freeze published preference pairs for the matched Inkling runs without generating drafts."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from paper_collection import PUBLISHED_METHODS, published_counts, reserved_group
from published_sources import GOHUMANIZE, LIT_TEST, PARQUET, beemo, fetch, litbench, pedrotti
from records import file_sha256, read_jsonl, sha256_text, write_json, write_jsonl
from training_data import Overlap, benchmark_overlap
from transformers import PreTrainedTokenizerFast
from writer_release import SHA256


def collect(rows, protected, tokenizer):
    pools = {split: {} for split in ("train", "validation")}
    prompts = Overlap()
    chosen_groups = set()
    counts = Counter()
    seen_answers = set()
    # Protect every retained validation answer before examining potential training pairs.
    rows.sort(key=lambda r: (not reserved_group(r["group_id"]), sha256_text("published-17/" + r["id"])))
    for r in rows:
        source, group = r["dataset"], r["group_id"]
        counts[source + "/input"] += 1
        if group in chosen_groups:
            continue
        answers = (r["chosen"], r["rejected"])
        keys = [sha256_text(" ".join(a.casefold().split())) for a in answers]
        if (
            not all(any(c.isalnum() for c in a) for a in answers)
            or keys[0] == keys[1]
            or seen_answers.intersection(keys)
        ):
            continue
        title = r["group_text"]
        if prompts.check(title) or any(protected.check(t) for t in (title, r["prompt"], *answers)):
            continue
        dialogs = [[{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": a}] for a in answers]
        lengths = [
            tokenizer.apply_chat_template(d, tokenize=True, reasoning_effort="low", return_dict=False) for d in dialogs
        ]
        if any(not ids or len(ids) > 3072 or ids[-1] != tokenizer.eos_token_id for ids in lengths):
            counts[source + "/token_rejections"] += 1
            continue
        role = "validation" if reserved_group(group) else "train"
        r["dialog_tokens"] = [len(ids) for ids in lengths]
        pools[role].setdefault(source, []).append(r)
        chosen_groups.add(group)
        seen_answers.update(keys)
        prompts.check(title, insert=True)
        if role == "validation":
            for t in (title, *answers):
                protected.check(t, insert=True)
        counts[source + "/" + role] += 1
    return pools, counts


def freeze(pools, catalog, dest, method, size):
    counts = published_counts(method, size)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "split"
        folder.mkdir()
        hashes = {}
        for role, quotas in counts.items():
            selected = []
            for source, n in quotas.items():
                sample = pools[role][source][:n]
                if len(sample) != n:
                    raise ValueError(f"{method}/{size}/{role} has only {len(sample)} {source} groups, needs {n}")
                selected.extend(sample)
            path = folder / f"{role}.jsonl"
            write_jsonl(path, sorted(selected, key=lambda r: sha256_text("order-17/" + r["group_id"])))
            hashes[role] = file_sha256(path)
        manifest = {"method": method, "size": size, "counts": counts, "hashes": hashes, "catalog_sha256": catalog}
        write_json(folder / "splits.json", manifest)
        if dest.exists():
            if json.loads((dest / "splits.json").read_bytes()) != manifest or any(
                file_sha256(dest / f"{r}.jsonl") != h for r, h in hashes.items()
            ):
                raise ValueError(f"refusing to overwrite a different frozen partition at {dest}")
        else:
            folder.rename(dest)


def prepare(raw, benchmark, tokenizer_path, root):
    for name in ("config.json", "chat_template.jinja", "tokenizer_config.json", "tokenizer.json"):
        if file_sha256(tokenizer_path / name) != SHA256[name]:
            raise ValueError(f"{name} differs from the frozen Inkling 2 Mini release")
    fetch(raw)
    protected = benchmark_overlap(benchmark)
    edits = list(beemo(raw, protected))
    rows = [*pedrotti(raw), *litbench(raw), *edits]
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_path, local_files_only=True)
    pools, counts = collect(rows, protected, tokenizer)
    dest = root / "paper/published"
    # GoHumanize is a separate rewriting SFT task. Preserve the publisher's document split.
    rewrite = dest / "gohumanize"

    def document(r):
        return (r["source"], r["gutenberg_id"] if r["source"] == "gutenberg" else r["url"])

    doc_ids = {}
    for split in ("test", "train"):
        data = read_jsonl(raw / "GoHumanize" / f"{split}.jsonl")
        docs = {document(r) for r in data}
        doc_ids[split] = docs
        output = []
        for r in data:
            if split == "train" and document(r) in doc_ids["test"]:
                continue
            prompt = "Rewrite this passage while preserving its meaning.\n\n" + r["input"]
            if split == "train" and any(protected.check(t) for t in (r["input"], r["output"])):
                continue
            if split == "test":
                for t in (r["input"], r["output"]):
                    protected.check(t, insert=True)
            output.append(
                {
                    "source_id": r["id"],
                    "dataset": "gohumanize",
                    "revision": GOHUMANIZE,
                    "source_split": split,
                    "source_url": r["url"],
                    "title": r["title"],
                    "author": r["author"],
                    "source": r["source"],
                    "gutenberg_id": r["gutenberg_id"],
                    "generator": r["generator"],
                    "style": r["style"],
                    "license": "CC-BY-4.0",
                    "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": r["output"]}],
                }
            )
        write_jsonl(rewrite / f"{split}.jsonl", output)
        counts["gohumanize/" + split] = len(output)
    counts["gohumanize/shared_source_urls_or_titles"] = len(doc_ids["test"] & doc_ids["train"])
    for split, sets in pools.items():
        for source, data in sets.items():
            write_jsonl(dest / "pool" / f"{source}-{split}.jsonl", data)
    catalog = {
        **counts,
        "litbench_test_revision": LIT_TEST,
        "litbench_test_ids_sha256": file_sha256(raw / "LitBench-Test" / PARQUET),
    }
    write_json(dest / "coverage.json", catalog)
    for method in PUBLISHED_METHODS:
        for size in ("screened-pilot", "full"):
            if method == "dpo-published-edits" and size == "full":
                continue
            freeze(pools, file_sha256(dest / "coverage.json"), dest / method / size, method, size)
    return catalog


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("benchmark", type=Path)
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    print(json.dumps(prepare(args.raw, args.benchmark, args.tokenizer, args.root), indent=2))  # noqa: T201
