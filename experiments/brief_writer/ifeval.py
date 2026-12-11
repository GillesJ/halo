# /// script
# requires-python = ">=3.12"
# dependencies = ["absl-py==2.3.1", "immutabledict==4.2.2", "langdetect==1.0.9", "nltk==3.9.2"]
# ///
"""Prepare IFEval for the Mini writer and grade it with Google's strict and loose checks."""

import argparse
import importlib
import json
import random
import shutil
import sys
from collections import Counter
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from records import atomic_writer, matched_answers, read_jsonl, sha256_text, source_file, write_jsonl

REVISION = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
BASE_URL = f"https://raw.githubusercontent.com/google-research/google-research/{REVISION}/instruction_following_eval"
INPUT = {
    "filename": "input_data.jsonl",
    "sha256": "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
    "url": f"{BASE_URL}/data/input_data.jsonl",
}
GRADER_FILES = {
    "evaluation_lib.py": "35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c",
    "instructions.py": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry.py": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_util.py": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
}
PUNKT = {
    "filename": "punkt_tab.zip",
    "sha256": "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106",
    "url": "https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/tokenizers/punkt_tab.zip",
}
GRADER_SEED = 0


def assignments(cache, *, local_files_only=False):
    if local_files_only and not (cache / INPUT["filename"]).is_file():
        raise ValueError("the pinned IFEval input file is missing from the cache")
    examples = read_jsonl(source_file(cache, INPUT))
    keys = [x["key"] for x in examples]
    if len(examples) != 541 or len(set(keys)) != 541:
        raise ValueError("the IFEval release must contain 541 distinct keys")
    return [
        {
            **x,
            "id": f"ifeval:{x['key']}",
            "group_id": f"ifeval:{x['key']}",
            "source_id": str(x["key"]),
            "dataset": "ifeval",
            "revision": REVISION,
            "source_split": "data/input_data.jsonl",
            "split": "holdout",
        }
        for x in examples
    ]


def grader_files(cache):
    return [
        source_file(cache, {"filename": name, "sha256": digest, "url": f"{BASE_URL}/{name}"})
        for name, digest in GRADER_FILES.items()
    ], source_file(cache, PUNKT)


@contextmanager
def official_grader(cache):
    import langdetect  # noqa: PLC0415 -- optional CPU grading environment
    import nltk  # noqa: PLC0415 -- optional CPU grading environment

    sources, tables = grader_files(cache)
    if "instruction_following_eval" in sys.modules:
        raise RuntimeError("run the pinned IFEval grader in a fresh Python process")
    with TemporaryDirectory() as work:
        # Import only the verified source files. The cache may contain unrelated Python or bytecode.
        package = Path(work) / "instruction_following_eval"
        package.mkdir()
        (package / "__init__.py").touch()
        for path in sources:
            shutil.copyfile(path, package / path.name)
        english = Path(work) / "tokenizers/punkt_tab/english"
        english.mkdir(parents=True)
        with ZipFile(tables) as archive:
            for name in ("collocations.tab", "sent_starters.txt", "abbrev_types.txt", "ortho_context.tab"):
                (english / name).write_bytes(archive.read(f"punkt_tab/english/{name}"))
        rng = random.getstate()
        language_seed = langdetect.DetectorFactory.seed
        langdetect.DetectorFactory.seed = GRADER_SEED
        nltk.data.path.insert(0, work)
        sys.path.insert(0, work)
        try:
            yield importlib.import_module("instruction_following_eval.evaluation_lib")
        finally:
            for name in tuple(sys.modules):
                if name == "instruction_following_eval" or name.startswith("instruction_following_eval."):
                    del sys.modules[name]
            sys.path.remove(work)
            nltk.data.path.remove(work)
            langdetect.DetectorFactory.seed = language_seed
            random.setstate(rng)


def summarize(rows):
    n = len(rows)
    passed = sum(r["strict_pass"] for r in rows)
    loose_passed = sum(r["loose_pass"] for r in rows)
    instructions = sum(len(r["instruction_id_list"]) for r in rows)
    strict_instructions = sum(sum(r["checks"]) for r in rows)
    loose_instructions = sum(sum(r["loose_checks"]) for r in rows)
    complete_passed = sum(r["strict_pass"] and r["status"] == "ok" for r in rows)
    return {
        "assigned": n,
        "strict_passed": passed,
        "strict_prompt_accuracy": passed / n,
        "loose_passed": loose_passed,
        "loose_prompt_accuracy": loose_passed / n,
        "instructions_assigned": instructions,
        "strict_instructions_passed": strict_instructions,
        "strict_instruction_accuracy": strict_instructions / instructions,
        "loose_instructions_passed": loose_instructions,
        "loose_instruction_accuracy": loose_instructions / instructions,
        "complete_strict_passed": complete_passed,
        "complete_strict_prompt_accuracy": complete_passed / n,
        "completion_statuses": dict(Counter(r["status"] for r in rows)),
        "failed_constraints": dict(
            Counter(
                name
                for r in rows
                for name, passed in zip(r["instruction_id_list"], r["checks"], strict=True)
                if not passed
            )
        ),
    }


def grade(prompts, answers, seed, grader):
    saved_ids = {row["id"] for row in answers}
    available = [p for p in prompts if p["id"] in saved_ids]
    saved = {r["id"]: r for r in matched_answers(available, answers, seed)}
    settings = answers[0]["settings"]
    if settings.get("sampling", {}).get("do_sample") is not False:
        raise ValueError("IFEval requires answers generated with --greedy")
    rows = []
    for prompt in prompts:
        key = prompt["id"]
        row = saved.get(key)
        text = row["text"] if row is not None else ""
        example = grader.InputExample(
            **{field: prompt[field] for field in ("key", "prompt", "instruction_id_list", "kwargs")}
        )
        responses = {prompt["prompt"]: text}
        grader_seed = f"ifeval/{GRADER_SEED}/{key}"
        random.seed(grader_seed)
        strict = grader.test_instruction_following_strict(example, responses)
        random.seed(grader_seed)
        loose = grader.test_instruction_following_loose(example, responses)
        rows.append(
            {
                "id": key,
                "dataset": "ifeval",
                "revision": REVISION,
                "source_id": prompt["source_id"],
                "source_split": prompt["source_split"],
                "split": prompt["split"],
                "status": row["status"] if row is not None else "missing_answer",
                "text_sha256": sha256_text(text) if row is not None else None,
                "instruction_id_list": example.instruction_id_list,
                "kwargs": example.kwargs,
                "checks": strict.follow_instruction_list,
                "strict_pass": strict.follow_all_instructions,
                "loose_checks": loose.follow_instruction_list,
                "loose_pass": loose.follow_all_instructions,
            }
        )
    return {
        "revision": REVISION,
        "data_sha256": INPUT["sha256"],
        "settings": settings,
        "generation_seed": seed,
        "grader_seed": GRADER_SEED,
        "overall": summarize(rows),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    build = subs.add_parser("prepare", help="download and verify the data and official grader")
    build.add_argument("--out", type=Path, required=True, help="directory for ifeval-full.jsonl")
    score = subs.add_parser("grade", help="score saved greedy answers in the pinned CPU environment")
    score.add_argument("--suite", choices=["full"], default="full", help="the complete Google evaluation set")
    score.add_argument("--answers", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True, help="report JSON file with per-assignment checks")
    score.add_argument("--seed", type=int, default=17)
    for sub in (build, score):
        sub.add_argument("--cache", type=Path, default=Path.home() / ".cache/halo-writing-eval/ifeval")
    args = parser.parse_args()
    if args.action == "prepare":
        if (args.out / "ifeval-development.jsonl").exists():
            raise ValueError("retired ifeval-development.jsonl exists here. Use a fresh --out directory")
        grader_files(args.cache)
        write_jsonl(args.out / "ifeval-full.jsonl", assignments(args.cache))
        return
    if args.out.resolve() == args.answers.resolve():
        raise ValueError("choose a separate file for the IFEval report")
    with official_grader(args.cache) as grader:
        report = grade(assignments(args.cache), read_jsonl(args.answers), args.seed, grader)
    report["grader_packages"] = {name: version(name) for name in ("absl-py", "immutabledict", "langdetect", "nltk")}
    with atomic_writer(args.out) as file:
        json.dump(report, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
