"""Modal stages of the paper-scale Inkling DPO experiment: draft, screen, grade, freeze and fit."""

import json
from pathlib import Path

import modal
from modal_train import opts, results, serving, train

app = modal.App("halo-inkling-paper-dpo", include_source=False)
ROOT = Path("/mnt/results/training-v1")
ASSETS = Path("/mnt/assets")
GPU = {**opts, "max_containers": 2}
CPU = {**opts, "gpu": None, "max_containers": 2}


def folder_for(genre, shard, intake):
    from paper_collection import bulk_ready, shard_folder  # noqa: PLC0415

    folder = shard_folder(ROOT, genre, shard, intake)
    if shard:
        bulk_ready(ROOT)
    return folder


@app.function(**{**GPU, "image": serving}, timeout=2400)
def draw(genre: str, shard: int, digest: str, intake: str = "intake"):
    from policy_draws import run  # noqa: PLC0415

    results.reload()
    folder = folder_for(genre, shard, intake)
    return run(folder, ASSETS, digest, results.commit)


@app.function(**CPU, timeout=3600)
def screen(genre: str, shard: int, intake: str = "intake"):
    from paper_collection import screen as run_screen  # noqa: PLC0415

    results.reload()
    return run_screen(folder_for(genre, shard, intake), results.commit)


@app.function(**{**GPU, "image": serving}, timeout=2400)
def grade_pairs(genre: str, shard: int, intake: str = "intake"):
    from paper_collection import grade  # noqa: PLC0415

    results.reload()
    return grade(folder_for(genre, shard, intake), ASSETS, results.commit)


@app.function(**CPU, timeout=120)
def yield_report(input_digest: str = ""):
    from paper_collection import calibration  # noqa: PLC0415

    results.reload()
    report = calibration(ROOT, 6.0)
    results.commit()
    return report


@app.function(**opts, timeout=3600)
def fit(size: str, previous: int = 0, method: str = "dpo-paper"):
    from paper_collection import (  # noqa: PLC0415
        PAPER_METHODS,
        PUBLISHED_METHODS,
        published_counts,
        verify_published_pilot,
    )

    if size not in ("pilot", "screened-pilot", "full"):
        raise ValueError("unknown training partition")
    if method not in PAPER_METHODS or (method == "dpo-paper-ld" and size != "screened-pilot"):
        raise ValueError("unknown method for this training partition")
    if method in PUBLISHED_METHODS:
        published_counts(method, size)
        if size == "full":
            results.reload()
            verify_published_pilot(ROOT, method)
    elif size == "full":
        from paper_collection import verified_pilot  # noqa: PLC0415

        results.reload()
        verified_pilot(ROOT)
    return train(method, size)


@app.function(**CPU, timeout=2400)
def freeze(size: str, expected_digest: str = ""):
    from shutil import copyfile  # noqa: PLC0415
    from tempfile import TemporaryDirectory  # noqa: PLC0415

    from ifeval import assignments  # noqa: PLC0415
    from paper_collection import INTAKES, screened_pairs, selection_digest  # noqa: PLC0415
    from paper_data import InsufficientPairs, load_splits  # noqa: PLC0415
    from paper_data import freeze as freeze_pairs  # noqa: PLC0415
    from prose_screen import training_rows  # noqa: PLC0415
    from records import write_jsonl  # noqa: PLC0415
    from train_experiment import SNAPSHOT  # noqa: PLC0415
    from training_data import benchmark_overlap  # noqa: PLC0415
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    results.reload()
    if size not in ("pilot", "screened-pilot", "full"):
        raise ValueError("invalid split size")
    folder = ROOT / "paper" / size
    if (folder / "splits.json").exists():
        load_splits(folder, size)
        return json.loads((folder / "splits.json").read_bytes())
    if expected_digest and selection_digest(ROOT) != expected_digest:
        raise ValueError("the private and local collection inventories differ")
    seed_pairs = training_rows(ROOT / "full/human-preferences/derived", False)
    rows = [
        dict(
            r, label_source=("published_human_votes" if "individual_preference" in r else "previous_editorial_screen")
        )
        for r in seed_pairs
    ]
    for intake in INTAKES:
        for path in sorted((ROOT / "paper" / intake).glob("*/*/selection.json")):
            rows.extend(screened_pairs(path.parent))
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in ("development", "holdout", "controls"):
            copyfile(ASSETS / "data-v3" / (name + ".jsonl"), tmp / (name + ".jsonl"))
        write_jsonl(tmp / "ifeval-full.jsonl", assignments(ASSETS / "ifeval", local_files_only=True))
        try:
            freeze_pairs(
                rows,
                folder,
                size=size,
                tokenizer=PreTrainedTokenizerFast.from_pretrained(SNAPSHOT, local_files_only=True),
                overlap=benchmark_overlap(tmp),
            )
        except InsufficientPairs:
            if size == "full" and expected_digest:
                return json.loads((folder / "coverage.json").read_bytes())
            raise
        finally:
            results.commit()
    return json.loads((folder / "splits.json").read_bytes())
