"""Download a trained adapter and its recipe, or a complete saved evaluation, from the Modal results volume."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import modal
from paper_collection import PAPER_METHODS, split_folder
from records import file_sha256

LOCAL = Path("out/inkling-writing-v1")
VOLUME = "halo-inkling-writing-v3-results"


def download(volume, path, digest=None):
    target = LOCAL / path
    if digest and target.is_file() and file_sha256(target) == digest:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            checksum = hashlib.sha256()
            for chunk in volume.read_file("/training-v1/" + path.as_posix()):
                checksum.update(chunk)
                file.write(chunk)
            file.close()
            if digest and checksum.hexdigest() != digest:
                raise ValueError(f"{path} differs from its receipt")
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=["pilot", "screened-pilot", "full"])
    parser.add_argument(
        "method", choices=["sft", "dpo", "dpo-base", "dpo-mage", "dpo-human", *PAPER_METHODS, "vanilla"]
    )
    parser.add_argument("artifact", choices=["adapter", "smoke", "development", "holdout", "ifeval"])
    parser.add_argument("--seed", type=int, choices=[17, 29, 43], default=17)
    parser.add_argument(
        "--predictions-only", action="store_true", help="retrieve and verify finished generation while grading runs"
    )
    args = parser.parse_args()
    if not os.environ.get("MODAL_PROFILE"):
        parser.error("set MODAL_PROFILE to the Modal profile whose workspace holds the results volume")
    if args.predictions_only and args.artifact == "adapter":
        parser.error("--predictions-only requires a benchmark suite")
    if args.method == "vanilla" and (args.size, args.artifact) != ("full", "holdout"):
        parser.error("the paired vanilla writer is available on the full holdout")
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    stage = Path(args.size, args.method)
    if args.artifact == "adapter":
        receipt = json.loads(download(volume, stage / "trained.json").read_bytes())
        checkpoint = stage / "checkpoints" / f"checkpoint-{receipt['steps']}"
        if "/mnt/results/training-v1/" + str(checkpoint) != receipt["checkpoint"]:
            raise ValueError("unexpected checkpoint location")
        for name in ("request.json", "run.yaml", "train.jsonl", "progress.json", "checkpoints/log/run.log"):
            download(volume, stage / name)
        for name in ("trainer_state.json", "adapter_config.json", "adapter_model.safetensors"):
            download(
                volume, checkpoint / name, receipt["adapter_sha256"] if name == "adapter_model.safetensors" else None
            )
        if args.method in PAPER_METHODS:
            for name in ("metrics.json", "validation.jsonl"):
                download(volume, stage / name)
            request = json.loads((LOCAL / stage / "request.json").read_bytes())
            part = split_folder(Path(), args.size, args.method)
            splits = json.loads(download(volume, part / "splits.json", request["splits_sha256"]).read_bytes())
            for split, digest in splits["hashes"].items():
                download(volume, part / (split + ".jsonl"), digest)
        elif args.method == "dpo-human":
            request = json.loads((LOCAL / stage / "request.json").read_bytes())
            folder = Path(request["preference_folder"])
            if folder.as_posix() not in (
                "full/human-preferences",
                "full/human-preferences/helpsteer2",
                "full/human-preferences/derived",
            ):
                raise ValueError("unexpected training preference folder")
            summary = json.loads(
                download(volume, folder / "selection.json", request["preference_selection_sha256"]).read_bytes()
            )
            for name, key in (
                ("train-pairs.jsonl", "pairs_sha256"),
                ("prose-input.jsonl", "inputs_sha256"),
                ("prose-ratings.jsonl", "ratings_sha256"),
            ):
                download(volume, folder / name, summary[key])
        elif args.method != "sft":
            for name in ("pair-selection.json", "ratings.jsonl", "pairs.jsonl", "draws.jsonl"):
                download(volume, stage.parent / name)
            if "supplement" in json.loads((LOCAL / stage.parent / "pair-selection.json").read_bytes()):
                for name in ("initial-pair-selection.json", "extra/ratings.jsonl", "extra/draws.jsonl"):
                    download(volume, stage.parent / name)
            if args.method == "dpo-mage":
                audit = json.loads(download(volume, stage.parent / "mage-pairs/audit.json").read_bytes())
                download(volume, stage.parent / "mage-pairs/pairs.jsonl", audit["output_sha256"])
    else:
        raw = stage / f"{args.artifact}-{args.seed}"
        metrics = json.loads(download(volume, raw / "writer-metrics.json").read_bytes())
        download(volume, raw / "answers.jsonl", metrics["answers_sha256"])
        if args.artifact != "ifeval" and not args.predictions_only:
            scored = stage / f"{raw.name}-scored"
            manifest = json.loads(download(volume, scored / "complete.json").read_bytes())
            for name, digest in manifest["files"].items():
                if Path(name).name != name:
                    raise ValueError("unexpected report filename")
                download(volume, scored / name, digest)
            report = json.loads((LOCAL / scored / "report.json").read_bytes())
            if report["run"]["answers_sha256"] != metrics["answers_sha256"]:
                raise ValueError("scoring did not use the generated answers")


if __name__ == "__main__":
    main()
