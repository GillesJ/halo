"""Run one detector-transfer pilot with the shared budget ledger and W&B checkpoint verifier."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import wandb
from paper_control import ROOT, call, upload
from paper_metrics import confirm_checkpoint, private_project
from pull_training import VOLUME, download
from records import file_sha256, matched_answers, read_jsonl, write_json

APP = "halo-inkling-transfer-fit-15"
SCORES = "halo-inkling-transfer-15"


def stage(name, *args, timeout, rate=6, app=APP, retry=False):
    if not os.environ.get("MODAL_PROFILE") or "HALO_PAPER_PILOT_USD" not in os.environ:
        raise ValueError("set MODAL_PROFILE and the authorized cumulative pilot ceiling HALO_PAPER_PILOT_USD")
    return call(name, *args, timeout=timeout, rate=rate, application=app, pilot=True, retry=retry)


def run(arm, retry):
    path = Path("screened-pilot", "dpo-transfer-" + arm)
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    api = wandb.Api(timeout=30)
    entity = os.getenv("WANDB_ENTITY") or api.viewer.username
    private_project(api, entity)
    run_id = "inkling2-mini-transfer15-" + arm
    process = subprocess.Popen(
        [sys.executable, Path(__file__).with_name("paper_metrics.py"), path, "--run-id", run_id, "--watch-modal"]
    )
    try:
        fit = stage("fit", arm, timeout=1800, retry=retry)
    finally:
        if process.poll() is None:
            process.terminate()
        process.wait()
    if fit["steps"] != 32:
        raise ValueError("unexpected optimizer progress")
    checkpoint = path / "checkpoints/checkpoint-32"
    for name in (
        "request.json",
        "run.yaml",
        "trained.json",
        "metrics.json",
        "progress.json",
        "train.jsonl",
        "validation.jsonl",
    ):
        download(volume, path / name)
    for name in ("adapter_config.json", "trainer_state.json", "adapter_model.safetensors"):
        download(volume, checkpoint / name, fit["adapter_sha256"] if name == "adapter_model.safetensors" else None)
    state = ROOT / checkpoint / "trainer_state.json"
    from paper_metrics import sync  # noqa: PLC0415

    sync(state, run_id)
    url = confirm_checkpoint(state, run_id, api, entity)
    write_json(
        ROOT / path / "training-verification.json",
        {
            "wandb": url,
            "adapter": fit["adapter_sha256"],
            "optimizer_steps": fit["steps"],
            "history_sha256": file_sha256(state),
        },
    )
    stage("export", arm, timeout=1800, rate=1.5, retry=retry)
    predictions = stage("generate", arm, timeout=2400, retry=retry)
    local = download(volume, path / "development-17/answers.jsonl", predictions["answers_sha256"])
    download(volume, path / "development-17/writer-metrics.json")
    matched_answers(read_jsonl(ROOT / "iteration-15/data-v3/development.jsonl"), read_jsonl(local), 17)
    upload(volume, local, Path("iteration-15", arm, "answers.jsonl"))
    grades = stage("grade", arm, timeout=3600, retry=retry)
    scored = path / "development-17-scored"
    hashes = json.loads(download(volume, scored / "complete.json").read_bytes())["files"]
    if hashes["report.json"] != grades["report_sha256"] or hashes["answers.jsonl"] != predictions["answers_sha256"]:
        raise ValueError("grade receipt differs from the registered generation or report")
    for name in ("report.json", "instances.jsonl", "ballots.jsonl", "timing.json"):
        download(volume, scored / name, hashes[name])
    for detector in ("conpara", "binoculars"):
        receipt = stage("document_scores", detector, arm, timeout=2400, app=SCORES, retry=retry)
        download(volume, Path("iteration-15", arm, detector, "readings.jsonl"), receipt["sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=("random", "ranked"))
    cli.add_argument("--retry", action="store_true")
    args = cli.parse_args()
    run(args.arm, args.retry)
