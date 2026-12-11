"""Submit paper-scale intake, fit and evaluation calls to Modal, each reserved in a local compute ledger and
reattachable by its recorded call ID."""

import argparse
import fcntl
import io
import json
import math
import os
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import modal
from paper_collection import (
    GENRES,
    INTAKES,
    PAPER_METHODS,
    PUBLISHED_METHODS,
    SPLIT_TARGETS,
    bulk_ready,
    published_counts,
    published_splits,
    shard_folder,
    split_folder,
    verified_pilot,
    verify_published_pilot,
)
from records import file_sha256, json_digest, write_json
from training_control import spawn_stage

ROOT = Path("out/inkling-writing-v1")
APP = "halo-inkling-paper-dpo"
HERE = Path(__file__).resolve().parent


def monitored_fit(size, retry, method="dpo-paper"):
    import wandb  # noqa: PLC0415
    from paper_metrics import confirm_checkpoint, private_project  # noqa: PLC0415

    if method in PUBLISHED_METHODS:
        part = split_folder(Path(), size, method)
        published_splits(ROOT / part, method, size)
        volume = modal.Volume.from_name("halo-inkling-writing-v3-results", environment_name="main")
        if size == "full":
            verify_published_pilot(ROOT, method)
            comparison = Path("screened-pilot", method, "comparison/comparison.json")
            upload(volume, ROOT / comparison, comparison)
        for name in ("train.jsonl", "validation.jsonl", "splits.json"):
            upload(volume, ROOT / part / name, part / name)
    elif size == "full":
        verified_pilot(ROOT)
    api = wandb.Api(timeout=15)
    entity = os.getenv("WANDB_ENTITY") or api.viewer.username
    private_project(api, entity)
    folder = Path(size, method)
    run_id = f"inkling2-mini-paper-v1-{size}"
    if method == "dpo-paper-ld":
        run_id += "-ld"
    elif method in PUBLISHED_METHODS:
        run_id += "-" + method
    relay = subprocess.Popen([sys.executable, HERE / "paper_metrics.py", folder, "--run-id", run_id, "--watch-modal"])
    try:
        previous = 0
        while True:
            args = (size, previous, method) if method != "dpo-paper" else (size, previous)
            value = call("fit", *args, timeout=3600, rate=6, pilot=size != "full", retry=retry)
            if not value.get("partial"):
                break
            if value["step"] <= previous:
                raise RuntimeError("paper fit made no checkpoint progress")
            previous = value["step"]
        with suppress(subprocess.TimeoutExpired):
            relay.wait(timeout=30)
    finally:
        if relay.poll() is None:
            relay.terminate()
        relay.wait()
    subprocess.run([sys.executable, HERE / "pull_training.py", size, method, "adapter"], check=True)
    state = ROOT / folder / "checkpoints" / f"checkpoint-{value['steps']}" / "trainer_state.json"
    return {**value, "wandb_checkpoint": confirm_checkpoint(state, run_id, api, entity)}


def upload(volume, local, relative):
    data = local.read_bytes()
    target = "/training-v1/" + relative.as_posix()
    try:
        existing = b"".join(volume.read_file(target))
    except FileNotFoundError:
        try:
            with volume.batch_upload() as batch:
                batch.put_file(io.BytesIO(data), target)
            return
        except (FileExistsError, modal.exception.AlreadyExistsError, modal.exception.InvalidError) as error:
            # Volume v2 can report a racing create as InvalidError. Accept only the exact published bytes.
            try:
                existing = b"".join(volume.read_file(target))
            except FileNotFoundError:
                raise error from None
    if data != existing:
        raise ValueError(f"refusing to replace different private data at {target}")


def reserve_pilot(receipt, info, ceiling):
    with (receipt.parent / "reservations.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = [json.loads(p.read_bytes()) for p in receipt.parent.glob("*.json")]
        spent = sum(r.get("charge_upper_usd", r["reserved_usd"]) for r in entries if r.get("pilot", True))
        if not math.isfinite(ceiling) or spent + info["reserved_usd"] > ceiling:
            raise ValueError(
                f"pilot allowance USD {ceiling:.2f}: used/reserved {spent:.2f}, requested {info['reserved_usd']:.2f}"
            )
        write_json(receipt, info)


def call(stage, *args, timeout, rate, application=APP, pilot=False, retry=False):
    """Record the call ID before waiting so a disconnected local client can reattach."""
    key = json_digest([application, stage, *args])
    receipt = ROOT / "paper/calls" / (key + ".json")
    if receipt.exists():
        info = json.loads(receipt.read_bytes())
        if info["state"] == "done":
            return info["result"]
        if not info.get("call_id"):
            raise RuntimeError(f"lookup incomplete submission in Modal before retrying {receipt}")
        job = modal.FunctionCall.from_id(info["call_id"])
        if retry:
            graph = job.get_call_graph()
            if graph and graph[0].status.name in {"FAILURE", "INIT_FAILURE", "TERMINATED", "TIMEOUT"}:
                # The graph can show a failed container while Modal is still running the same input.
                try:
                    job.get(timeout=0)
                except TimeoutError:
                    pass
                except (
                    modal.exception.RemoteError,
                    modal.exception.FunctionTimeoutError,
                    modal.exception.InternalFailure,
                ):
                    info.update(state="failed", terminal_status=graph[0].status.name)
                    write_json(receipt, info)
                    receipt.rename(receipt.with_suffix(f".{job.object_id}.json"))
    if not receipt.exists():
        info = {
            "stage": stage,
            "args": list(args),
            "started": time.time(),
            "state": "submitting",
            "reserved_usd": (timeout + 300) * rate / 3600,
            "pilot": pilot,
            "app": application,
        }
        if pilot:
            previous_spend = sum(r["charge_upper"] for r in json.loads((ROOT / "compute.json").read_bytes()))
            ceiling = float(os.environ.get("HALO_PAPER_PILOT_USD", max(0, 50 - previous_spend)))
            reserve_pilot(receipt, info, ceiling)
        else:
            write_json(receipt, info)
        job = spawn_stage(application, stage, args, timeout)
        info.update(state="running", call_id=job.object_id)
        write_json(receipt, info)
        print(f"{stage} {job.object_id} | reserve USD {info['reserved_usd']:.2f}", flush=True)  # noqa: T201
    value = job.get()
    elapsed = time.time() - info["started"]
    info.update(
        state="done",
        result=value,
        observed_wall_seconds=elapsed,
        charge_upper_usd=min(info["reserved_usd"], (elapsed + 300) * rate / 3600),
    )
    write_json(receipt, info)
    return value


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["collect", "yield-report", "estimate", "bulk", "freeze", "fit", "evaluate"])
    cli.add_argument("--genre", choices=(*GENRES, "mixed"))
    cli.add_argument("--intake", choices=INTAKES, default="intake")
    cli.add_argument("--shard", type=int, default=0)
    cli.add_argument("--size", choices=SPLIT_TARGETS)
    cli.add_argument("--method", choices=PAPER_METHODS)
    cli.add_argument("--retry", action="store_true", help="retry a confirmed terminal Modal failure")
    cli.add_argument("--baseline", type=Path, help="scored vanilla writer folder that evaluate compares against")
    cli.add_argument("--ifeval-cache", type=Path, default=ROOT / "ifeval-cache")
    args = cli.parse_args()
    fitting = args.stage in ("fit", "evaluate")
    if args.method is None:
        args.method = "dpo-published-mix" if fitting else "dpo-paper"
    if args.size is None:
        args.size = "screened-pilot" if fitting and args.method in PUBLISHED_METHODS else "pilot"
    if args.method in PUBLISHED_METHODS:
        if not fitting:
            cli.error("published data is prepared locally with published_pairs.py")
        try:
            published_counts(args.method, args.size)
        except ValueError as error:
            cli.error(str(error))
    if not os.getenv("MODAL_PROFILE"):
        cli.error("set MODAL_PROFILE to the Modal profile whose workspace holds the results volume")
    if args.stage == "evaluate" and args.baseline is None:
        cli.error("evaluate requires --baseline")
    if args.method == "dpo-paper-ld" and (args.size != "screened-pilot" or args.stage not in ("fit", "evaluate")):
        cli.error("dpo-paper-ld uses fit or evaluate on the existing screened-pilot split")
    (ROOT / "paper/calls").mkdir(parents=True, exist_ok=True)
    suffix = "" if args.intake == "intake" else "-" + args.intake
    if args.stage == "evaluate" and args.size == "screened-pilot" and args.method in PUBLISHED_METHODS:
        # Development arms own separate outputs and call receipts. Full evaluations share the finalist lock.
        suffix = "-" + args.method
    with (ROOT / "paper/calls" / f"{args.stage}-{args.genre}-{args.shard}-{args.size}{suffix}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.stage == "collect":
            if args.genre is None or args.shard < 0:
                cli.error("collect requires --genre and a nonnegative shard")
            part = shard_folder(Path(), args.genre, args.shard, args.intake)
            if args.shard:
                bulk_ready(ROOT)
            vol = modal.Volume.from_name("halo-inkling-writing-v3-results", environment_name="main")
            for path in (part.parents[1] / "inventory.json", part / "source.json", part / "assignments.jsonl"):
                upload(vol, ROOT / path, path)
            timing = {}
            for worker, arguments, seconds, hourly, metric in (
                (
                    "draw",
                    (args.genre, args.shard, file_sha256(ROOT / part / "assignments.jsonl")),
                    2400,
                    6,
                    "draw_seconds",
                ),
                ("screen", (args.genre, args.shard), 3600, 1.5, "screen_seconds"),
                ("grade_pairs", (args.genre, args.shard), 2400, 6, "grade_seconds"),
            ):
                if args.intake != "intake":
                    arguments = (*arguments, args.intake)
                value = call(worker, *arguments, timeout=seconds, rate=hourly, pilot=args.shard == 0, retry=args.retry)
                receipt = ROOT / "paper/calls" / (json_digest([APP, worker, *arguments]) + ".json")
                timing[metric] = json.loads(receipt.read_bytes())["observed_wall_seconds"]
            write_json(ROOT / part / "timing.json", timing)
            upload(vol, ROOT / part / "timing.json", part / "timing.json")
            from pull_training import download  # noqa: PLC0415

            draw = json.loads(download(vol, part / "draws-receipt.json").read_bytes())
            for name, digest in (
                ("audit.json", None),
                ("selection.json", None),
                ("source-audit.jsonl", None),
                ("draws.jsonl", draw["draws_sha256"]),
                ("prose-input.jsonl", value["inputs_sha256"]),
                ("train-pairs.jsonl", value["pairs_sha256"]),
                ("prose-ratings.jsonl", value["ratings_sha256"]),
            ):
                download(vol, part / name, digest)
        elif args.stage == "yield-report":
            sources = sorted((ROOT / "paper").glob("*/*/0/timing.json"))
            digest = json_digest(
                [
                    file_sha256(HERE / "writing_requests.py"),
                    [(p.relative_to(ROOT).as_posix(), file_sha256(p)) for p in sources],
                ]
            )
            value = call("yield_report", digest, timeout=120, rate=1.5, pilot=True, retry=args.retry)
            write_json(ROOT / "paper/calibration.json", value)
        elif args.stage == "freeze":
            value = call("freeze", args.size, timeout=2400, rate=1.5, pilot=args.size != "full", retry=args.retry)
        elif args.stage in ("estimate", "bulk"):
            from paper_bulk import build  # noqa: PLC0415

            if args.size != "full":
                cli.error(f"{args.stage} requires --size full")
            value = build(ROOT, call, args.retry, estimate_only=args.stage == "estimate")
        elif args.stage == "fit":
            value = monitored_fit(args.size, args.retry, args.method)
        else:
            from paper_evaluation import evaluate  # noqa: PLC0415

            if args.size == "pilot":
                cli.error("evaluate requires a screened-pilot or full fit")
            value = evaluate(
                ROOT, args.baseline, args.ifeval_cache, call, size=args.size, candidate=args.method, retry=args.retry
            )
        print(json.dumps(value, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
