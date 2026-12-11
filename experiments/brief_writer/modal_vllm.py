"""Run the Inkling Mini writer with a pinned vLLM image on Modal."""

import argparse
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from budget import (
    CENT,
    CPU,
    MEMORY,
    WRITER_ALLOWANCES,
    Receipts,
    attempts,
    authorize_worker,
    dispatch,
    key,
    rate,
    seconds,
    until,
)
from records import file_sha256
from writer_release import BASE, DEFAULT_MAX_NEW_TOKENS, REVISION, SHA256

APP = "halo-inkling-writing-v3-vllm"
ENVIRONMENT = "main"
ASSETS_VOLUME = "halo-inkling-writing-v3-assets"
RESULTS_VOLUME = "halo-inkling-writing-v3-results"
ASSETS = Path("/mnt/assets")
RESULTS = Path("/mnt/results")
BENCH = Path("/opt/halo-writing")
SNAPSHOT = Path("hf/hub") / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION
IMAGE = "vllm/vllm-openai@sha256:eaa63fd6ee3aac77f3158e80ed79ec425db3a53f7cd666bf1954e96abfaf19a7"
PILOT, SMOKE, DEVELOPMENT, IFEVAL = "vllm-pilot", "vllm-smoke", "vllm-development", "vllm-ifeval"
STAGES = {"pilot": PILOT, "smoke": SMOKE, "development": DEVELOPMENT, "ifeval": IFEVAL}
PROFILES = (1, 8, 16)
PILOT_BATCH_SIZE = 8
SMOKE_COUNT, DEVELOPMENT_COUNT = 24, 216
ASSIGNMENT_COUNTS = {PILOT: 2 * PILOT_BATCH_SIZE, SMOKE: SMOKE_COUNT, DEVELOPMENT: DEVELOPMENT_COUNT, IFEVAL: 541}
MIN_TOKENS_PER_SECOND = 100
DEVELOPMENT_MAX_NEW_TOKENS = 4096
DEVELOPMENT_PLAN = "/vllm-development-plan.json"
SOURCE_FILES = {
    "budget.py",
    "export_vllm.py",
    "generate.py",
    "generate_vllm.py",
    "ifeval.py",
    "journal.py",
    "modal_vllm.py",
    "prepare.py",
    "prompt-selection.json",
    "records.py",
    "run_state.py",
    "splits.py",
    "writer_release.py",
}
PROFILE_WORKER = """
import socket
import sys

from budget import until
from generate_vllm import main

with socket.socket(fileno=int(sys.argv[1])) as channel, until(float(sys.argv[2])):
    def commit():
        channel.sendall(b'c')
        if channel.recv(1) != b'a':
            raise RuntimeError('the volume commit was not confirmed')
    main(sys.argv[3:], commit=commit)
"""


def volume(name):
    import modal  # noqa: PLC0415 -- provider access stays out of help and CPU checks

    return modal.Volume.from_name(name, environment_name=ENVIRONMENT, create_if_missing=False, version=2)


def profile_dir(stage, profile):
    return Path(stage) / f"profile-{profile}"


def verify_writer_cache(root):
    receipt = json.loads((root / "ready.json").read_bytes())
    if receipt["models"].get(BASE) != REVISION:
        raise ValueError("the private asset cache lacks the pinned Mini snapshot")
    for filename, digest in SHA256.items():
        relative = SNAPSHOT / filename
        path = root / relative
        stat = path.stat()
        stamp = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest}
        if (stamp["size"] < 1024**2 or receipt["files"].get(str(relative)) != stamp) and file_sha256(path) != digest:
            raise ValueError(f"{relative} differs from its pinned SHA-256")


def call_status(call_id):
    import modal  # noqa: PLC0415 -- provider access stays out of help and CPU checks

    try:
        modal.FunctionCall.from_id(call_id).get(timeout=0)
    except modal.exception.OutputExpiredError:
        return {"status": "call_result_expired"}
    except (modal.exception.RemoteError, modal.exception.FunctionTimeoutError, modal.exception.InternalFailure) as exc:
        return {"status": "failed", "error": str(exc)}
    except TimeoutError:
        return {"status": "in_flight"}
    except Exception as exc:
        return {"status": "unconfirmed", "error": str(exc)}
    return {"status": "returned_without_completion_receipt"}


def read_metrics(receipts, stage, profile, completion):
    path = f"/{profile_dir(stage, profile)}/writer-metrics.json"
    body = b"".join(receipts.volume.read_file(path))
    if hashlib.sha256(body).hexdigest() != completion["metrics_sha256"][str(profile)]:
        raise ValueError(f"{path} differs from the completion receipt")
    return json.loads(body)


def forecast_development(metrics, remaining=DEVELOPMENT_COUNT):
    time_fields = ("load_seconds", "warmup_seconds", "generation_seconds", "journal_seconds", "wall_seconds")
    if (
        metrics.get("assigned") != SMOKE_COUNT
        or metrics.get("completed") != SMOKE_COUNT
        or any(
            type(metrics.get(k)) not in (int, float) or not math.isfinite(metrics[k]) or metrics[k] < 0
            for k in time_fields
        )
        or metrics["generation_seconds"] <= 0
        or type(metrics.get("generated_tokens")) is not int
        or metrics["generated_tokens"] <= 0
    ):
        raise ValueError("a complete, timed 24-prompt smoke profile is required")
    warm_rate = metrics["generated_tokens"] / metrics["generation_seconds"]
    if warm_rate < MIN_TOKENS_PER_SECOND:
        raise ValueError(f"smoke profile measured {warm_rate:.1f} output tokens/s, below {MIN_TOKENS_PER_SECOND}")
    fixed = metrics["load_seconds"] + metrics["warmup_seconds"]
    variable = max(metrics["wall_seconds"] - fixed, metrics["generation_seconds"] + metrics["journal_seconds"])
    extra_tokens = metrics.get("truncated_answers", 0) * (DEVELOPMENT_MAX_NEW_TOKENS - DEFAULT_MAX_NEW_TOKENS)
    estimate = math.ceil(1.25 * (fixed + remaining * (variable + extra_tokens / warm_rate) / SMOKE_COUNT))
    return {
        "observed_output_tokens_per_second": warm_rate,
        "estimated_gpu_seconds": estimate,
        "estimated_gpu_compute_usd": math.ceil(estimate * rate("gpu") / CENT) / 100,
    }


def admission(receipts, profile):
    if profile not in PROFILES:
        raise ValueError(f"unknown smoke profile {profile}")
    smoke = receipts.get(key(SMOKE, "gpu", "done"))
    if not smoke or smoke.get("image") != IMAGE:
        raise ValueError("development requires a completed vLLM smoke run on the pinned image")
    metrics = read_metrics(receipts, SMOKE, profile, smoke)
    estimate = forecast_development(metrics)
    if estimate["estimated_gpu_seconds"] > seconds(DEVELOPMENT, "gpu"):
        raise ValueError("the approved profile projects beyond the development GPU reservation")
    return {"profile": profile, "smoke_metrics_sha256": smoke["metrics_sha256"][str(profile)], **estimate}


def writer_args(stage, profile):
    args = [
        "--data",
        str(ASSETS / ("ifeval" if stage == IFEVAL else "data-v3")),
        "--suite",
        {DEVELOPMENT: "development", IFEVAL: "ifeval"}.get(stage, "smoke"),
        "--source",
        "all",
        "--out",
        str(RESULTS / profile_dir(stage, profile)),
        "--seed",
        "17",
        "--max-num-seqs",
        str(profile),
        "--model-path",
        str(ASSETS / SNAPSHOT),
        "--image-digest",
        IMAGE,
    ]
    if stage == PILOT:
        args.extend(("--pilot-batch-size", str(PILOT_BATCH_SIZE)))
    if stage == DEVELOPMENT:
        args.extend(("--max-new-tokens", str(DEVELOPMENT_MAX_NEW_TOKENS)))
    return args


def run_profile(stage, profile, deadline, commit):
    """Use a fresh CUDA process for the profile and commit chunks from the Modal worker."""
    parent, child = socket.socketpair()
    with (
        parent,
        child,
        subprocess.Popen(  # noqa: S603 -- arguments come from validated CLI options and pinned paths
            [sys.executable, "-c", PROFILE_WORKER, str(child.fileno()), str(deadline), *writer_args(stage, profile)],
            pass_fds=(child.fileno(),),
        ) as process,
    ):
        child.close()
        try:
            while notice := parent.recv(1):
                if notice != b"c":
                    raise ValueError("unexpected writer process notification")
                commit()
                parent.sendall(b"a")
            if process.wait() != 0:
                raise RuntimeError(f"vLLM profile {profile} exited with code {process.returncode}")
        finally:
            if process.poll() is None:
                process.kill()
    path = RESULTS / profile_dir(stage, profile) / "writer-metrics.json"
    metrics = json.loads(path.read_bytes())
    expected = ASSIGNMENT_COUNTS[stage]
    if metrics["assigned"] != expected or metrics["completed"] != expected:
        raise ValueError(f"profile {profile} did not complete all {expected} assignments")
    return file_sha256(path)


def run_stage(expected_stage, stage, token, deadline, attempt):
    entered_at = time.time()
    entered = time.monotonic()
    import modal  # noqa: PLC0415 -- GPU worker only
    from loguru import logger  # noqa: PLC0415 -- GPU worker only

    if stage != expected_stage:
        raise ValueError(f"{expected_stage} cannot run {stage}")
    with until(deadline):
        results = volume(RESULTS_VOLUME)
        receipts = Receipts(results)
        authorize_worker(receipts, stage, "gpu", token, deadline, modal.current_function_call_id(), attempt)
        if completed := receipts.get(key(stage, "gpu", "done")):
            return completed
        claim = receipts.get(key(stage, "gpu", "claim", attempt))
        dispatch_to_worker = max(0.0, entered_at - claim["started"])
        logger.opt(lazy=True).info(
            "{} worker entered {:.3f}s after dispatch", lambda: stage, lambda: dispatch_to_worker
        )
        os.chdir(BENCH)
        results.reload()
        started = time.monotonic()
        verify_writer_cache(ASSETS)
        assets_seconds = time.monotonic() - started
        logger.opt(lazy=True).info(
            "{} verified the mounted writer assets in {:.3f}s", lambda: stage, lambda: assets_seconds
        )
        profiles = {PILOT: (PILOT_BATCH_SIZE,), IFEVAL: (8,)}.get(stage, PROFILES)
        if stage == DEVELOPMENT:
            plan = receipts.get(DEVELOPMENT_PLAN)
            if not plan or plan != admission(receipts, plan["profile"]):
                raise ValueError("development requires an approved profile with matching smoke metrics")
            profiles = (plan["profile"],)
            progress = receipts.get(f"/{profile_dir(stage, profiles[0])}/writer-progress.json")
            remaining = DEVELOPMENT_COUNT - (progress["completed"] if progress else 0)
            smoke = receipts.get(key(SMOKE, "gpu", "done"))
            metrics = read_metrics(receipts, SMOKE, profiles[0], smoke)
            if (
                remaining
                and forecast_development(metrics, remaining)["estimated_gpu_seconds"] > deadline - time.time()
            ):
                raise TimeoutError("pending development chunks project beyond the fixed GPU deadline")
        started = time.monotonic()
        hashes = {str(profile): run_profile(stage, profile, deadline, results.commit) for profile in profiles}
        subprocess_seconds = time.monotonic() - started
        logger.opt(lazy=True).info(
            "{} writer subprocesses completed in {:.3f}s including startup", lambda: stage, lambda: subprocess_seconds
        )
        started = time.monotonic()
        completed = {"image": IMAGE, "finished": time.time(), "metrics_sha256": hashes}
        results.commit()
        finalization_seconds = time.monotonic() - started
        logger.opt(lazy=True).info("{} final volume commit took {:.3f}s", lambda: stage, lambda: finalization_seconds)
        completed["timing"] = {
            "dispatch_to_worker_seconds": dispatch_to_worker,
            "asset_verification_seconds": assets_seconds,
            "profile_subprocess_wall_seconds": subprocess_seconds,
            "final_volume_commit_seconds": finalization_seconds,
            "worker_wall_seconds_before_receipt": time.monotonic() - entered,
        }
        receipts.create(key(stage, "gpu", "done"), completed)
        return completed


def writer_pilot(stage, token, deadline, attempt):
    return run_stage(PILOT, stage, token, deadline, attempt)


def writer_smoke(stage, token, deadline, attempt):
    return run_stage(SMOKE, stage, token, deadline, attempt)


def writer_development(stage, token, deadline, attempt):
    expected = IFEVAL if stage == IFEVAL else DEVELOPMENT
    return run_stage(expected, stage, token, deadline, attempt)


def status(receipts, stage):
    history = attempts(receipts, stage, "gpu")
    complete = receipts.get(key(stage, "gpu", "done"))
    plan = receipts.get(DEVELOPMENT_PLAN) if stage == DEVELOPMENT else None
    profiles = {
        PILOT: (PILOT_BATCH_SIZE,),
        SMOKE: PROFILES,
        DEVELOPMENT: (plan["profile"],) if plan else (),
        IFEVAL: (8,),
    }[stage]
    result = {
        "stage": stage,
        "compute_cap_usd": WRITER_ALLOWANCES[stage]["total"] / 100,
        "deadline": history[-1]["deadline"] if history else None,
        "call_id": history[-1]["call_id"] if history else None,
        "profiles": {},
    }
    for profile in profiles:
        progress = receipts.get(f"/{profile_dir(stage, profile)}/writer-progress.json") or {}
        result["profiles"][profile] = read_metrics(receipts, stage, profile, complete) if complete else progress
    if complete:
        result["status"] = "complete"
        if "timing" in complete:
            result["timing"] = complete["timing"]
    elif result["call_id"]:
        result.update(call_status(result["call_id"]))
    else:
        result["status"] = "submission_unconfirmed" if history else "unsubmitted"
    return result


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("pilot", help="run two private batches of eight prompts under the $3 compute cap")
    commands.add_parser("smoke", help="run the three private 24-prompt profiles under the $3 compute cap")
    development = commands.add_parser("development", help="run the approved profile on the frozen development split")
    development.add_argument("--profile", type=int, choices=PROFILES, required=True)
    development.add_argument("--approve-development", action="store_true", required=True)
    commands.add_parser("ifeval", help="run all 541 official IFEval prompts with greedy decoding")
    inspect = commands.add_parser("status", help="show private result progress and call status")
    inspect.add_argument("suite", choices=tuple(STAGES), default="smoke", nargs="?")
    options = parser.parse_args(argv)
    suite = options.suite if options.action == "status" else options.action
    stage = STAGES[suite]
    receipts = Receipts(volume(RESULTS_VOLUME))
    if options.action != "status":
        import modal  # noqa: PLC0415 -- explicit launch commands only

        ready = Receipts(volume(ASSETS_VOLUME)).get("/ready.json") or {}
        if ready.get("models", {}).get(BASE) != REVISION:
            parser.error("prepare the existing private asset cache before requesting GPU work")
        if stage == DEVELOPMENT:
            plan = admission(receipts, options.profile)
            if not receipts.create(DEVELOPMENT_PLAN, plan) and receipts.get(DEVELOPMENT_PLAN) != plan:
                parser.error("another development profile already owns this result directory")
        worker = "development" if stage == IFEVAL else suite
        function = modal.Function.from_name(APP, f"writer_{worker}", environment_name=ENVIRONMENT)
        dispatch(receipts, stage, "gpu", lambda *args: function.spawn(*args).object_id, poll=call_status)
    sys.stdout.write(json.dumps(status(receipts, stage), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli()
else:
    import modal

    app = modal.App(APP, include_source=False)
    image = (
        modal.Image.from_registry(IMAGE)
        .entrypoint([])
        .run_commands(
            'ln -sf "$(command -v python3)" /usr/local/bin/python',
            "python3 -m pip install --no-deps loguru==0.7.3",
            "python3 -c 'import loguru, vllm; print(loguru.__version__, vllm.__version__)'",
        )
        .env(
            {
                "PYTHONPATH": str(BENCH),
                "HF_HOME": str(ASSETS / "hf"),
                "HF_HUB_CACHE": str(ASSETS / "hf/hub"),
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "DO_NOT_TRACK": "1",
                "VLLM_NO_USAGE_STATS": "1",
            }
        )
        .add_local_dir(Path(__file__).parent, str(BENCH), ignore=lambda p: p.as_posix() not in SOURCE_FILES)
    )
    worker_args = {
        "image": image,
        "gpu": "RTX-PRO-6000",
        "cpu": CPU["gpu"],
        "memory": MEMORY["gpu"],
        "volumes": {ASSETS: volume(ASSETS_VOLUME).with_mount_options(read_only=True), RESULTS: volume(RESULTS_VOLUME)},
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "startup_timeout": 120,
        "retries": 0,
        "single_use_containers": True,
        "allow_pickle": False,
    }
    writer_pilot = app.function(timeout=seconds(PILOT, "gpu"), **worker_args)(writer_pilot)
    writer_smoke = app.function(timeout=seconds(SMOKE, "gpu"), **worker_args)(writer_smoke)
    writer_development = app.function(timeout=max(seconds(s, "gpu") for s in (DEVELOPMENT, IFEVAL)), **worker_args)(
        writer_development
    )
