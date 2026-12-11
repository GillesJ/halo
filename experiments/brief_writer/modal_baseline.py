"""Submit or inspect the budgeted vanilla Inkling 2 Mini benchmark on Modal."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from budget import (
    ALLOWANCES,
    CPU,
    MEMORY,
    WRITER_ALLOWANCES,
    Receipts,
    attempts,
    authorize_worker,
    dispatch,
    forecast,
    key,
    seconds,
    until,
)
from records import file_sha256

APP = "halo-inkling-writing-v3"
ENVIRONMENT = "main"
ASSETS_VOLUME = APP + "-assets"
RESULTS_VOLUME = APP + "-results"
ASSETS = Path("/mnt/assets")
RESULTS = Path("/mnt/results")
BENCH = Path("/opt/halo-writing")
PILOT_RUN = RESULTS / "pilot"
SMOKE_RUN = RESULTS / "smoke"
DEV_RUN = RESULTS / "development"
SCORED_RUN = RESULTS / "vllm-development-scored"
SCORING, IFEVAL_GRADING = "vllm-scoring", "vllm-ifeval-grade"
WRITER_DEVELOPMENT, WRITER_IFEVAL = "vllm-development", "vllm-ifeval"
IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
SOURCE_FILES = {
    "assets.py",
    "budget.py",
    "critic.py",
    "detectors.py",
    "evaluate.py",
    "generate.py",
    "ifeval.py",
    "journal.py",
    "modal_baseline.py",
    "prepare.py",
    "prompt-selection.json",
    "quality.py",
    "records.py",
    "report.py",
    "run_state.py",
    "splits.py",
    "story.py",
    "transfer.py",
    "writer_release.py",
}


def volume(name, *, create=False):
    import modal  # noqa: PLC0415 -- the offline CLI help needs only Python

    return modal.Volume.from_name(name, environment_name=ENVIRONMENT, create_if_missing=create, version=2)


def spawn_named(function_name):
    import modal  # noqa: PLC0415

    function = modal.Function.from_name(APP, function_name, environment_name=ENVIRONMENT)
    return lambda stage, token, deadline, attempt: function.spawn(stage, token, deadline, attempt).object_id


def verify_cleaner(env=None):
    # A fresh interpreter sees the mounted target and checks the same distribution pins as the evaluator.
    probe = "from cleantext import clean; from detectors import require_mage_cleaner; require_mage_cleaner(); assert clean('hello') == 'hello'"
    subprocess.run([sys.executable, "-c", probe], env=env, check=True)


def prepare_cleaner():
    from detectors import MAGE_CLEANER_PACKAGES  # noqa: PLC0415 -- Halo image only

    target = ASSETS / "mage-python"
    if not target.is_dir():
        with TemporaryDirectory(dir=ASSETS) as tmp:
            packages = [f"{name}=={version}" for name, version in MAGE_CLEANER_PACKAGES.items()]
            built = Path(tmp) / "packages"
            subprocess.run(["uv", "pip", "install", "--no-deps", "--target", str(built), *packages], check=True)
            # Validate before publishing. Failed installs are disposable; successful targets are immutable.
            env = {**os.environ, "PYTHONPATH": str(built) + os.pathsep + os.environ.get("PYTHONPATH", "")}
            verify_cleaner(env)
            built.rename(target)
    verify_cleaner()


def cache_assets(stage, token, deadline, attempt):
    import modal  # noqa: PLC0415

    with until(deadline):
        receipts = Receipts(volume(RESULTS_VOLUME))
        authorize_worker(receipts, stage, "assets", token, deadline, modal.current_function_call_id(), attempt)
        if stage == IFEVAL_GRADING:
            if completed := receipts.get(key(stage, "assets", "done")):
                return completed
            results = volume(RESULTS_VOLUME)
            results.reload()
            started = time.monotonic()
            answers = sealed_writer_answers(receipts, WRITER_IFEVAL, 8, 541)
            report = grade_ifeval(answers)
            completed = {
                "finished": time.time(),
                "report_sha256": file_sha256(report),
                "wall_seconds": time.monotonic() - started,
            }
            results.commit()
            receipts.create(key(stage, "assets", "done"), completed)
            return completed
        if not receipts.get(key(stage, "assets", "done")):
            os.chdir(BENCH)
            from assets import prepare_assets, verify_assets  # noqa: PLC0415 -- CPU image only

            prepare_cleaner()
            asset_volume = volume(ASSETS_VOLUME)
            prepare_assets(ASSETS, commit=asset_volume.commit)
            verify_assets(ASSETS)
            asset_volume.commit()
            receipts.create(key(stage, "assets", "done"), {"finished": time.time()})
        return dispatch(receipts, stage, "gpu", spawn_named("evaluate_stage"))


def run_suite(suite, source, out, reuse, commit, *, answers=None):
    from evaluate import main as evaluate  # noqa: PLC0415 -- GPU image only

    args = [
        "--data",
        str(ASSETS / "data-v3"),
        "--cache",
        str(ASSETS / "sources"),
        "--suite",
        suite,
        "--source",
        source,
        "--seed",
        "17",
        "--out",
        str(out),
    ]
    if out.exists():
        args.append("--resume")
    if reuse is not None:
        args.extend(("--reuse-from", str(reuse)))
    if answers is not None:
        args.extend(("--answers", str(answers)))
    evaluate(args, commit=commit)


def projection(read_bytes, additional):
    sealed = json.loads(read_bytes("complete.json"))
    inputs = []
    for name in ("timing.json", "report.json"):
        body = read_bytes(name)
        if hashlib.sha256(body).hexdigest() != sealed["files"][name]:
            raise ValueError(f"{name} differs from its completion receipt")
        inputs.append(json.loads(body))
    timing, report = inputs
    return forecast(timing["phases"], report["datasets"], additional)


def check_time(prior, target, additional, deadline):
    if (target / "request.json").exists():
        return  # The attempt was admitted and may have journaled any fraction of the work.
    estimate = projection(lambda name: (prior / name).read_bytes(), additional)["estimated_gpu_seconds"]
    remaining = max(0, int(deadline - time.time()))
    if estimate > remaining:
        raise RuntimeError(
            f"{target.name} projects to {estimate}s for {additional} new assignments, with {remaining}s left"
        )


def sealed_writer_answers(receipts, stage, profile, expected):
    complete = receipts.get(key(stage, "gpu", "done")) or {}
    if profile not in (1, 8, 16) or str(profile) not in complete.get("metrics_sha256", {}):
        raise ValueError(f"scoring requires completed {stage} predictions")
    root = RESULTS / stage / f"profile-{profile}"
    metrics_path = root / "writer-metrics.json"
    if file_sha256(metrics_path) != complete["metrics_sha256"][str(profile)]:
        raise ValueError(f"{stage} writer metrics differ from the Modal receipt")
    metrics = json.loads(metrics_path.read_bytes())
    answers = root / "answers.jsonl"
    if metrics["assigned"] != expected or metrics["completed"] != expected:
        raise ValueError(f"{stage} does not have all {expected} assignments")
    if file_sha256(answers) != metrics["answers_sha256"]:
        raise ValueError(f"{stage} answers differ from the completed writer metrics")
    return answers


def grade_ifeval(answers):
    report = answers.with_name("report.json")
    subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--python",
            "3.12",
            "--script",
            str(BENCH / "ifeval.py"),
            "grade",
            "--cache",
            str(ASSETS / "ifeval"),
            "--answers",
            str(answers),
            "--out",
            str(report),
        ],
        check=True,
    )
    if json.loads(report.read_bytes())["overall"]["assigned"] != 541:
        raise ValueError("IFEval report does not cover all 541 prompts")
    return report


def evaluate_stage(stage, token, deadline, attempt):
    import modal  # noqa: PLC0415

    with until(deadline):
        results = volume(RESULTS_VOLUME)
        receipts = Receipts(results)
        authorize_worker(receipts, stage, "gpu", token, deadline, modal.current_function_call_id(), attempt)
        if completed := receipts.get(key(stage, "gpu", "done")):
            return completed
        os.chdir(BENCH)
        results.reload()
        from assets import verify_assets  # noqa: PLC0415 -- GPU mount verification

        verify_assets(ASSETS)
        if stage == SCORING:
            plan = receipts.get("/vllm-development-plan.json") or {}
            answers = sealed_writer_answers(receipts, WRITER_DEVELOPMENT, plan.get("profile"), 216)
            run_suite("development", "all", SCORED_RUN, None, results.commit, answers=answers)
            out = SCORED_RUN
        elif stage == "pilot":
            run_suite("smoke", "tellmeastory", PILOT_RUN, None, results.commit)
            out = PILOT_RUN
        else:
            check_time(PILOT_RUN, SMOKE_RUN, 24 - 8, deadline)
            run_suite("smoke", "all", SMOKE_RUN, PILOT_RUN, results.commit)
            check_time(SMOKE_RUN, DEV_RUN, 216 - 24, deadline)
            run_suite("development", "all", DEV_RUN, SMOKE_RUN, results.commit)
            out = DEV_RUN
        if not (out / "complete.json").is_file():
            raise RuntimeError(f"{out} is missing the evaluator's completion record")
        completed = {"finished": time.time(), "run": str(out.relative_to(RESULTS))}
        results.commit()
        receipts.create(key(stage, "gpu", "done"), completed)
        return completed


def call_status(call_id):
    import modal  # noqa: PLC0415

    try:
        modal.FunctionCall.from_id(call_id).get(timeout=0)
    except modal.exception.OutputExpiredError:
        return {"status": "call_result_expired"}
    except (modal.exception.RemoteError, modal.exception.FunctionTimeoutError, modal.exception.InternalFailure) as exc:
        # allow_pickle=False makes application exceptions explicit FunctionCallErrors. These are terminal results.
        return {"status": "failed", "error": str(exc)}
    except TimeoutError:
        return {"status": "in_flight"}
    except Exception as exc:
        return {"status": "unconfirmed", "error": str(exc)}
    return {"status": "returned_without_completion_receipt"}


def status(receipts, stage):
    parts = {}
    allowance = (ALLOWANCES | WRITER_ALLOWANCES)[stage]
    for part in CPU.keys() & allowance.keys():
        history = attempts(receipts, stage, part)
        if not history:
            parts[part] = {"status": "unsubmitted"}
            continue
        claim = history[-1]
        call = claim["call_id"]
        done = receipts.get(key(stage, part, "done"))
        result = {
            "call_id": call,
            "calls": [h["call_id"] for h in history],
            "started": history[0]["started"],
            "deadline": claim["deadline"],
            "remaining_seconds": max(0, int(claim["deadline"] - time.time())),
        }
        if done:
            result.update(status="complete", **done)
        elif not call:
            result["status"] = "submission_unconfirmed"
        else:
            result.update(call_status(call))
        parts[part] = result
    result = {"stage": stage, "compute_cap_usd": allowance["total"] / 100, **parts}
    if stage == SCORING:
        result["timing"] = receipts.get(f"/{SCORED_RUN.name}/timing.json")
        return result
    if stage == IFEVAL_GRADING:
        return result
    prior = "pilot" if stage == "pilot" else "smoke"
    if receipts.get(f"/{prior}/complete.json") and (stage == "pilot" or parts["gpu"]["status"] != "complete"):

        def read(name):
            return b"".join(receipts.volume.read_file(f"/{prior}/{name}"))

        try:
            # After pilot, the actual expansion makes two passes and reloads the three models twice.
            if stage == "pilot":
                result["estimated_smoke_expansion"] = projection(read, 24 - 8)
            result["estimated_development_expansion"] = projection(read, 216 - 24)
        except (KeyError, ValueError) as exc:
            result["estimate_unavailable"] = str(exc)
    return result


def read_report(receipts, run):
    complete = receipts.get(f"/{run}/complete.json")
    if not complete:
        raise ValueError(f"{run} has no completed report")
    body = b"".join(receipts.volume.read_file(f"/{run}/report.md"))
    if hashlib.sha256(body).hexdigest() != complete["files"]["report.md"]:
        raise ValueError(f"{run}/report.md differs from its completion receipt")
    return body.decode()


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("pilot", help="start or reconnect to the eight-story pilot")
    development = commands.add_parser("development", help="start the approved smoke and development passes")
    development.add_argument(
        "--approve-development",
        action="store_true",
        required=True,
        help="confirm the pilot was reviewed and the remaining $17 is approved",
    )
    commands.add_parser(SCORING, help="score the completed private vLLM development predictions")
    commands.add_parser(IFEVAL_GRADING, help="score the completed private vLLM IFEval predictions")
    inspect = commands.add_parser("status", help="read the current call IDs, deadlines and completion receipts")
    inspect.add_argument("stage", nargs="?", choices=(*ALLOWANCES, SCORING, IFEVAL_GRADING), default="pilot")
    report = commands.add_parser("report", help="read the verified Markdown report from the private results Volume")
    report.add_argument("run", nargs="?", choices=("pilot", "smoke", "development", SCORED_RUN.name), default="pilot")
    options = parser.parse_args(argv)
    receipts = Receipts(volume(RESULTS_VOLUME))
    if options.action == "report":
        sys.stdout.write(read_report(receipts, options.run))
        return
    stage = options.stage if options.action == "status" else options.action
    if options.action == "status":
        import modal  # noqa: PLC0415

        try:
            snapshot = status(receipts, stage)
        except modal.exception.NotFoundError:
            snapshot = {"stage": stage, "status": "results_volume_not_created", "environment": ENVIRONMENT}
    elif stage in (SCORING, IFEVAL_GRADING):
        writer_stage, part, worker = (
            (WRITER_DEVELOPMENT, "gpu", "evaluate_stage")
            if stage == SCORING
            else (WRITER_IFEVAL, "assets", "cache_assets")
        )
        if not receipts.get(key(writer_stage, "gpu", "done")):
            parser.error(f"complete {writer_stage} generation before scoring")
        dispatch(receipts, stage, part, spawn_named(worker), poll=call_status)
        snapshot = status(receipts, stage)
    else:
        part = "gpu" if receipts.get(key(stage, "assets", "done")) else "assets"
        function = "evaluate_stage" if part == "gpu" else "cache_assets"
        dispatch(receipts, stage, part, spawn_named(function), poll=call_status)
        snapshot = status(receipts, stage)
    sys.stdout.write(json.dumps(snapshot, indent=2) + "\n")


if __name__ == "__main__":
    cli()
else:
    import modal  # noqa: PLC0415

    app = modal.App(APP, include_source=False)
    image = (
        modal.Image.from_registry(IMAGE)
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": f"{BENCH}:{ASSETS}/mage-python:/workspace",
                "HF_HOME": str(ASSETS / "hf"),
                "HF_HUB_CACHE": str(ASSETS / "hf/hub"),
                "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "DO_NOT_TRACK": "1",
                "WANDB_DISABLED": "true",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            }
        )
        .add_local_dir(Path(__file__).parent, str(BENCH), ignore=lambda p: p.as_posix() not in SOURCE_FILES)
    )
    assets = volume(ASSETS_VOLUME, create=True)
    results = volume(RESULTS_VOLUME, create=True)
    limits = {
        "max_containers": 1,
        "min_containers": 0,
        "buffer_containers": 0,
        "retries": 0,
        "single_use_containers": True,
        "startup_timeout": 120,
        "allow_pickle": False,
    }
    cache_assets = app.function(
        image=image,
        volumes={ASSETS: assets, RESULTS: results},
        cpu=CPU["assets"],
        memory=MEMORY["assets"],
        timeout=max(seconds(s, "assets") for s in (*ALLOWANCES, IFEVAL_GRADING)),
        **limits,
    )(cache_assets)
    evaluate_stage = app.function(
        image=image,
        gpu="RTX-PRO-6000",
        cpu=CPU["gpu"],
        memory=MEMORY["gpu"],
        volumes={ASSETS: assets.with_mount_options(read_only=True), RESULTS: results},
        env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"},
        timeout=max(seconds(s, "gpu") for s in (*ALLOWANCES, SCORING)),
        **limits,
    )(evaluate_stage)
