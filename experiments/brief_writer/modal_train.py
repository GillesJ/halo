"""Modal stages of the Inkling writer training: train, export, generate, prose screening, policy draws and grading."""

import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent.resolve()
REPO = HERE.parents[1]
APP = "halo-inkling-writer-training"
app = modal.App(APP, include_source=False)
assets = modal.Volume.from_name("halo-inkling-writing-v3-assets", environment_name="main", version=2)
results = modal.Volume.from_name("halo-inkling-writing-v3-results", environment_name="main", version=2)
bench = "/opt/inkling/experiments/brief_writer"
env = {
    "PYTHONPATH": f"{bench}:/opt/inkling:/mnt/assets/mage-python",
    "HF_HOME": "/tmp/inkling-hf",
    "HF_HUB_CACHE": "/mnt/assets/hf/hub",
    "HF_DATASETS_CACHE": "/tmp/inkling-datasets",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "WANDB_DISABLED": "true",
    "DO_NOT_TRACK": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONUNBUFFERED": "1",
    "VLLM_NO_USAGE_STATS": "1",
}
halo = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.1")
    .entrypoint([])
    .run_commands("python -m pip install --no-deps loguru==0.7.3")
    .env(env)
    .workdir("/opt/inkling")  # the working directory leads sys.path: the checkout's halo/ must shadow the bundled one
)
for subdir in ("halo", "scripts/training", "examples/sft/inkling2"):
    halo = halo.add_local_dir(REPO / subdir, "/opt/inkling/" + subdir, ignore=["**/__pycache__/**", "**/*.pyc"])
halo = halo.add_local_dir(HERE, bench, ignore=["**/__pycache__/**", "**/*.pyc", "test_*.py"])
opts = {
    "image": halo,
    "gpu": "RTX-PRO-6000",
    "cpu": (2, 4),
    "memory": (32768, 131072),
    "max_containers": 1,
    "retries": 0,
    "single_use_containers": True,
    "allow_pickle": False,
    "startup_timeout": 240,
    "volumes": {"/mnt/assets": assets.with_mount_options(read_only=True), "/mnt/results": results},
}


def train(method, size):
    sys.path.insert(0, bench)
    from loguru import logger  # noqa: PLC0415
    from records import write_json  # noqa: PLC0415
    from train_experiment import ROOT, run  # noqa: PLC0415 -- worker image

    started = time.monotonic()
    results.reload()
    try:
        return run(method, size, results.commit)
    finally:
        record = {
            "call_id": modal.current_function_call_id(),
            "elapsed_s": time.monotonic() - started,
            "time": time.time(),
            "stage": method,
            "size": size,
        }
        write_json(ROOT / "usage" / (record["call_id"] + ".json"), record)
        results.commit()
        logger.opt(lazy=True).info("Measured training call {}", lambda: record)


@app.function(timeout=1200, **opts)
def train_pilot(method: str):
    return train(method, "pilot")


@app.function(timeout=3600, **opts)
def train_full(method: str):
    return train(method, "full")


def stage_path(size, method):
    from paper_collection import PUBLISHED_METHODS, published_counts  # noqa: PLC0415

    if size == "screened-pilot" and method in ("dpo-transfer-ranked", "dpo-transfer-random"):
        return Path("/mnt/results/training-v1") / size / method
    if method in PUBLISHED_METHODS:
        published_counts(method, size)
        return Path("/mnt/results/training-v1") / size / method
    if (size, method) in (("full", "vanilla"), ("screened-pilot", "dpo-paper"), ("screened-pilot", "dpo-paper-ld")):
        return Path("/mnt/results/training-v1") / size / method
    if size not in ("pilot", "full") or method not in ("sft", "dpo", "dpo-base", "dpo-mage", "dpo-human", "dpo-paper"):
        raise ValueError("invalid training run")
    return Path("/mnt/results/training-v1") / size / method


def checkpoint(folder):
    import json  # noqa: PLC0415

    from records import file_sha256  # noqa: PLC0415

    receipt = json.loads((folder / "trained.json").read_bytes())
    adapter = Path(receipt["checkpoint"])
    if (
        adapter.parent != folder / "checkpoints"
        or file_sha256(adapter / "adapter_model.safetensors") != receipt["adapter_sha256"]
    ):
        raise ValueError("the adapter differs from its completed training run")
    return adapter


@app.function(**{**opts, "gpu": None, "timeout": 1800})
def export(size: str, method: str):
    from export_vllm import export_writer, verify_export  # noqa: PLC0415
    from train_experiment import initial_model  # noqa: PLC0415

    results.reload()
    folder = stage_path(size, method)
    adapter = checkpoint(folder)
    merged = folder / "merged"
    if not merged.exists():
        export_writer(
            initial_model(size, method),
            adapter,
            merged,
            parent_adapter=checkpoint(stage_path(size, "sft")) if method == "dpo" else None,
        )
    receipt = verify_export(merged, adapter)
    results.commit()
    return {"adapter": receipt["adapter"], "path": str(merged)}


VLLM = "vllm/vllm-openai@sha256:eaa63fd6ee3aac77f3158e80ed79ec425db3a53f7cd666bf1954e96abfaf19a7"
serving = (
    modal.Image.from_registry(VLLM)
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        "python3 -m pip install --no-deps loguru==0.7.3",
        "python3 -c 'import loguru, vllm; print(loguru.__version__, vllm.__version__)'",
    )
    .env(env)
    .add_local_dir(HERE, bench, ignore=["**/__pycache__/**", "**/*.pyc", "test_*.py"])
)


@app.function(**{**opts, "image": serving, "max_containers": 2, "timeout": 2400})
def generate(size: str, method: str, suite: str, seed: str = "17"):
    from generate_vllm import main as generate_answers  # noqa: PLC0415
    from preference_draws import run as preference  # noqa: PLC0415
    from records import file_sha256  # noqa: PLC0415
    from writer_release import BASE, REVISION  # noqa: PLC0415

    results.reload()
    folder = stage_path(size, method)
    if size == "screened-pilot" and (suite, seed) != ("development", "17"):
        raise ValueError("the screened pilot evaluates only the seed-17 development assignments")
    if suite in ("draws", "screen", "extra-draws"):
        if method != "sft" or seed != "17":
            raise ValueError("preference labels require the supervised policy and frozen training seed")
        return preference(size, suite == "screen", results.commit, extra=suite == "extra-draws")
    if suite not in ("smoke", "development", "ifeval", "holdout") or seed not in ("17", "29", "43"):
        raise ValueError("unknown evaluation partition or seed")
    if method == "vanilla" and suite != "holdout":
        raise ValueError("use the existing vanilla development and IFEval baselines")
    assets_root = Path("/mnt/assets")
    base = assets_root / "hf/hub" / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION
    out = folder / f"{suite}-{seed}"
    args = [
        "--data",
        str(assets_root / ("ifeval" if suite == "ifeval" else "data-v3")),
        "--suite",
        suite,
        "--out",
        str(out),
        "--max-new-tokens",
        "2048" if suite == "ifeval" else "4096",
        "--seed",
        seed,
        "--model-path",
        str(base if method == "vanilla" else folder / "merged"),
        "--base-path",
        str(base),
    ]
    if method != "vanilla":
        args.extend(["--adapter", str(checkpoint(folder))])
    if suite == "holdout":
        args.append("--english-only")
    generate_answers(args, commit=results.commit)
    results.commit()
    return {"path": str(out), "answers_sha256": file_sha256(out / "answers.jsonl")}


@app.function(**{**opts, "image": serving, "timeout": 1200})
def prose_screen(extension: str = ""):
    from prose_screen import run  # noqa: PLC0415

    if extension not in ("", "helpsteer2", "derived"):
        raise ValueError("unknown prose screen")
    results.reload()
    return run(
        Path("/mnt/results/training-v1/full/human-preferences") / extension, Path("/mnt/assets"), results.commit
    )


@app.function(**{**opts, "image": serving, "timeout": 2400})
def policy_draws(digest: str):
    from policy_draws import run  # noqa: PLC0415

    results.reload()
    return run(Path("/mnt/results/training-v1/full/policy-draws"), Path("/mnt/assets"), digest, results.commit)


@app.function(**{**opts, "max_containers": 2, "timeout": 3600})
def grade(size: str, method: str, suite: str, seed: str = "17", reuse_controls: bool = False):
    from evaluate import main as evaluate  # noqa: PLC0415
    from records import file_sha256  # noqa: PLC0415

    results.reload()
    folder = stage_path(size, method)
    if size == "screened-pilot" and (suite, seed) != ("development", "17"):
        raise ValueError("the screened pilot evaluates only the seed-17 development assignments")
    if suite not in ("smoke", "development", "holdout") or seed not in ("17", "29", "43"):
        raise ValueError("unknown writing evaluation")
    if reuse_controls and ((size, suite) != ("full", "holdout") or (method, seed) == ("vanilla", "17")):
        raise ValueError("only later full holdout runs can reuse the vanilla seed-17 controls")
    raw = folder / f"{suite}-{seed}" / "answers.jsonl"
    out = folder / f"{suite}-{seed}-scored"
    args = [
        "--data",
        "/mnt/assets/data-v3",
        "--cache",
        "/mnt/assets/sources",
        "--suite",
        suite,
        "--seed",
        seed,
        "--source",
        "all",
        "--out",
        str(out),
        "--answers",
        str(raw),
    ]
    if out.exists():
        args.append("--resume")
    if suite == "holdout":
        args.append("--english-only")
        if reuse_controls:
            args.extend(["--controls-from", str(stage_path("full", "vanilla") / "holdout-17-scored")])
        else:
            args.append("--calibrate")
    evaluate(args, commit=results.commit)
    results.commit()
    return {"path": str(out), "report_sha256": file_sha256(out / "report.json")}
