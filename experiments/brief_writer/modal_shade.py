"""Private Modal stages of iteration 17: per-update rollouts, GRPO steps and merged snapshots for each arm."""

import json
import shutil
import time
from pathlib import Path

import modal
from modal_train import checkpoint, opts, results, serving

app = modal.App("halo-inkling-shade-17", include_source=False)
ROOT = Path("/mnt/results/iteration-17")
PARENT = Path("/mnt/results/training-v1/full/dpo-pedrotti")
KEEP = (16, 32)
DETECTOR = ROOT / "assets/gpttrace"


def snapshot_manifest(arm, update):
    return ROOT / f"arm-{arm}/snapshots/u{update:02d}.json"


def serving_snapshot(arm, update):
    """The merged writer that samples ``update``: the parent for update 1, else the arm's snapshot after update-1."""
    if update == 1:
        return {"path": str(PARENT / "merged"), "adapter_dir": str(checkpoint(PARENT)), "update": 0}
    return json.loads(snapshot_manifest(arm, update - 1).read_text())


@app.function(**{**opts, "image": serving, "max_containers": 3, "timeout": 2400})
def rollout(arm: str, update: int, panels: list[str]):
    """Draws for ``update`` (none past update 32) and one answer per probe of ``panels``; repeat calls reuse the batch."""
    from export_vllm import verify_export  # noqa: PLC0415
    from records import file_sha256  # noqa: PLC0415
    from shade_rollout import run, write_batch  # noqa: PLC0415
    from shade_schedule import DRAWS, UPDATES, rollout_path, update_briefs, verified_split  # noqa: PLC0415

    results.reload()
    started = time.monotonic()
    if arm not in ("A", "B", "S", "parent") or not 1 <= update <= (1 if arm == "parent" else UPDATES + 1):
        raise ValueError("unknown rollout")
    path = rollout_path(ROOT, arm, update)
    if path.is_file():
        return {"path": str(path), "sha256": file_sha256(path), "reused": True}
    snapshot = serving_snapshot("parent" if arm == "parent" else arm, update)
    identity = verify_export(snapshot["path"], snapshot["adapter_dir"])["adapter"]
    briefs = update_briefs(ROOT, "A" if arm == "parent" else arm, update) if update <= UPDATES else []
    probes = [row for panel in panels for row in verified_split(ROOT, panel)]
    identity = {**identity, "update": snapshot["update"]}
    result = run(Path(snapshot["path"]), identity, briefs, probes, update, DRAWS, path.parent, results.commit)
    digest = write_batch(path, result)
    results.commit()
    return {
        "path": str(path),
        "sha256": digest,
        "reused": False,
        "seconds": time.monotonic() - started,
        "load_seconds": result["load_seconds"],
        "generation_seconds": result["generation_seconds"],
        "generated_tokens": result["generated_tokens"],
    }


@app.function(**{**opts, "max_containers": 3, "timeout": 3600})
def train(arm: str, update: int, source: dict | None = None):
    """One GRPO step; with ``source``, refuses to run unless this image holds exactly that Halo and experiment code."""
    from shade_update import run_update, sources  # noqa: PLC0415

    if source is not None and {k: sources()[k] for k in source} != source:
        raise RuntimeError("the deployed code differs from the local commit; redeploy before training")
    results.reload()
    return run_update(ROOT, arm, update, "cuda", results.commit)


@app.function(**{**opts, "gpu": None, "cpu": 1, "memory": 4096, "timeout": 600})
def loaded_sources():
    """The Halo package and experiment files the training image imports, by relative path and SHA-256."""
    from records import tree_files  # noqa: PLC0415
    from shade_update import sources  # noqa: PLC0415

    found = sources()
    return {**found, "files": {k: tree_files(found[k + "_path"]) for k in ("halo", "experiment")}}


@app.function(**{**opts, "gpu": None, "cpu": (4, 8), "max_containers": 3, "timeout": 1800})
def export(arm: str, update: int):
    """The merged snapshot after ``update``; a no-op update reuses the previous snapshot. Prunes older snapshots."""
    from export_vllm import export_writer, verify_export  # noqa: PLC0415
    from records import write_json  # noqa: PLC0415
    from shade_schedule import receipt_path  # noqa: PLC0415

    results.reload()
    manifest = snapshot_manifest(arm, update)
    if manifest.is_file():
        return json.loads(manifest.read_text())
    receipt = json.loads(receipt_path(ROOT, arm, update).read_text())
    started = time.monotonic()
    if not receipt["effective"]:
        entry = {**serving_snapshot(arm, update), "update": update, "reused_from": update - 1}
    else:
        adapter = Path(receipt["checkpoint"])
        out = ROOT / f"arm-{arm}/snapshots/u{update:02d}"
        if not out.exists():
            export_writer(PARENT / "merged", adapter, out, parent_adapter=checkpoint(PARENT))
        verified = verify_export(out, adapter)
        entry = {"path": str(out), "adapter_dir": str(adapter), "update": update, "adapter": verified["adapter"]}
    entry["seconds"] = time.monotonic() - started
    write_json(manifest, entry)
    for old in (ROOT / f"arm-{arm}/snapshots").glob("u*"):
        served = old == Path(entry["path"])  # a no-op update serves an earlier snapshot
        if old.is_dir() and not served and int(old.name[1:]) < update and int(old.name[1:]) not in KEEP:
            shutil.rmtree(old)
    results.commit()
    return entry


@app.function(**{**opts, "timeout": 1200})
def gpttrace_parity():
    from records import write_json  # noqa: PLC0415
    from shade_scoring import parity  # noqa: PLC0415

    results.reload()
    receipt = parity(PARENT / "development-17/answers.jsonl", DETECTOR, "cuda", 8)
    write_json(ROOT / "gpttrace/batched-parity.json", receipt)
    results.commit()
    return receipt


@app.function(**{**opts, "gpu": None, "cpu": 2, "memory": 8192, "timeout": 600})
def probe_report(path: str, panel: str):
    """Usable stories and passed instructions of ``panel`` in the batch at ``path``."""
    from generate import completion_spans  # noqa: PLC0415
    from shade_probes import panel_counts  # noqa: PLC0415
    from shade_rollout import EVALUATION  # noqa: PLC0415
    from shade_schedule import verified_split  # noqa: PLC0415
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    results.reload()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(PARENT / "merged", local_files_only=True)

    def visible(record):
        ids = record["output_token_ids"]
        spans = completion_spans(tokenizer, ids, EVALUATION["max_tokens"])[0] or []
        return [t for start, end in spans for t in ids[start:end]]

    batch = json.loads(Path(path).read_text())
    return panel_counts(batch["records"], verified_split(ROOT, panel), visible)


@app.function(**{**opts, "image": serving, "timeout": 1800})
def probe(arm: str, update: int, panel: str):
    """One answer per probe of ``panel`` from the arm's snapshot after ``update``, for a forgetting confirmation."""
    from export_vllm import verify_export  # noqa: PLC0415
    from records import file_sha256  # noqa: PLC0415
    from shade_rollout import run, write_batch  # noqa: PLC0415
    from shade_schedule import DRAWS, verified_split  # noqa: PLC0415

    results.reload()
    path = ROOT / f"arm-{arm}/probes/{panel}-u{update:02d}/batch.json"
    if path.is_file():
        return {"path": str(path), "sha256": file_sha256(path), "reused": True}
    snapshot = serving_snapshot(arm, update + 1)
    identity = {**verify_export(snapshot["path"], snapshot["adapter_dir"])["adapter"], "update": snapshot["update"]}
    result = run(
        Path(snapshot["path"]),
        identity,
        [],
        verified_split(ROOT, panel),
        update + 1,
        DRAWS,
        path.parent,
        results.commit,
    )
    digest = write_batch(path, result)
    results.commit()
    return {"path": str(path), "sha256": digest, "reused": False}


@app.function(**{**opts, "gpu": None, "cpu": 2, "memory": 8192, "timeout": 1800, "env": {"HF_HUB_OFFLINE": "0"}})
def stage_detector():
    """Download the pinned GPTTrace release onto the results volume and check its normalizer and weights."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from records import file_sha256  # noqa: PLC0415
    from shade_detector import NORM, PROTOCOL, RELEASE_FILES, WEIGHTS  # noqa: PLC0415

    results.reload()
    repo, revision = PROTOCOL["detector"]
    snapshot_download(repo, revision=revision, local_dir=DETECTOR, allow_patterns=list(RELEASE_FILES))
    if file_sha256(DETECTOR / "normalize.py") != NORM or file_sha256(DETECTOR / "model/model.safetensors") != WEIGHTS:
        raise ValueError("the downloaded detector differs from its pinned hashes")
    results.commit()
    return {"path": str(DETECTOR), "revision": revision}


def development_folder(arm, update):
    return ROOT / f"arm-{arm}/development-u{update:02d}"


@app.function(**{**opts, "image": serving, "max_containers": 2, "timeout": 3600})
def development(arm: str, update: int):
    """Seed-17 answers to the 216 development assignments from the arm's snapshot after ``update``."""
    from generate_vllm import main as generate_answers  # noqa: PLC0415
    from records import file_sha256  # noqa: PLC0415
    from writer_release import BASE, REVISION  # noqa: PLC0415

    results.reload()
    if update not in KEEP:
        raise ValueError("development evaluation runs at the registered steps only")
    out = development_folder(arm, update)
    if not (out / "answers.jsonl").is_file():
        snapshot = json.loads(snapshot_manifest(arm, update).read_text())
        base = Path("/mnt/assets/hf/hub") / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION
        generate_answers(
            [
                *("--data", "/mnt/assets/data-v3", "--suite", "development", "--out", str(out)),
                *("--max-new-tokens", "4096", "--seed", "17", "--model-path", snapshot["path"]),
                *("--base-path", str(base), "--adapter", snapshot["adapter_dir"]),
            ],
            commit=results.commit,
        )
        results.commit()
    return {"path": str(out), "answers_sha256": file_sha256(out / "answers.jsonl")}


@app.function(**{**opts, "max_containers": 2, "timeout": 3600})
def grade_development(arm: str, update: int):
    """The frozen WritingBench critic on the saved development answers."""
    from evaluate import main as evaluate  # noqa: PLC0415
    from records import file_sha256  # noqa: PLC0415

    results.reload()
    folder = development_folder(arm, update)
    out = folder.with_name(folder.name + "-scored")
    args = [
        *("--data", "/mnt/assets/data-v3", "--cache", "/mnt/assets/sources", "--suite", "development"),
        *("--seed", "17", "--source", "all", "--out", str(out), "--answers", str(folder / "answers.jsonl")),
    ]
    if out.exists():
        args.append("--resume")
    evaluate(args, commit=results.commit)
    results.commit()
    return {"path": str(out), "report_sha256": file_sha256(out / "report.json")}


@app.function(**{**opts, "max_containers": 2, "timeout": 2400})
def detect_development(arm: str, update: int, detector: str):
    """Full-document ConPara or Binoculars readings of the saved development answers."""
    from transfer_scoring import score  # noqa: PLC0415

    results.reload()
    if detector not in ("conpara", "binoculars"):
        raise ValueError("unknown held-out detector")
    folder = development_folder(arm, update)
    return score(folder.parent, detector, folder.name, results.commit)


def terminal_path(arm):
    return ROOT / f"arm-{arm}/terminal.json"


@app.function(**{**opts, "gpu": None, "cpu": 2, "memory": 8192, "timeout": 1800})
def freeze_terminal(arm: str, update: int):
    """Record the verified snapshot and adapter hashes after the arm's last update; refuses to move once written."""
    from export_vllm import verify_export  # noqa: PLC0415
    from records import write_json  # noqa: PLC0415

    results.reload()
    snapshot = json.loads(snapshot_manifest(arm, update).read_text())
    verified = verify_export(snapshot["path"], snapshot["adapter_dir"])
    entry = {"arm": arm, "update": update, **{k: snapshot[k] for k in ("path", "adapter_dir")}, **verified["adapter"]}
    path = terminal_path(arm)
    if path.is_file():
        if json.loads(path.read_text()) != entry:
            raise ValueError(f"arm {arm} already froze a different terminal writer")
        return entry
    write_json(path, entry)
    results.commit()
    return entry


FINAL = ROOT / "final"
FINAL_WRITERS = ("vanilla", "step-875", "A", "B", "run-a")
FINAL_SEEDS = (17, 29, 43)
# Run A, plan 19a's capped-reward GRPO writer at step 512: stage 2, whose answers the demo shows.
RUN_A = Path("/mnt/results/iteration-19a/arm-G")


def final_writer(writer):
    """Model path, base snapshot and adapter of a registered final writer; the arms serve their frozen terminal."""
    from writer_release import BASE, REVISION  # noqa: PLC0415

    base = Path("/mnt/assets/hf/hub") / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION
    if writer == "vanilla":
        return base, base, None
    if writer == "step-875":
        return PARENT / "merged", base, checkpoint(PARENT)
    if writer == "run-a":
        return RUN_A / "snapshots/s0512", base, RUN_A / "checkpoints/checkpoint-512"
    terminal = json.loads(terminal_path(writer).read_text())
    return Path(terminal["path"]), base, Path(terminal["adapter_dir"])


def writer_arguments(writer):
    model, base, adapter = final_writer(writer)
    return ["--model-path", str(model), "--base-path", str(base), *(["--adapter", str(adapter)] if adapter else [])]


@app.function(**{**opts, "image": serving, "max_containers": 4, "timeout": 7200})
def final_generate(writer: str, seed: int):
    """One answer per sealed premise from ``writer`` at ``seed``."""
    from generate_vllm import main as generate_answers  # noqa: PLC0415
    from records import file_sha256  # noqa: PLC0415

    results.reload()
    if writer not in FINAL_WRITERS or seed not in FINAL_SEEDS:
        raise ValueError("unregistered final writer or seed")
    out = FINAL / writer / f"seed-{seed}"
    if not (out / "answers.jsonl").is_file():
        generate_answers(
            [
                *("--data", str(FINAL), "--suite", "final", "--out", str(out)),
                *("--max-new-tokens", "4096", "--seed", str(seed), *writer_arguments(writer)),
            ],
            commit=results.commit,
        )
        results.commit()
    return {"path": str(out), "answers_sha256": file_sha256(out / "answers.jsonl")}


@app.function(**{**opts, "max_containers": 8, "timeout": 14400})
def final_grade(writer: str, seed: int):
    """The frozen critic on one writer's saved final answers at one seed."""
    from evaluate import main as evaluate  # noqa: PLC0415
    from records import file_sha256  # noqa: PLC0415

    results.reload()
    folder = FINAL / writer / f"seed-{seed}"
    out = folder.with_name(folder.name + "-scored")
    args = [
        *("--data", str(FINAL), "--cache", "/mnt/assets/sources", "--suite", "final", "--seed", str(seed)),
        *("--out", str(out), "--answers", str(folder / "answers.jsonl")),
    ]
    if out.exists():
        args.append("--resume")
    evaluate(args, commit=results.commit)
    results.commit()
    return {"path": str(out), "report_sha256": file_sha256(out / "report.json")}


@app.function(**{**opts, "max_containers": 4, "timeout": 7200})
def final_detect(writer: str, seed: int, detector: str):
    """Full-document ConPara or Binoculars readings of one writer's saved final answers at one seed."""
    from transfer_scoring import score  # noqa: PLC0415

    results.reload()
    if detector not in ("conpara", "binoculars"):
        raise ValueError("unknown held-out detector")
    return score(FINAL / writer, detector, f"seed-{seed}", results.commit)


@app.function(**{**opts, "gpu": "L4", "max_containers": 3, "timeout": 3600})
def final_gpttrace(writer: str, seed: int):
    """GPTTrace's verdict on one writer's saved final answers at one seed, raw and with typography folded."""
    from gpttrace_panel import panel_verdict  # noqa: PLC0415
    from records import write_json  # noqa: PLC0415

    results.reload()
    if writer not in FINAL_WRITERS or seed not in FINAL_SEEDS:
        raise ValueError("unregistered final writer or seed")
    verdict = panel_verdict(FINAL / writer / f"seed-{seed}/answers.jsonl", DETECTOR, "cuda")
    write_json(FINAL / writer / f"seed-{seed}-gpttrace.json", verdict)
    results.commit()
    return verdict


@app.function(**{**opts, "image": serving, "max_containers": 2, "timeout": 3600})
def final_ifeval(arm: str):
    """Greedy answers to the 541 official IFEval prompts from an arm's frozen terminal writer or run A."""
    from generate_vllm import main as generate_answers  # noqa: PLC0415
    from records import file_sha256  # noqa: PLC0415

    results.reload()
    if arm not in ("A", "B", "run-a"):
        raise ValueError("the baselines' IFEval answers are already verified")
    out = FINAL / "run-a/ifeval-17" if arm == "run-a" else ROOT / f"arm-{arm}/ifeval-17"
    if not (out / "answers.jsonl").is_file():
        generate_answers(
            [
                *("--data", "/mnt/assets/ifeval", "--suite", "ifeval", "--out", str(out)),
                *("--max-new-tokens", "2048", "--seed", "17", *writer_arguments(arm)),
            ],
            commit=results.commit,
        )
        results.commit()
    return {"path": str(out), "answers_sha256": file_sha256(out / "answers.jsonl")}
