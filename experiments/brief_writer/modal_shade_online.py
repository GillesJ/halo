"""Private Modal stages of the online runs (plan 18's or the protocol ``SHADE_PROTOCOL`` names): SHADE's online GRPO
per arm, held-out validation and the sealed panel under GPTTrace. Plan 18 validates merged snapshots under vLLM, later
plans in-process."""

import json
import threading
import time
from pathlib import Path

import modal
from modal_train import checkpoint, opts, results, serving
from shade_online_protocol import ARMS, ITERATION, MAIN_ARM, PROTOCOL, PROTOCOL_PATH, SEED

app = modal.App(f"halo-inkling-shade-{PROTOCOL['iteration']}", include_source=False)
# Every container reads the protocol the deploying controller read; a runtime variable, since the images end in their
# local source files and take no build step after them.
PROTOCOL_ENV = modal.Secret.from_dict({"SHADE_PROTOCOL": PROTOCOL_PATH.name})
opts = {**opts, "secrets": [PROTOCOL_ENV]}
ROOT = Path("/mnt/results") / ITERATION
PARENT = Path("/mnt/results/training-v1/full/dpo-pedrotti")
DETECTOR = Path("/mnt/results/iteration-17/assets/gpttrace")
FINAL = Path("/mnt/results/iteration-17/final")
RUNS = ("probe", *ARMS)
COMMIT_EVERY = 300
# 128 validation answers in about 22 prompt-length batches, each up to 4,096 decode steps at about 0.2 s.
VALIDATION_TIMEOUT = 6 * 3600


def arm_dir(run):
    if run not in RUNS:
        raise ValueError(f"unknown run {run!r}")
    return ROOT / f"arm-{run}"


def pool(split):
    """The frozen training or validation briefs, refused unless they match the committed protocol."""
    from records import file_sha256, read_jsonl  # noqa: PLC0415
    from shade_online_protocol import PROTOCOL  # noqa: PLC0415

    path = ROOT / f"pool/{split}.jsonl"
    if file_sha256(path) != PROTOCOL["pool"][f"{split}_sha256"]:
        raise ValueError(f"{path} differs from the frozen pool")
    return read_jsonl(path)


@app.function(
    **{**opts, "max_containers": 2, "timeout": 86400, "retries": modal.Retries(max_retries=2, initial_delay=30.0)}
)
def train_arm(run: str, max_steps: int):
    """Online GRPO for ``run`` (the probe trains the main arm's rewards), resumed from its last saved step."""
    from shade_online import run as train  # noqa: PLC0415

    results.reload()
    stop = threading.Event()

    def keep_committing():
        while not stop.wait(COMMIT_EVERY):
            results.commit()

    committer = threading.Thread(target=keep_committing, daemon=True)
    committer.start()
    try:
        receipt = train(
            MAIN_ARM if run == "probe" else run,
            arm_dir(run),
            PARENT / "merged",
            DETECTOR,
            pool("train"),
            max_steps,
            commit=results.commit,
        )
    finally:
        stop.set()
        results.commit()
    return receipt


def snapshot_dir(run, step):
    return arm_dir(run) / f"snapshots/s{step:04d}"


def served(run, step):
    """Plan 18: model folder and adapter of the writer at ``step``, the parent at step 0, else the arm's merged
    snapshot."""
    if run == "parent":
        return PARENT / "merged", checkpoint(PARENT)
    return snapshot_dir(run, step), arm_dir(run) / f"checkpoints/checkpoint-{step}"


@app.function(**{**opts, "gpu": None, "cpu": (4, 8), "max_containers": 2, "timeout": 1800})
def export_step(run: str, step: int):
    """The merged writer after ``step``, folded from the parent and the arm's adapter and verified."""
    from export_vllm import export_writer, verify_export  # noqa: PLC0415

    results.reload()
    out, adapter = served(run, step)
    started = time.monotonic()
    if not out.exists():
        export_writer(PARENT / "merged", adapter, out, parent_adapter=checkpoint(PARENT))
    verified = verify_export(out, adapter)
    results.commit()
    return {"path": str(out), "adapter": verified["adapter"], "seconds": time.monotonic() - started}


@app.function(**{**opts, "gpu": None, "cpu": 1, "memory": 2048, "timeout": 600})
def prune_snapshot(run: str, step: int):
    """Delete a validated intermediate merged snapshot; its adapter checkpoint stays."""
    import shutil  # noqa: PLC0415

    results.reload()
    folder, _ = served(run, step)
    if folder.is_dir():
        shutil.rmtree(folder)
    results.commit()
    return {"removed": str(folder)}


def validation_dir(run, step):
    return ROOT / f"validation/{run}-s{step:04d}"


@app.function(**{**opts, "image": serving, "max_containers": 2, "timeout": 3600})
def validate_generate(run: str, step: int):
    """Four answers per validation brief from the writer after ``step`` at evaluation decoding."""
    from export_vllm import verify_export  # noqa: PLC0415
    from records import file_sha256  # noqa: PLC0415
    from shade_online_eval import validation_probes  # noqa: PLC0415
    from shade_rollout import run as generate  # noqa: PLC0415
    from shade_rollout import write_batch  # noqa: PLC0415

    results.reload()
    path = validation_dir(run, step) / "batch.json"
    if path.is_file():
        return {"path": str(path), "sha256": file_sha256(path), "reused": True}
    model, adapter = served(run, step)
    identity = {**verify_export(model, adapter)["adapter"], "step": step}
    probes = validation_probes(pool("validation"))
    result = generate(model, identity, [], probes, 0, 1, path.parent, results.commit)
    digest = write_batch(path, result)
    results.commit()
    return {"path": str(path), "sha256": digest, "reused": False, "generation_seconds": result["generation_seconds"]}


@app.function(**{**opts, "image": serving, "max_containers": 1, "timeout": 3600})
def calibrate_generate():
    """Plan 19a: the parent's draws at training decoding, eight per calibration brief, for the reward's guards."""
    from export_vllm import verify_export  # noqa: PLC0415
    from records import file_sha256  # noqa: PLC0415
    from shade_rollout import run as generate  # noqa: PLC0415
    from shade_rollout import write_batch  # noqa: PLC0415

    results.reload()
    path = ROOT / "calibration/batch.json"
    if path.is_file():
        return {"path": str(path), "sha256": file_sha256(path), "reused": True}
    model, adapter = served("parent", 0)
    identity = {**verify_export(model, adapter)["adapter"], "step": 0}
    draws = PROTOCOL["grpo"]["num_generations"]
    decoding = PROTOCOL["calibration_decoding"]
    result = generate(model, identity, pool("calibration"), [], 0, draws, path.parent, results.commit, decoding)
    digest = write_batch(path, result)
    results.commit()
    return {"path": str(path), "sha256": digest, "reused": False, "generation_seconds": result["generation_seconds"]}


@app.function(**{**opts, "max_containers": 1, "timeout": 1800})
def calibrate_score():
    """Plan 19a: per-draw rows of the calibration draws (register, status, words, GPTTrace margin, trigram repetition,
    first-200-word type-token ratio), no text."""
    from records import write_jsonl  # noqa: PLC0415
    from shade_online_eval import repetition, type_token_ratio  # noqa: PLC0415
    from shade_reward import MIN_WORDS  # noqa: PLC0415

    results.reload()
    out = ROOT / "calibration/rows.jsonl"
    if out.is_file():
        return {"path": str(out)}
    kinds = {r["id"]: r["kind"] for r in pool("calibration")}
    records = json.loads((ROOT / "calibration/batch.json").read_text())["records"]
    keep = [r for r in records if r["status"] == "ok" and r["visible_words"] >= MIN_WORDS]
    margins = dict(zip((id(r) for r in keep), gpttrace_readings([r["text"] for r in keep]), strict=True))
    rows = [
        {
            "brief_id": r["id"],
            "draw": r["draw"],
            "kind": kinds[r["id"]],
            "status": r["status"],
            "stop_reason": r["stop_reason"],
            "words": r["visible_words"],
            "gpttrace": margins.get(id(r)),
            "repetition_3": repetition(r["text"], 3),
            "ttr_200": type_token_ratio(r["text"]),
        }
        for r in records
    ]
    write_jsonl(out, rows)
    results.commit()
    return {"path": str(out), "rows": len(rows), "scored": len(margins)}


def gpttrace_readings(texts):
    from shade_online import gpttrace_scorer  # noqa: PLC0415

    return gpttrace_scorer(DETECTOR, "cuda")(texts) if texts else []


@app.function(**{**opts, "max_containers": 2, "timeout": 1800})
def validate_score(run: str, step: int):
    """GPTTrace margins of the scorable validation answers and their per-answer rows; under plan 19a also each
    brief's register and the formatting control's margins."""
    from records import write_json, write_jsonl  # noqa: PLC0415
    from shade_online_eval import answers, plain_text, scorable, summary  # noqa: PLC0415

    results.reload()
    folder = validation_dir(run, step)
    if (folder / "summary.json").is_file():
        return json.loads((folder / "summary.json").read_text())
    batch = json.loads((folder / "batch.json").read_text())
    records = [r for r in batch["records"] if scorable(r)]
    ids = [r["id"] for r in records]
    readings = dict(zip(ids, gpttrace_readings([r["text"] for r in records]), strict=True))
    if "formatting_control" in PROTOCOL["validation"]:
        kinds = {r["id"]: r["kind"] for r in pool("validation")}
        plain = dict(zip(ids, gpttrace_readings([plain_text(r["text"]) for r in records]), strict=True))
        rows = answers(batch, readings, kinds, plain)
    else:
        rows = answers(batch, readings)
    write_jsonl(folder / "rows.jsonl", rows)
    found = {"run": run, "step": step, "snapshot": batch["settings"]["snapshot"], **summary(rows)}
    write_json(folder / "summary.json", found)
    results.commit()
    return found


@app.function(**{**opts, "image": serving, "max_containers": 2, "timeout": 7200})
def final_generate(run: str, step: int):
    """One seed-17 answer per sealed premise from the arm's writer after ``step``."""
    from generate_vllm import main as generate_answers  # noqa: PLC0415
    from records import file_sha256  # noqa: PLC0415
    from writer_release import BASE, REVISION  # noqa: PLC0415

    results.reload()
    out = ROOT / f"final/{run}/seed-17"
    if not (out / "answers.jsonl").is_file():
        model, adapter = served(run, step)
        base = Path("/mnt/assets/hf/hub") / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION
        generate_answers(
            [
                *("--data", str(FINAL), "--suite", "final", "--out", str(out), "--max-new-tokens", "4096"),
                *("--seed", "17", "--model-path", str(model), "--base-path", str(base), "--adapter", str(adapter)),
            ],
            commit=results.commit,
        )
        results.commit()
    return {"path": str(out), "answers_sha256": file_sha256(out / "answers.jsonl")}


@app.function(**{**opts, "max_containers": 2, "timeout": 3600})
def final_score(run: str):
    """GPTTrace margins of a writer's seed-17 sealed-panel answers; ``step-875`` reads iteration 17's saved answers,
    ``parent`` this iteration's in-process ones."""
    from records import read_jsonl, write_json, write_jsonl  # noqa: PLC0415
    from shade_reward import MIN_WORDS  # noqa: PLC0415

    results.reload()
    folder = FINAL / "step-875/seed-17" if run == "step-875" else ROOT / f"final/{run}/seed-17"
    out = ROOT / f"final/{run}/gpttrace-17"
    if (out / "summary.json").is_file():
        return json.loads((out / "summary.json").read_text())
    rows = read_jsonl(folder / "answers.jsonl")
    keep = [r for r in rows if r["status"] == "ok" and len(r["text"].split()) >= MIN_WORDS]
    margins = dict(zip((r["id"] for r in keep), gpttrace_readings([r["text"] for r in keep]), strict=True))
    readings = [
        {"id": r["id"], "group_id": r["group_id"], "status": r["status"], "gpttrace": margins.get(r["id"])}
        for r in rows
    ]
    write_jsonl(out / "readings.jsonl", readings)
    scored = list(margins.values())
    found = {
        "run": run,
        "answers": len(rows),
        "scored": len(scored),
        "mean_margin": sum(scored) / len(scored) if scored else None,
        "called_human": sum(m < 0 for m in scored),
    }
    write_json(out / "summary.json", found)
    results.commit()
    return found


def _writer(run, step):
    """The checkpoint and ledger entry of an arm's writer after ``step``; ``None`` and the parent for ``parent``."""
    from shade_online import saved_checkpoint  # noqa: PLC0415

    if run == "parent":
        return None, {"run": "parent", "model": str(PARENT / "merged")}
    path, entry = saved_checkpoint(arm_dir(run), step)
    return path, {"run": run, **entry}


def _inprocess(folder, run, step, prompts):
    """Answers of the writer after ``step`` to ``prompts`` at the validation decoding, generated in this container and
    journaled per batch in ``folder/records.jsonl``, so a restarted call resumes; and the writer's identity."""
    from records import read_jsonl  # noqa: PLC0415
    from shade_online import generate_inprocess, load_writer  # noqa: PLC0415

    folder.mkdir(parents=True, exist_ok=True)
    journal = folder / "records.jsonl"
    done = read_jsonl(journal) if journal.is_file() else []
    checkpoint_dir, identity = _writer(run, step)
    model, tokenizer = load_writer(folder / "load", PARENT / "merged", checkpoint_dir)

    def keep(records):
        with journal.open("a") as stream:
            stream.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)
        results.commit()

    decoding = PROTOCOL["validation"]["decoding"]
    fresh = generate_inprocess(model, tokenizer, prompts, SEED, decoding, {r["id"] for r in done}, keep)
    return done + fresh, identity


@app.function(**{**opts, "max_containers": 2, "timeout": VALIDATION_TIMEOUT})
def validate_inprocess(run: str, step: int):
    """Plan 19: four answers per validation brief from the writer after ``step`` (the parent at step 0) by HF
    ``generate`` in the training image, and their GPTTrace margins and per-answer rows."""
    from records import write_json, write_jsonl  # noqa: PLC0415
    from shade_online_eval import answers, scorable, summary, validation_probes  # noqa: PLC0415

    results.reload()
    folder = validation_dir(run, step)
    if (folder / "summary.json").is_file():
        return json.loads((folder / "summary.json").read_text())
    started = time.monotonic()
    records, identity = _inprocess(folder, run, step, validation_probes(pool("validation")))
    generated = time.monotonic() - started
    keep = [r for r in records if scorable(r)]
    readings = dict(zip((r["id"] for r in keep), gpttrace_readings([r["text"] for r in keep]), strict=True))
    rows = answers({"records": records}, readings)
    write_jsonl(folder / "rows.jsonl", rows)
    found = {
        "run": run,
        "step": step,
        "snapshot": identity,
        "engine": "hf-inprocess",
        "generation_seconds": generated,
        **summary(rows),
    }
    write_json(folder / "summary.json", found)
    results.commit()
    return found


@app.function(**{**opts, "max_containers": 2, "timeout": 86400})
def final_inprocess(run: str, step: int):
    """Plan 19: one seed-17 answer per sealed premise from the writer after ``step`` (the parent at step 0), generated
    in-process at the validation decoding."""
    from records import file_sha256, write_jsonl  # noqa: PLC0415
    from splits import read_final  # noqa: PLC0415

    results.reload()
    out = ROOT / f"final/{run}/seed-17"
    if not (out / "answers.jsonl").is_file():
        prompts = read_final(FINAL)
        records, identity = _inprocess(out, run, step, prompts)
        by_id = {r["id"]: r for r in records}
        write_jsonl(out / "answers.jsonl", [{**p, **by_id[p["id"]], "writer": identity} for p in prompts])
        results.commit()
    return {"path": str(out), "answers_sha256": file_sha256(out / "answers.jsonl")}
