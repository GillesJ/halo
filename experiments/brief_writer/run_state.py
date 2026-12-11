"""Evaluation run manifest, durable completion marker, timing and offline progress."""

import argparse
import json
import secrets
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from journal import Journal
from records import file_sha256, json_digest, read_jsonl, write_json, write_jsonl

RUN_FILES = (
    "request.json",
    "prompts.jsonl",
    "answers.jsonl",
    "instances.jsonl",
    "report.json",
    "report.md",
    "timing.json",
)


def open_run(out, request, prompts, resume, commit):
    out.mkdir(mode=0o700, parents=True, exist_ok=resume)
    path = out / "request.json"
    changed = False
    if path.exists():
        saved = json.loads(path.read_bytes())
        if saved["request"] != request:
            raise ValueError(
                f"{out}: run settings differ; choose a fresh --out and use --reuse-from for matching work"
            )
    else:
        if any(out.iterdir()):
            raise ValueError(f"{out}: missing request.json; import existing answers into a fresh output directory")
        saved = {"request": request, "ballot_nonce": secrets.token_hex(16)}
        write_json(path, saved)
        changed = True
    prompt_path = out / "prompts.jsonl"
    if prompt_path.exists():
        if read_jsonl(prompt_path) != prompts:
            raise ValueError(f"{prompt_path} differs from the frozen assignments")
    else:
        write_jsonl(prompt_path, prompts)
        changed = True
    if changed and commit:
        commit()
    return saved["ballot_nonce"]


@contextmanager
def phase(out, name, commit, *, journal=None, cuda=None):
    start = time.monotonic()
    path = out / "timing.json"
    timing = json.loads(path.read_bytes()) if path.exists() else {"phases": []}
    record = {"stage": name, "started_at": time.time(), "load_seconds": 0.0, "finished": False}
    timing["phases"].append(record)
    if cuda is not None:
        cuda.reset_peak_memory_stats()

    def save():
        record["seconds"] = time.monotonic() - start
        if journal is not None:
            record.update(computed_items=journal.computed[name], reused_items=journal.reused[name])
        record["peak_device_allocated_bytes"] = cuda.max_memory_allocated() if cuda is not None else None
        write_json(path, timing)
        if commit:
            commit()

    def loaded(seconds):
        record["load_seconds"] += seconds
        save()

    save()
    try:
        yield loaded
        record["finished"] = True
    finally:
        save()


def _journal_digest(journal):
    # Iteration verifies each envelope and detects missing records through the aggregate digest.
    return json_digest([json_digest(entry) for entry in journal.entries()])


def seal_run(out, journal, commit):
    optional = [name for name in ("ballots.jsonl", "control-scores.jsonl") if (out / name).is_file()]
    complete = {
        "files": {name: file_sha256(out / name) for name in (*RUN_FILES, *optional)},
        "journal_sha256": _journal_digest(journal),
    }
    if commit:
        commit()
    write_json(out / "complete.json", complete)
    if commit:
        commit()


def verify_complete(out, journal):
    marker = out / "complete.json"
    if not marker.exists():
        return False
    saved = json.loads(marker.read_bytes())
    if not set(RUN_FILES) <= saved["files"].keys():
        raise ValueError(f"{marker}: missing artifact hashes")
    for name, digest in saved["files"].items():
        if Path(name).name != name or not (out / name).is_file() or file_sha256(out / name) != digest:
            raise ValueError(f"{out}: completed artifact differs at {name}")
    if _journal_digest(journal) != saved["journal_sha256"]:
        raise ValueError(f"{out}: completed item records differ")
    return True


def progress(out):
    out = Path(out)
    request = json.loads((out / "request.json").read_bytes())["request"]
    prompts = read_jsonl(out / "prompts.jsonl")
    if json_digest(prompts) != request["assignments_sha256"]:
        raise ValueError(f"{out}: changed assignments")
    journal = Journal(out / "journal")
    answers = {}
    if (out / "answers.jsonl").exists():
        answers = {r["id"]: r["status"] for r in read_jsonl(out / "answers.jsonl")}
    detectors, controls, criteria = set(), set(), set()
    for stage, key, value in journal.entries():
        if stage == "writer":
            answers[key["id"]] = value["status"]
        elif stage == "detector":
            (controls if key["control"] else detectors).add((key["id"], key["name"]))
        elif stage == "critic":
            criteria.add((key["id"], key["index"]))
    ids = [r["id"] for r in prompts]
    missing = {
        "writer": [uid for uid in ids if uid not in answers],
        "detector": {name: [uid for uid in ids if (uid, name) not in detectors] for name in request["detectors"]},
        "critic": {
            r["id"]: remaining
            for r in prompts
            if request["quality"] == "critic"
            and answers.get(r["id"], "ok") == "ok"
            and (remaining := [i for i in range(len(r.get("rubric", ()))) if (r["id"], i) not in criteria])
        },
        "controls": {
            name: [uid for uid in request["control_ids"] if (uid, name) not in controls]
            for name in request["detectors"]
            if request["control_ids"] and not request["imported_controls"]
        },
    }
    return {
        "complete": verify_complete(out, journal),
        "assigned": len(ids),
        "answers": len(answers),
        "detector_readings": len(detectors),
        "criterion_results": len(criteria),
        "missing": missing,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    sys.stdout.write(json.dumps(progress(parser.parse_args().run), indent=2) + "\n")
