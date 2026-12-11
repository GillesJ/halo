"""JSONL artifacts and assignment checks shared by the writing evaluators."""

import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_file(cache, release):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / release["filename"]
    if path.exists():
        if file_sha256(path) != release["sha256"]:
            raise ValueError(f"{path} differs from its pinned source")
        return path
    with TemporaryDirectory(dir=cache) as tmp:
        partial = Path(tmp) / path.name
        with urlopen(release["url"], timeout=120) as response, partial.open("wb") as file:
            shutil.copyfileobj(response, file, length=1024 * 1024)
        if file_sha256(partial) != release["sha256"]:
            raise ValueError(f"download of {release['url']} differs from its pinned source")
        partial.replace(path)
    return path


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} must be a JSON object")
            rows.append(row)
    if not rows:
        raise ValueError(f"empty JSONL file: {path}")
    return rows


@contextmanager
def atomic_writer(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        try:
            yield file
            file.close()
            os.replace(file.name, path)
        finally:
            Path(file.name).unlink(missing_ok=True)


def write_jsonl(path, rows, *, sort_keys=False):
    with atomic_writer(path) as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=sort_keys) + "\n")


def write_json(path, value):
    with atomic_writer(path) as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def json_digest(value):
    return sha256_text(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))


def tree_files(directory):
    """SHA-256 of each Python source under ``directory`` by relative path, tests and bytecode excluded."""
    root = Path(directory)
    files = sorted(p for p in root.rglob("*.py") if not p.name.startswith("test_") and "__pycache__" not in p.parts)
    return {p.relative_to(root).as_posix(): file_sha256(p) for p in files}


def tree_digest(directory):
    return json_digest([list(item) for item in sorted(tree_files(directory).items())])


def index_by_id(rows):
    index = {}
    for row in rows:
        key = row.get("id")
        if not isinstance(key, str) or not key or key in index:
            raise ValueError(f"missing or duplicate assignment ID {key!r}")
        index[key] = row
    return index


def matched_answers(prompts, answers, seed):
    """Return all assigned outputs in prompt order; reject changed text or mixed runs."""
    assigned, saved = index_by_id(prompts), index_by_id(answers)
    if not assigned or assigned.keys() != saved.keys():
        raise ValueError("answer IDs must match every assigned prompt exactly")
    settings = answers[0].get("settings")
    if not isinstance(settings, dict) or not settings.get("model") or not settings.get("revision"):
        raise ValueError("answers require generator model and revision in settings")
    for key, prompt in assigned.items():
        row = saved[key]
        if any(row.get(field) != value for field, value in prompt.items()):
            raise ValueError(f"{key}: saved prompt, rubric or provenance differs from the assignment")
        if type(row.get("seed")) is not int or row["seed"] != seed or row.get("settings") != settings:
            raise ValueError(f"{key}: mixed seed, model or generation settings")
        if row.get("prompt_sha256") != sha256_text(prompt["prompt"]):
            raise ValueError(f"{key}: prompt hash differs")
        text = row.get("text")
        if not isinstance(text, str) or row.get("text_sha256") != sha256_text(text):
            raise ValueError(f"{key}: saved visible answer hash differs")
        if not isinstance(row.get("status"), str) or not row["status"] or (row["status"] == "ok" and not text.strip()):
            raise ValueError(f"{key}: invalid completion status")
    return [saved[key] for key in assigned]
