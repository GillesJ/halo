"""Persist and verify one completed benchmark measurement at a time."""

import fcntl
import json
import os
import re
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from records import atomic_writer, json_digest, sha256_text


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@contextmanager
def host_lock(path, *, blocking=True):
    """Lock a path across processes on this host without depending on the volume's locking support."""
    directory = Path(tempfile.gettempdir()) / f"halo-writing-eval-locks-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    with (directory / sha256_text(str(Path(path).resolve()))).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _record_path(stage, key):
    if not isinstance(stage, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", stage):
        raise ValueError(f"invalid journal stage {stage!r}")
    if not isinstance(key, dict):
        raise TypeError("a journal key must be a JSON object")
    return Path(stage, json_digest(key) + ".json")


def _load(path, expected=None):
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        record = json.loads(data)
        checksum = record.pop("sha256")
        key, value = record["key"], record["value"]
        if (
            set(record) != {"stage", "key", "value"}
            or not isinstance(value, dict)
            or checksum != json_digest(record)
            or _record_path(record["stage"], key) != Path(path.parent.name, path.name)
            or (expected is not None and _json(expected) != _json(key))
        ):
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"corrupt or mismatched journal record at {path}") from error
    return record


class Journal:
    def __init__(self, root, commit=None, reuse=None):
        self.root = Path(root)
        self.reuse = Path(reuse) if reuse is not None else None
        if self.reuse is not None and not self.reuse.is_dir():
            raise FileNotFoundError(f"reuse journal directory does not exist: {self.reuse}")
        self.commit = commit
        self.computed = Counter()
        self.reused = Counter()
        self._uncommitted = set()
        self._confirm_existing = commit is not None

    def entries(self):
        """Yield locally persisted measurements, validating the contents and pathname of each record."""
        for path in sorted(self.root.glob("*/*.json")):
            record = _load(path)
            if record is None:
                raise ValueError(f"journal record disappeared: {path}")
            yield record["stage"], record["key"], record["value"]

    def find(self, stage, key):
        """The stored value for ``key``, from this journal or its reuse source, or ``None``."""
        relative = _record_path(stage, key)
        record = _load(self.root / relative, key)
        if record is None and self.reuse is not None:
            record = _load(self.reuse / relative, key)
        return None if record is None else record["value"]

    def compute(self, stage, key, work):
        relative = _record_path(stage, key)
        path = self.root / relative
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with host_lock(path.parent):
            record = _load(path, key)
            computed = False
            if record is None:
                if self.reuse is not None:
                    record = _load(self.reuse / relative, key)
                if record is None:
                    value = work()
                    if not isinstance(value, dict):
                        raise TypeError("a journal result must be a JSON object")
                    record = {"stage": stage, "key": key, "value": value}
                    computed = True
                with atomic_writer(path) as output:
                    output.write(_json({**record, "sha256": json_digest(record)}) + "\n")
                    if self.commit is None:
                        output.flush()
                        os.fsync(output.fileno())
                if self.commit is None:
                    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(directory)
                    finally:
                        os.close(directory)
                else:
                    self._uncommitted.add(relative)
            # A prior process may have written this mount locally and then lost its commit response.
            if self._confirm_existing or relative in self._uncommitted:
                self.commit()
                self._uncommitted.discard(relative)
                self._confirm_existing = False
            counts = self.computed if computed else self.reused
            counts[stage] += 1
            return record["value"]
