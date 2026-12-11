"""The frozen update schedule of arms A, B and the smoke arm S, its seed, and their layout on the results volume."""

import json
import math
from pathlib import Path

from records import file_sha256, read_jsonl

SEED = 17
ARMS = ("A", "B", "S")
UPDATES = 32
BRIEFS_PER_UPDATE = 4
DRAWS = 4
SPLITS = Path(__file__).with_name("shade-splits.sha256")
PROBES = Path(__file__).with_name("shade-probes.sha256")


def verified_split(root, name):
    """Rows of a frozen split under ``root/splits``, after checking its registered digest."""
    for line in (SPLITS.read_text() + PROBES.read_text()).splitlines():
        digest, path = line.split()
        if path == f"splits/{name}.jsonl":
            if file_sha256(root / path) != digest:
                raise ValueError(f"{name} differs from its frozen digest")
            return read_jsonl(root / path)
    raise KeyError(name)


def update_briefs(root, arm, update):
    """The four briefs of ``update``: rounds in frozen order for the arms, the qualification briefs for the smoke."""
    slot = (update - 1) % 8 if arm != "S" else update - 1
    rows = verified_split(root, "qualification" if arm == "S" else f"round-{math.ceil(update / 8)}")
    return rows[BRIEFS_PER_UPDATE * slot : BRIEFS_PER_UPDATE * (slot + 1)]


def arm_root(root, arm):
    return root / f"arm-{arm}"


def batch_path(root, arm, update):
    """Update 1 of both registered arms reads the one parent batch."""
    if update == 1 and arm in ("A", "B"):
        return root / "rollouts/parent-u01/batch.json"
    return arm_root(root, arm) / f"rollouts/u{update:02d}/batch.json"


def rollout_path(root, arm, update):
    """Where a rollout call stores its batch: the shared parent batch, an update's draws, or the final probes."""
    if arm == "parent":
        return batch_path(root, "A", 1)
    if update > UPDATES:
        return arm_root(root, arm) / f"rollouts/u{update:02d}/batch.json"
    return batch_path(root, arm, update)


def receipt_path(root, arm, update):
    return arm_root(root, arm) / f"updates/u{update:02d}/receipt.json"


def previous_receipt(root, arm, update):
    if update == 1:
        return None
    path = receipt_path(root, arm, update - 1)
    if not path.is_file():
        raise ValueError(f"arm {arm} update {update - 1} has no receipt")
    return json.loads(path.read_text())


def load_batch(root, arm, update):
    path = batch_path(root, arm, update)
    batch = json.loads(path.read_text())
    return batch, file_sha256(path)
