"""Compute reservations and durable, create-only dispatch for the Modal baseline benchmark."""

import io
import json
import math
import signal
import time
import uuid
from contextlib import contextmanager

# Modal bills max(request, actual). These physical-core and MiB limits are also sent to the scheduler.
CPU = {"assets": (2, 4), "gpu": (2, 4)}
MEMORY = {"assets": (4096, 16 * 1024), "gpu": (16 * 1024, 96 * 1024)}
# Rounded up from https://modal.com/pricing (USD per second, expressed in nanodollars).
CORE_RATE, GIB_RATE, RTX_RATE = 14_000, 2_300, 950_000
CENT = 10_000_000
# The development allowance is additional to the pilot. The remainder covers operational overhead.
ALLOWANCES = {
    "pilot": {"total": 300, "assets": 30, "gpu": 235},
    "development": {"total": 1700, "assets": 15, "gpu": 1570},
}
WRITER_ALLOWANCES = {
    "vllm-pilot": {"total": 300, "gpu": 270},
    "vllm-smoke": {"total": 300, "gpu": 270},
    "vllm-development": {"total": 500, "gpu": 470},
    "vllm-ifeval": {"total": 470, "gpu": 440},
    "vllm-ifeval-grade": {"total": 30, "assets": 27},
    "vllm-scoring": {"total": 700, "gpu": 670},
}
STAGE_ALLOWANCES = ALLOWANCES | WRITER_ALLOWANCES


def rate(part):
    return CPU[part][1] * CORE_RATE + MEMORY[part][1] // 1024 * GIB_RATE + (RTX_RATE if part == "gpu" else 0)


def seconds(stage, part):
    return STAGE_ALLOWANCES[stage][part] * CENT // rate(part)


def forecast(phases, panels, additional):
    """Project new writer outputs, MAGE readings and two critic criteria per eligible assignment."""
    assigned = sum(p["assigned"] for p in panels.values())
    eligible = sum(p["generation_status"].get("ok", 0) for p in panels.values())
    rated = sum(p.get("writing_quality", {}).get("rated", 0) for p in panels.values())
    if not 0 < rated <= eligible <= assigned:
        raise ValueError("the prior run lacks usable critic coverage")
    expected = {
        "writer": additional,
        "detector": additional,
        "critic": math.ceil(2 * additional * eligible / assigned),
    }
    fresh = dict.fromkeys(expected, 0)
    work = dict.fromkeys(expected, 0.0)
    loads = 0.0
    for phase in phases:
        stage = phase["stage"]
        elapsed, load = phase["seconds"], phase["load_seconds"]
        if not phase["finished"] or not math.isfinite(elapsed) or not 0 <= load <= elapsed:
            raise ValueError("the prior run has an unfinished phase or invalid timing")
        count = phase.get("computed_items")
        if stage not in fresh or type(count) is not int or count < 0:
            raise ValueError("the prior run lacks fresh item counts for this phase")
        loads += load
        work[stage] += elapsed - load
        fresh[stage] += count
    if not all(fresh.values()):
        raise ValueError("a fresh writer, MAGE and critic measurement is required for a timing estimate")
    estimate = math.ceil(1.25 * (loads + sum(work[s] / fresh[s] * n for s, n in expected.items())))
    return {
        "fresh_items_observed": fresh,
        "assigned_observed": assigned,
        "critic_eligible_observed": eligible,
        "fully_rated_observed": rated,
        "estimated_new_items": expected,
        "estimated_gpu_seconds": estimate,
        "estimated_gpu_compute_usd": math.ceil(estimate * rate("gpu") / CENT) / 100,
    }


def key(stage, part, entry, attempt=0):
    if (
        stage not in STAGE_ALLOWANCES
        or part not in CPU
        or part not in STAGE_ALLOWANCES[stage]
        or entry not in ("claim", "call", "done")
        or type(attempt) is not int
        or attempt < 0
    ):
        raise ValueError("unknown Modal baseline stage or receipt")
    return f"/receipt-{stage}-{part}-{entry}-{attempt}.json"


class Receipts:
    """Use the v2 Volume API's server-side no-overwrite option across clients and deployments."""

    def __init__(self, volume):
        self.volume = volume

    def get(self, name):
        try:
            data = b"".join(self.volume.read_file(name))
        except FileNotFoundError:
            return None
        return json.loads(data)

    def create(self, name, value):
        try:
            with self.volume.batch_upload(force=False) as upload:
                upload.put_file(io.BytesIO(json.dumps(value).encode()), name)
        except FileExistsError:
            return False
        except Exception as exc:
            # Volume v2 can surface a create-only collision as Modal InvalidError.
            if str(exc) != f'path "{name}" already exists' or self.get(name) is None:
                raise
            return False
        return True


def attempts(receipts, stage, part):
    history = []
    while (claim := receipts.get(key(stage, part, "claim", len(history)))) is not None:
        history.append({**claim, "call_id": receipts.get(key(stage, part, "call", len(history)))})
    return history


def bind_call(receipts, stage, part, call_id, attempt=0):
    if not call_id:
        raise ValueError("expected a deployed Modal function call ID")
    name = key(stage, part, "call", attempt)
    if receipts.get(name) == call_id:
        return
    if not receipts.create(name, call_id) and receipts.get(name) != call_id:
        raise RuntimeError(f"another Modal call owns {stage}/{part}")


def dispatch(receipts, stage, part, spawn, *, poll=None, now=None):
    """Reconnect to active or ambiguous calls. Only a confirmed failure can start a new attempt."""
    history = attempts(receipts, stage, part)
    if history:
        call_id = history[-1]["call_id"]
        if not call_id or not poll or receipts.get(key(stage, part, "done")) or poll(call_id)["status"] != "failed":
            return call_id
    if stage == "development" and not receipts.get(key("pilot", "gpu", "done")):
        raise ValueError("development requires a completed pilot")
    started = int(time.time() if now is None else now)
    deadline = started + seconds(stage, part)
    if history:
        deadline = history[0]["deadline"]
    elif part == "gpu" and stage in ALLOWANCES:
        if not receipts.get(key(stage, "assets", "done")):
            raise ValueError("GPU dispatch requires verified CPU assets")
        assets = receipts.get(key(stage, "assets", "claim"))
        # A completed CPU phase can hand off late, within the original combined wall-clock limit.
        deadline = min(deadline, assets["deadline"] + seconds(stage, "gpu"))
    if started >= deadline:
        raise TimeoutError(f"{stage}/{part}: the fixed compute reservation has expired")
    token = uuid.uuid4().hex
    claim = {"token": token, "started": started, "deadline": deadline}
    attempt = len(history)
    if not receipts.create(key(stage, part, "claim", attempt), claim):
        return receipts.get(key(stage, part, "call", attempt))
    try:
        call_id = spawn(stage, token, deadline, attempt)
    except Exception as exc:
        raise RuntimeError(f"{stage}/{part} submission was not confirmed. Inspect status before any recovery") from exc
    bind_call(receipts, stage, part, call_id, attempt)
    return call_id


def authorize_worker(receipts, stage, part, token, deadline, call_id, attempt=0):
    claim = receipts.get(key(stage, part, "claim", attempt))
    if (
        not claim
        or not token
        or (claim["token"], claim["deadline"]) != (token, deadline)
        or receipts.get(key(stage, part, "claim", attempt + 1))
    ):
        raise ValueError(f"{stage}/{part} has no matching reservation")
    if deadline - time.time() > seconds(stage, part) + 1:
        raise ValueError("the submitting clock is ahead of the worker clock; verify UTC before retrying")
    bind_call(receipts, stage, part, call_id, attempt)


@contextmanager
def until(deadline):
    """Single-input Linux workers must stop even if native CUDA or a download is stalled."""
    remaining = deadline - time.time()
    if remaining <= 0:
        raise TimeoutError("the fixed compute reservation has expired")
    # Default disposition terminates native code. A platform redelivery sees the original deadline.
    previous = signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
