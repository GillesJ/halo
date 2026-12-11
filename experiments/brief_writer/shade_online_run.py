"""Drive the online run of the protocol in force (plan 18's, or the file ``SHADE_PROTOCOL`` names) on Modal from this
machine, one stage per command, each guarded by the workspace's metered spend.

``calibrate`` sets plan 19a's reward guards from the parent's draws; ``probe`` measures the trainer; ``length`` freezes the arms' step count from it; ``watch ARM`` trains an arm,
validates its quarter checkpoints and applies the stop rule; ``gate`` scores the main arm against the parent; ``final``
answers the sealed panel; ``wandb`` replays the durable metrics into private W&B runs.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import modal
from records import json_digest, read_jsonl, write_json
from shade_online_eval import reward_calibration, verdict
from shade_online_protocol import (
    ARMS,
    BRIEFS_PER_GENERATION,
    ITERATION,
    MAIN_ARM,
    PROTOCOL,
    PROTOCOL_PATH,
    STEPS_PER_GENERATION,
    VLLM_VALIDATION,
    generation_order,
)

APP = f"halo-inkling-shade-{PROTOCOL['iteration']}"
ENVIRONMENT = "main"
VOLUME = "halo-inkling-writing-v3-results"
HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[1] / "out/inkling-writing-v1" / ITERATION
# shade-online-protocol.json freezes its length in shade-online-length.json, deep-detector-protocol.json in
# deep-detector-length.json.
LENGTH = PROTOCOL_PATH.with_name(PROTOCOL_PATH.name.replace("protocol", "length"))
BUDGET = PROTOCOL["budget"]
# Iteration 17's measured all-in rate of one RTX PRO 6000 container on Modal.
USD_PER_GPU_HOUR = 4.07
# Two probe batches can miss the slow ones: a batch waits for its longest draw, and story batches run longest.
PACE_MARGIN = 1.15
PROBE_STEPS = 2 * STEPS_PER_GENERATION
# The probe loads Mini and runs two generation batches; past an hour the pace is already disqualifying.
PROBE_TIMEOUT = 3600
POLL = 120


def metered():
    """Month-to-date metered spend of the workspace, before credits."""
    summary = subprocess.run(
        ["modal", "billing", "summary", "--json"], capture_output=True, text=True, check=True
    ).stdout
    return float(json.loads(summary)["metered_cost"])


def require_budget(forecast):
    spent = metered()
    if spent + forecast > BUDGET["watchdog_metered_usd"]:
        raise RuntimeError(
            f"metered ${spent:.2f} plus this stage's ${forecast:.2f} passes the ${BUDGET['watchdog_metered_usd']:.0f} "
            "stop; raise the authorization before running it"
        )
    return spent


def stop_app(reason):
    subprocess.run(["modal", "app", "stop", APP, "--env", ENVIRONMENT, "--yes"], check=False)
    log({"event": "app_stopped", "reason": reason, "metered": metered()})


def watchdog(stopped):
    """Stops the app once metered spend reaches the cap; ``stopped`` is set when it fires."""

    def loop():
        while not stopped.is_set():
            try:
                spent = metered()
            except subprocess.CalledProcessError:
                spent = None
            if spent is not None and spent >= BUDGET["watchdog_metered_usd"]:
                stop_app(f"metered ${spent:.2f} reached the cap")
                stopped.set()
                return
            stopped.wait(POLL)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread


def guarded(stage):
    """Runs ``stage(stopped)`` under the metered-spend watchdog, which sets ``stopped`` when it stops the app."""
    stopped = threading.Event()
    watchdog(stopped)
    try:
        return stage(stopped)
    finally:
        stopped.set()


def log(entry):
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / "controller.jsonl").open("a") as stream:
        stream.write(json.dumps({"time": time.time(), **entry}, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps(entry, sort_keys=True) + "\n")
    sys.stdout.flush()


class Calls:
    """Modal calls keyed by request; a restarted controller reattaches to a call instead of repeating it."""

    def __init__(self):
        self.path = LOCAL / "controller/calls.json"
        self.ids = json.loads(self.path.read_text()) if self.path.is_file() else {}
        self.lock = threading.Lock()

    def spawn(self, name, *args, timeout=None, retries=None):
        """The call of ``name(*args)``, spawned once; ``timeout`` and ``retries`` override the function's own."""
        key = json_digest([name, *args])
        with self.lock:
            if key not in self.ids:
                function = modal.Function.from_name(APP, name, environment_name=ENVIRONMENT)
                if timeout is not None or retries is not None:
                    function = function.with_options(timeout=timeout, retries=retries)
                self.ids[key] = function.spawn(*args).object_id
                write_json(self.path, self.ids)
                log({"event": "spawned", "call": name, "args": list(args), "id": self.ids[key]})
        return modal.FunctionCall.from_id(self.ids[key])

    def forget(self, name, *args):
        with self.lock:
            self.ids.pop(json_digest([name, *args]), None)
            write_json(self.path, self.ids)

    def __call__(self, name, *args, **options):
        result = self.spawn(name, *args, **options).get()
        log({"event": "finished", "call": name, "args": list(args)})
        return result


def volume_text(path):
    """A file of the results volume, or ``None`` if it does not exist yet."""
    found = subprocess.run(
        ["modal", "volume", "get", VOLUME, f"/{ITERATION}/{path}", "-", "--env", ENVIRONMENT],
        capture_output=True,
        text=True,
        check=False,
    )
    if found.returncode != 0:
        return None
    # The CLI can append its own progress line to the streamed file.
    return "".join(line for line in found.stdout.splitlines(keepends=True) if not line.startswith("✓ "))


def mirror(path):
    text = volume_text(path)
    if text is None:
        raise FileNotFoundError(path)
    target = LOCAL / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return target


def calibrate(calls, stopped):
    """Plan 19a: the parent's calibration draws, generated and scored, become the reward's guards and copy slope,
    frozen in the file the protocol names; refuses to move once written."""
    require_budget(BUDGET["allocation_usd"]["calibration"])
    calls("calibrate_generate")
    calls("calibrate_score")
    if stopped.is_set():
        raise RuntimeError("the watchdog stopped the app during calibration")
    rows = read_jsonl(mirror("calibration/rows.jsonl"))
    entry = {
        "protocol": PROTOCOL_PATH.name,
        "pool_calibration_sha256": PROTOCOL["pool"]["calibration_sha256"],
        "rows_sha256": json_digest(rows),
        "kinds": reward_calibration(rows, PROTOCOL["reward"]),
    }
    path = PROTOCOL_PATH.with_name(PROTOCOL["reward"]["calibration"])
    if path.is_file() and json.loads(path.read_text()) != entry:
        raise ValueError(f"{path.name} is already frozen at other values")
    write_json(path, entry)
    log({"event": "calibration", **entry["kinds"]})
    return entry


def probe(calls, stopped):
    require_budget(BUDGET["allocation_usd"]["probe"])
    receipt = calls("train_arm", "probe", PROBE_STEPS, timeout=PROBE_TIMEOUT, retries=0)
    if stopped.is_set():
        raise RuntimeError("the watchdog stopped the app during the probe")
    # Plan 18 checks the merged snapshot vLLM serves; later plans time the in-process validation on the parent, which
    # every arm's verdicts pair against.
    exported = calls("export_step", "probe", PROBE_STEPS) if VLLM_VALIDATION else validate(calls, "parent", 0)
    metrics = read_jsonl(mirror("arm-probe/metrics.jsonl"))
    draws = read_jsonl(mirror("arm-probe/draws.jsonl"))
    mirror("arm-probe/received.jsonl")
    batches = PROBE_STEPS // STEPS_PER_GENERATION
    generation = [m["shade/generation_seconds"] for m in metrics if "shade/generation_seconds" in m]
    losses = [m["loss"] for m in metrics if "loss" in m]
    found = {
        "receipt": receipt,
        "export": exported,
        "seconds_per_batch": (receipt["seconds"] - receipt["load_seconds"]) / batches,
        "generation_seconds": generation,
        "losses": losses,
        "grad_norms": [m["grad_norm"] for m in metrics if "grad_norm" in m],
        "kinds": {k: sum(d["kind"] == k for d in draws) for k in ("valid", "short", "cut")},
        # Plan 19a: draw kinds and guard refusals per brief register.
        "brief_kinds": {
            b: {
                **{k: sum(d["kind"] == k for d in draws if d["brief_kind"] == b) for k in ("valid", "short", "cut")},
                "guarded": dict(Counter(d["guard"] for d in draws if d["brief_kind"] == b and d["guard"])),
            }
            for b in sorted({d["brief_kind"] for d in draws if d.get("brief_kind")})
        },
        "rewards_finite": all(d["reward"] is None or math.isfinite(d["reward"]) for d in draws),
        # TRL's clipped-ratio shares; the protocol moves to sequence-level ratios past 5%.
        "clip_ratios": {
            k: [m[k] for m in metrics if k in m]
            for k in sorted({k for m in metrics for k in m})
            if k.startswith("clip_ratio/")
        },
        "kl": [m["kl"] for m in metrics if "kl" in m],
    }
    write_json(LOCAL / "probe.json", found)
    log({"event": "probe", **{k: v for k, v in found.items() if k not in ("receipt", "export")}})
    return found


def length():
    """Each arm's optimizer steps within its allocation at the probe's measured pace; refuses to move once written."""
    found = json.loads((LOCAL / "probe.json").read_text())
    if found["receipt"]["resumed_from"] or found["receipt"]["global_step"] != PROBE_STEPS:
        raise ValueError("the probe's receipt does not time one uninterrupted run of its steps")
    if not all(math.isfinite(x) for x in found["losses"]) or not found["rewards_finite"]:
        raise ValueError("the probe produced a non-finite loss or reward")
    if found["receipt"]["peak_allocated_gib"] >= 90 or not any(g > 0 for g in found["grad_norms"]):
        raise ValueError("the probe ran out of headroom or never moved the adapter")
    moved = found["receipt"].get("adapter_movement", {})
    halves = ("attention", "experts") if "final_halo_adapter_sha256" in found["receipt"] else ("attention",)
    if moved and not all(moved[half] > 0 for half in halves):
        raise ValueError(f"the probe left an adapter half at its initialization: {moved}")
    hours = BUDGET["allocation_usd"][f"arm_{MAIN_ARM}"] / USD_PER_GPU_HOUR
    batches = int((hours * 3600 - found["receipt"]["load_seconds"]) // (PACE_MARGIN * found["seconds_per_batch"]))
    if batches < 20:
        raise ValueError(f"only {batches} generation batches fit an arm's allocation")
    available = len(generation_order(read_jsonl(LOCAL / "pool/train.jsonl"))) // BRIEFS_PER_GENERATION
    batches = min(batches, available, PROTOCOL["gates"].get("max_generation_batches", available))
    entry = {
        "max_steps": STEPS_PER_GENERATION * batches,
        "generation_batches": batches,
        "seconds_per_batch": found["seconds_per_batch"],
        "usd_per_gpu_hour": USD_PER_GPU_HOUR,
        "pace_margin": PACE_MARGIN,
        "briefs": BRIEFS_PER_GENERATION * batches,
        "validation_steps": [STEPS_PER_GENERATION * round(batches * q) for q in (0.25, 0.5, 0.75, 1)],
        # A quarter over the allocation's hours per attempt; the watchdog bounds the total.
        "timeout_seconds": min(86400, int(1.25 * hours * 3600)),
    }
    if LENGTH.is_file() and json.loads(LENGTH.read_text()) != entry:
        raise ValueError("the arms' length is already frozen at another value")
    write_json(LENGTH, entry)
    return entry


def validate(calls, run, step):
    if not VLLM_VALIDATION:
        summary = calls("validate_inprocess", run, step)
    else:
        if run != "parent":
            calls("export_step", run, step)
        calls("validate_generate", run, step)
        summary = calls("validate_score", run, step)
    mirror(f"validation/{run}-s{step:04d}/rows.jsonl")
    if VLLM_VALIDATION and run != "parent" and step != json.loads(LENGTH.read_text())["max_steps"]:
        calls("prune_snapshot", run, step)
    log({"event": "validation", "run": run, "step": step, **summary})
    return read_jsonl(LOCAL / f"validation/{run}-s{step:04d}/rows.jsonl")


def saved_steps(arm):
    saved = volume_text(f"arm-{arm}/saved.jsonl") or ""
    return {json.loads(line)["step"] for line in saved.splitlines() if line}


def watch(calls, arm, stopped):
    """Train ``arm`` to the frozen length, validating each quarter checkpoint as it lands; two stop signals in a row
    cancel the arm, and so does any failure of this controller."""
    plan = json.loads(LENGTH.read_text())
    require_budget(BUDGET["allocation_usd"][f"arm_{arm}"])
    parent = validate(calls, "parent", 0)
    training = calls.spawn("train_arm", arm, plan["max_steps"], timeout=plan["timeout_seconds"], retries=1)
    try:
        pending, signals = list(plan["validation_steps"]), []
        while pending:
            if stopped.is_set():
                raise RuntimeError("the watchdog stopped the app")
            if pending[0] not in saved_steps(arm):
                try:
                    training.get(timeout=0)
                except TimeoutError:
                    time.sleep(POLL)
                    continue
                if pending[0] not in saved_steps(arm):
                    raise RuntimeError(f"arm {arm} finished without saving step {pending[0]}")
            step = pending.pop(0)
            found = verdict(parent, validate(calls, arm, step))
            write_json(LOCAL / f"validation/{arm}-s{step:04d}/verdict.json", found)
            log({"event": "verdict", "arm": arm, "step": step, **{k: v for k, v in found.items() if k != "parent"}})
            signals.append(found["stop_signal"])
            if signals[-2:] == [True, True]:
                training.cancel()
                log({"event": "stop_rule", "arm": arm, "step": step})
                return found
        receipt = training.get()
    except BaseException:
        training.cancel()
        log({"event": "cancelled", "arm": arm})
        raise
    log({"event": "trained", "arm": arm, **receipt})
    return found


def final(calls, arms, stopped):
    plan = json.loads(LENGTH.read_text())
    require_budget(BUDGET["allocation_usd"]["final_panel"])
    # Plan 18 pairs against iteration 17's vLLM answers of step 875; later plans answer with the parent in-process.
    parent = "step-875" if VLLM_VALIDATION else "parent"
    if not VLLM_VALIDATION:
        calls("final_inprocess", parent, 0)
    found = {parent: calls("final_score", parent)}
    for arm in arms:
        calls("final_generate" if VLLM_VALIDATION else "final_inprocess", arm, plan["max_steps"])
        found[arm] = calls("final_score", arm)
        mirror(f"final/{arm}/gpttrace-17/readings.jsonl")
    mirror(f"final/{parent}/gpttrace-17/readings.jsonl")
    write_json(LOCAL / "final.json", found)
    log({"event": "final", **found})
    return found


def wandb_sync(arm):
    """Replay an arm's per-step TRL logs and per-batch draw statistics into its private W&B run."""
    import wandb  # noqa: PLC0415 -- the replay runs only where W&B is installed
    from paper_metrics import PROJECT, private_project  # noqa: PLC0415

    metrics = read_jsonl(mirror(f"arm-{arm}/metrics.jsonl"))
    draws = read_jsonl(mirror(f"arm-{arm}/draws.jsonl"))
    api = wandb.Api(timeout=15)
    entity = os.getenv("WANDB_ENTITY") or api.viewer.username
    private_project(api, entity)
    rows = {}
    for m in metrics:
        rows.setdefault(m["step"], {}).update({k: v for k, v in m.items() if isinstance(v, (int, float))})
    for step in sorted({d["step"] for d in draws}):
        batch = [d for d in draws if d["step"] == step]
        margins = [d["gpttrace"] for d in batch if d["gpttrace"] is not None]
        rows.setdefault(step, {}).update(
            {
                "draws/valid": sum(d["kind"] == "valid" for d in batch),
                "draws/short": sum(d["kind"] == "short" for d in batch),
                "draws/cut": sum(d["kind"] == "cut" for d in batch),
                "draws/gpttrace_mean": sum(margins) / len(margins) if margins else None,
                "draws/words_mean": sum(d["words"] for d in batch) / len(batch),
            }
        )
    run = wandb.init(
        project=PROJECT,
        entity=entity,
        group=ITERATION,
        name=f"{ITERATION}-{arm}",
        id=json_digest([ITERATION, arm])[:20],
        resume="allow",
        dir=LOCAL,
        settings=wandb.Settings(console="off", disable_git=True, disable_code=True, save_code=False),
    )
    for step in sorted(rows):
        if step > run.step - 1:
            run.log({k: v for k, v in rows[step].items() if v is not None and k != "step"}, step=step)
    url = run.url
    run.finish()
    return url


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("calibrate", "probe", "length", "watch", "gate", "final", "wandb"))
    cli.add_argument("arms", nargs="*", choices=(*ARMS, "probe"))
    options = cli.parse_args()
    calls = Calls()
    if options.stage == "calibrate":
        guarded(lambda stopped: calibrate(calls, stopped))
    elif options.stage == "probe":
        guarded(lambda stopped: probe(calls, stopped))
    elif options.stage == "length":
        log({"event": "length", **length()})
    elif options.stage == "watch":
        (arm,) = options.arms
        write_json(LOCAL / f"verdict-{arm}.json", guarded(lambda stopped: watch(calls, arm, stopped)))
    elif options.stage == "gate":
        plan = json.loads(LENGTH.read_text())
        parent = read_jsonl(LOCAL / "validation/parent-s0000/rows.jsonl")
        found = verdict(parent, read_jsonl(LOCAL / f"validation/{MAIN_ARM}-s{plan['max_steps']:04d}/rows.jsonl"))
        write_json(LOCAL / "gate.json", found)
        log({"event": "gate", **found})
    elif options.stage == "final":
        guarded(lambda stopped: final(calls, options.arms, stopped))
    else:
        for arm in options.arms:
            log({"event": "wandb", "arm": arm, "url": wandb_sync(arm)})
