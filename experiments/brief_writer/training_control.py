"""Reserve the worst-case cost of a Modal training stage before starting it, in a ledger that survives host restarts."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal
from journal import host_lock
from records import file_sha256, write_json

APP = "halo-inkling-writer-training"
ROOT = Path(__file__).resolve().parents[2] / "out/inkling-writing-v1"
CAP = 50
POLICY_PROMPTS = "11340f6e94488f825c7069ced9a520429f5dffe856d8fae4c0d0eb52e0c8a573"
# Upper estimate covers the allocated RTX, up to 4 CPU cores and 128 GiB of RAM.
HOURLY = 6.00
OVERHEAD = 300
TIMEOUT = {
    "train_pilot": 1200,
    "train_full": 3600,
    "generate": 2400,
    "grade": 3600,
    "export": 1800,
    "prose_screen": 1200,
    "policy_draws": 2400,
}
HOLDOUT_TIMEOUT = {"generate": 2 * 3600, "grade": 8 * 3600}


def stage_timeout(stage, *args):
    if stage in HOLDOUT_TIMEOUT and len(args) >= 3 and args[0] == "full" and args[2] == "holdout":
        return HOLDOUT_TIMEOUT[stage]
    return TIMEOUT[stage]


def spawn_stage(application, stage, args, timeout):
    fn = modal.Function.from_name(application, stage, environment_name="main")
    if application == APP and stage in HOLDOUT_TIMEOUT and timeout != TIMEOUT[stage]:
        fn = fn.with_options(timeout=timeout)
    return fn.spawn(*args)


def prerequisites(worker, *args):
    if worker == "prose_screen" and not args:
        return [("generate", "full", "dpo-mage", "development")]
    if worker == "prose_screen" and args == ("helpsteer2",):
        return [("prose_screen",)]
    if worker == "policy_draws" and args == (POLICY_PROMPTS,):
        return [("prose_screen", "helpsteer2")]
    if worker == "prose_screen" and args == ("derived",):
        return [("policy_draws", POLICY_PROMPTS)]
    if args[:3] == ("full", "vanilla", "holdout") and args[3:] in ((), ("17",), ("29",), ("43",)):
        if worker == "generate":
            return []
        if worker == "grade":
            return [("generate", *args)]
    methods = ("sft", "dpo", "dpo-base", "dpo-mage", "dpo-human")
    if worker in ("train_full", "train_pilot") and len(args) == 1 and args[0] in methods:
        size = "full" if worker == "train_full" else "pilot"
        required = [("train_pilot", args[0])] if size == "full" else []
        if args[0] == "dpo-human":
            required.append(("prose_screen",))
        elif args[0] != "sft":
            required.append(("generate", size, "sft", "screen"))
        if args[0] == "dpo-base" and size == "pilot":
            required.extend(("generate", "full", method, "development") for method in ("sft", "dpo"))
        if args[0] == "dpo-mage" and size == "pilot":
            required.append(("generate", "full", "dpo-base", "development"))
        return required
    if len(args) < 2 or args[0] not in ("pilot", "full") or args[1] not in methods:
        raise ValueError("invalid experiment stage")
    size, method, *rest = args
    if worker == "export" and not rest:
        return [("train_" + size, method)]
    if not rest or len(rest) > 2 or (len(rest) == 2 and rest[1] not in ("17", "29", "43")):
        raise ValueError("invalid evaluation request")
    suite = rest[0]
    if worker == "generate" and (size, method, rest) == ("full", "sft", ["extra-draws"]):
        return [("generate", size, method, "draws"), ("generate", "pilot", method, "screen")]
    if worker == "generate" and method == "sft" and rest == ["screen"]:
        return [("generate", size, method, "draws")] + (
            [("generate", "pilot", "sft", "screen")] if size == "full" else []
        )
    if worker == "generate" and (
        (method == "sft" and rest == ["draws"]) or suite in ("smoke", "development", "ifeval", "holdout")
    ):
        required = [("export", size, method)]
        if rest == ["draws"] and size == "full":
            required.append(("generate", "pilot", "sft", "draws"))
        return required
    if worker == "grade" and suite in ("smoke", "development", "holdout"):
        return [("generate", *args)]
    raise ValueError("invalid worker or suite")


def reconcile(file, ledger):
    for entry in ledger:
        if entry["state"] != "running":
            continue
        call = modal.FunctionCall.from_id(entry["call_id"])
        graph = call.get_call_graph()
        if not graph or graph[0].status.name == "PENDING":
            continue
        if graph[0].status.name == "SUCCESS":
            result = call.get(timeout=5)
            entry.update(state="done", result=result)
        elif graph[0].status.name in {"FAILURE", "INIT_FAILURE", "TERMINATED", "TIMEOUT"}:
            entry.update(state="failed", error=graph[0].status.name)
        else:
            raise ValueError(f"unrecognized Modal input status {graph[0].status}")
        entry["charge_upper"] = min(
            entry["charge_upper"], (time.time() - entry["started"] + OVERHEAD) * entry.get("hourly", HOURLY) / 3600
        )
        write_json(file, ledger)


def finalist(root, ledger):
    """Freeze the qualifying adapter before spending on any final assignment."""
    eligible = []
    for entry in ledger:
        key = entry["key"]
        if entry["state"] != "done" or len(key) != 4 or (key[0], key[1], key[3]) != ("grade", "full", "development"):
            continue
        method = key[2]
        folder = root / "full" / method
        comparison = folder / "comparison/comparison.json"
        report = json.loads(comparison.read_bytes())
        if report["inputs"]["candidate"]["17"]["report_sha256"] != entry["result"]["report_sha256"]:
            raise ValueError("the development comparison differs from the completed grading job")
        if not report["observed_development_gate"]:
            continue
        adapter = report["writers"]["candidate"]["adapter"]["adapter_model.safetensors"]
        if adapter != json.loads((folder / "trained.json").read_bytes())["adapter_sha256"]:
            raise ValueError("the development comparison scored a different adapter")
        panels = report["development"]
        rank = (
            panels["all"]["complete_unflagged"]["candidate_minus_base"],
            panels["tellmeastory"]["quality"]["candidate_minus_base"],
            -int(method == "dpo"),
        )
        eligible.append((rank, method, adapter, file_sha256(comparison)))
    if not eligible:
        raise ValueError("no completed writer passed the development gate")
    _, method, adapter, digest = max(eligible)
    selected = {"method": method, "adapter_sha256": adapter, "development_comparison_sha256": digest}
    path = root / "full/finalist.json"
    if path.exists() and json.loads(path.read_bytes()) != selected:
        raise ValueError("the selected writer changed after the final partition was opened")
    write_json(path, selected)
    return method


def submit(file, ledger, key):
    if any(r["state"] == "submitting" for r in ledger):
        raise ValueError("unconfirmed submission requires reconciliation before further spending")
    missing = set(prerequisites(*key)) - {tuple(r["key"]) for r in ledger if r["state"] == "done"}
    if missing:
        raise ValueError(f"missing completed prerequisite: {sorted(missing)}")
    if (
        key[0] in ("train_full", "train_pilot")
        and key[1] == "dpo-human"
        and not any(
            r["key"][0] == "prose_screen" and r["state"] == "done" and r["result"]["qualifies"] for r in ledger
        )
    ):
        raise ValueError("the collected writing preferences missed the training minimum")
    hourly = 1.50 if key[0] == "export" else HOURLY
    timeout = stage_timeout(*key)
    reserve = (timeout + OVERHEAD) * hourly / 3600
    if sum(r["charge_upper"] for r in ledger) + reserve > CAP:
        raise ValueError("this job exceeds the remaining $50 compute reservation")
    if (
        key[0] in ("generate", "grade")
        and key[3] in ("holdout", "ifeval")
        and (key[1] != "full" or key[2] not in (finalist(file.parent, ledger), "vanilla"))
    ):
        raise ValueError("the final assignments require the selected full writer")
    entry = {
        "key": key,
        "started": time.time(),
        "state": "submitting",
        "charge_upper": reserve,
        "hourly": hourly,
    }
    ledger.append(entry)
    write_json(file, ledger)
    call = spawn_stage(APP, key[0], key[1:], timeout)
    entry.update(state="running", call_id=call.object_id)
    write_json(file, ledger)


def stages(recovery=None):
    if recovery:
        yield ["train_pilot", recovery]
        yield ["train_full", recovery]
        yield ["export", "full", recovery]
        yield ["generate", "full", recovery, "development"]
        yield ["grade", "full", recovery, "development"]
        return
    yield ["train_pilot", "sft"]
    yield ["train_full", "sft"]
    for size in ("pilot", "full"):
        yield ["export", size, "sft"]
        yield ["generate", size, "sft", "draws"]
        yield ["generate", size, "sft", "screen"]
        yield ["train_" + size, "dpo"]
        if size == "full":
            yield ["export", size, "dpo"]
            for method in ("sft", "dpo"):
                yield ["generate", size, method, "development"]
                yield ["grade", size, method, "development"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["start", "status", "advance", "watch"])
    parser.add_argument("worker", choices=TIMEOUT, nargs="?")
    parser.add_argument("args", nargs="*")
    parser.add_argument("--retry", action="store_true")
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument(
        "--direct-dpo",
        action="store_const",
        dest="recovery",
        const="dpo-base",
        help="advance the direct-DPO recovery after both original endpoints miss the development gate",
    )
    recovery.add_argument(
        "--mage-dpo",
        action="store_const",
        dest="recovery",
        const="dpo-mage",
        help="advance the registered training-detector tie comparison after direct DPO misses the gate",
    )
    recovery.add_argument(
        "--human-dpo",
        action="store_const",
        dest="recovery",
        const="dpo-human",
        help="run the human-ranked follow-up after the prose and coverage gates",
    )
    args = parser.parse_args()
    if args.recovery and args.command not in ("advance", "watch"):
        parser.error("recovery switches apply to advance and watch")
    if not os.environ.get("MODAL_PROFILE"):
        parser.error("set MODAL_PROFILE to the Modal profile whose workspace holds the results volume")
    if args.command == "start" and not args.worker:
        parser.error("start requires a worker")
    if args.command == "watch":
        while True:
            command = [sys.executable, __file__, "advance"]
            if args.recovery:
                command.append(
                    {"dpo-base": "--direct-dpo", "dpo-mage": "--mage-dpo", "dpo-human": "--human-dpo"}[args.recovery]
                )
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            entries = json.loads(result.stdout)
            latest = {tuple(r["key"]): r["state"] for r in entries}
            print(  # noqa: T201 -- live monitor
                json.dumps(
                    {
                        "states": {"/".join(k): v for k, v in latest.items()},
                        "reserved_or_used_upper_usd": round(sum(r["charge_upper"] for r in entries), 3),
                    }
                ),
                flush=True,
            )
            if all(latest.get(tuple(key)) == "done" for key in stages(args.recovery)):
                return
            if not any(v == "running" for v in latest.values()):
                raise RuntimeError("no runnable work: inspect failed stages and their logs")
            time.sleep(30)
    ROOT.mkdir(parents=True, exist_ok=True)
    file = ROOT / "compute.json"
    with host_lock(file, blocking=True):
        ledger = json.loads(file.read_bytes()) if file.exists() else []
        reconcile(file, ledger)
        pending = list(stages(args.recovery)) if args.command == "advance" else [[args.worker, *args.args]]
        for key in pending if args.command != "status" else []:
            matching = [r for r in ledger if r["key"] == key]
            if matching and not (args.command == "start" and args.retry and matching[-1]["state"] == "failed"):
                continue
            if args.command == "advance":
                done = {tuple(r["key"]) for r in ledger if r["state"] == "done"}
                if not set(prerequisites(*key)) <= done:
                    continue
                limit = 2 if key[0] in ("generate", "grade") else 1
                if sum(r["state"] == "running" and r["key"][0] == key[0] for r in ledger) >= limit:
                    continue
            submit(file, ledger, key)
        print(json.dumps(ledger, indent=2))  # noqa: T201 -- CLI output


if __name__ == "__main__":
    main()
