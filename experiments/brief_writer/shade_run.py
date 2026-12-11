"""Drive iteration 17 on Modal from this machine: the parent batch, the smoke arm, both arms and the forgetting rule."""

import argparse
import json
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import modal
from records import json_digest, tree_digest, write_json
from shade_forgetting import PROBE_STEPS, lost

APP = "halo-inkling-shade-17"
ENVIRONMENT = "main"
VOLUME = "halo-inkling-writing-v3-results"
CASH_LIMIT = 50.0  # the participant's billed-cash authorization for iteration 17, beyond Modal credit
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LOCAL = REPO / "out/inkling-writing-v1/iteration-17"


def local_sources():
    """The committed revision and source digests the deployed stages must match."""
    git = ["git", "-C", str(REPO)]
    dirty = subprocess.run(
        [*git, "status", "--porcelain", "--", "halo", "experiments/brief_writer"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {
        "commit": subprocess.run(
            [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip(),
        "clean": not dirty.strip(),
        "halo": tree_digest(REPO / "halo"),
        "experiment": tree_digest(HERE),
    }


def billed():
    """Month-to-date billed cash of the workspace, after credits."""
    summary = subprocess.run(
        ["modal", "billing", "summary", "--json"], capture_output=True, text=True, check=True
    ).stdout
    return float(json.loads(summary)["billed_cost"])


def require_funding():
    cash = billed()
    if cash >= CASH_LIMIT:
        raise RuntimeError(
            f"billed cash ${cash:.2f} reached the ${CASH_LIMIT:.0f} authorization; stopping before more work"
        )
    return cash


def mirror(*paths):
    """Copy volume paths under iteration-17 into the same place in the local private tree."""
    for path in paths:
        target = LOCAL / path
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "modal",
                "volume",
                "get",
                VOLUME,
                f"/iteration-17/{path}",
                str(target.parent),
                "--env",
                ENVIRONMENT,
                "--force",
            ],
            capture_output=True,
            check=True,
        )


def in_parallel(jobs):
    """Run named callables on threads; returns each result or its traceback."""
    outcome, threads = {}, []

    def work(name, job):
        try:
            outcome[name] = job()
        except Exception:
            outcome[name] = {"error": traceback.format_exc()}

    for name, job in jobs.items():
        threads.append(threading.Thread(target=work, args=(name, job)))
        threads[-1].start()
    for thread in threads:
        thread.join()
    return outcome


class Calls:
    """Modal calls keyed by request; a restarted controller reattaches to a call still running instead of repeating it."""

    def __init__(self, folder):
        self.folder = folder
        self.lock = threading.Lock()
        self.path = folder / "calls.json"
        self.ids = json.loads(self.path.read_text()) if self.path.is_file() else {}

    def _save(self):
        write_json(self.path, self.ids)

    def __call__(self, name, *args):
        key = json_digest([name, *args])
        with self.lock:
            call_id = self.ids.get(key)
            if call_id is None:
                call = modal.Function.from_name(APP, name, environment_name=ENVIRONMENT).spawn(*args)
                self.ids[key] = call.object_id
                self._save()
            else:
                call = modal.FunctionCall.from_id(call_id)
        started = time.time()
        try:
            result = call.get()
        except modal.exception.OutputExpiredError:
            with self.lock:
                self.ids.pop(key)
                self._save()
            return self(name, *args)
        except Exception:
            with self.lock:
                self.ids.pop(key, None)
                self._save()
            raise
        entry = {"name": name, "args": list(args), "call_id": call.object_id, "waited_s": time.time() - started}
        with self.lock, (self.folder / "ledger.jsonl").open("a") as ledger:
            ledger.write(json.dumps({**entry, "result": result}, sort_keys=True) + "\n")
        print(json.dumps({**entry, "time": time.strftime("%H:%M:%S")}), flush=True)  # noqa: T201
        return result


def parent(calls):
    """The shared update-1 batch and the parent's counts on both probe panels."""
    path = LOCAL / "parent-probes.json"
    if path.is_file():
        return json.loads(path.read_text())
    batch = calls("rollout", "parent", 1, ["probes-1", "probes-2"])
    counts = {panel: calls("probe_report", batch["path"], panel) for panel in ("probes-1", "probes-2")}
    write_json(path, {"batch": batch, **counts})
    return json.loads(path.read_text())


class Arm:
    def __init__(self, calls, arm, baseline, source):
        self.calls, self.arm, self.baseline, self.source = calls, arm, baseline, source
        self.folder = LOCAL / f"arm-{arm}"
        self.folder.mkdir(parents=True, exist_ok=True)
        events = self.events()
        self.stopped = next((e["step"] for e in events if e.get("action") == "stop"), None)
        last = events[-1] if events else {}
        self.alert = {"step": last["step"], "severe": last["severe"]} if last.get("action") == "alert" else None

    def events(self):
        path = self.folder / "forgetting.jsonl"
        return [json.loads(line) for line in path.open()] if path.is_file() else []

    def log(self, row):
        with (self.folder / "metrics.jsonl").open("a") as out:
            out.write(json.dumps(row, sort_keys=True) + "\n")

    def forgetting(self, step, batch):
        """Apply the registered rule after the probes of ``step``; returns True when the arm must stop."""
        counts = self.calls("probe_report", batch["path"], "probes-1")
        severe = lost(counts, self.baseline["probes-1"])
        event = {"step": step, "panel": "probes-1", "counts": counts, "severe": severe}
        stop = False
        if self.alert is not None and step == self.alert["step"] + 4:
            still = sorted(set(severe) & set(self.alert["severe"]))
            fresh = sorted(set(severe) - set(still))
            self.alert = None
            event["action"] = "cleared"
            if still:
                confirm = self.calls("probe", self.arm, step, "probes-2")
                second = self.calls("probe_report", confirm["path"], "probes-2")
                confirmed = sorted(set(still) & set(lost(second, self.baseline["probes-2"])))
                event["confirmation"] = {"counts": second, "confirmed": confirmed}
                stop = bool(confirmed)
                event["action"] = "stop" if stop else "continue"
            if not stop and fresh and step < 32:
                self.alert = {"step": step, "severe": fresh}  # a capability first lost here starts its own alert
                event["action"] = "alert"
        elif severe and self.alert is None and step < 32:
            self.alert = {"step": step, "severe": severe}
            event["action"] = "alert"
        with (self.folder / "forgetting.jsonl").open("a") as out:
            out.write(json.dumps(event, sort_keys=True) + "\n")
        return stop

    def run(self, last):
        if self.stopped is not None:
            return self.stopped
        done = (
            {json.loads(line)["update"] for line in (self.folder / "metrics.jsonl").open()}
            if (self.folder / "metrics.jsonl").is_file()
            else set()
        )
        for update in range(1, last + 1):
            step = update - 1
            panels = ["probes-1"] if step in PROBE_STEPS else []
            require_funding()
            batch = self.calls("rollout", self.arm, update, panels)
            if panels and step not in self.probed() and self.forgetting(step, batch):
                return step
            if self.source is None:
                receipt = self.calls("train", self.arm, update)
            else:
                code = {k: self.source[k] for k in ("halo", "experiment")}
                receipt = self.calls("train", self.arm, update, code)
                if {k: receipt["source"][k] for k in code} != code:
                    raise RuntimeError(f"update {update} ran other code than the local commit; redeploy from it")
            snapshot = self.calls("export", self.arm, update)
            if update not in done:
                self.log(
                    {
                        "update": update,
                        "rollout": batch,
                        "train": receipt,
                        "export": {k: snapshot.get(k) for k in ("path", "update", "seconds", "adapter")},
                    }
                )
        if last == 32 and 32 not in self.probed():
            batch = self.calls("rollout", self.arm, 33, ["probes-1"])
            self.forgetting(32, batch)
        return last

    def probed(self):
        return {event["step"] for event in self.events()}


def run_arms(calls, arms, last, baseline, source):
    outcome = in_parallel({arm: lambda arm=arm: Arm(calls, arm, baseline, source).run(last) for arm in arms})
    return {arm: value if isinstance(value, dict) else {"last_update": value} for arm, value in outcome.items()}


def development(calls, update):
    """Generate, grade and read both arms' development answers after ``update`` and mirror them locally."""
    require_funding()

    def arm_job(arm):
        answers = calls("development", arm, update)
        parts = in_parallel(
            {
                "grade": lambda: calls("grade_development", arm, update),
                **{d: lambda d=d: calls("detect_development", arm, update, d) for d in ("conpara", "binoculars")},
            }
        )
        if any("error" in v for v in parts.values()):
            return {"answers": answers, **parts}
        folder = f"arm-{arm}/development-u{update:02d}"
        mirror(folder, folder + "-scored", f"arm-{arm}/snapshots/u{update:02d}.json")
        return {"answers": answers, **parts}

    return in_parallel({arm: lambda arm=arm: arm_job(arm) for arm in "AB"})


def grade_ifeval(folder):
    """Grade one writer's mirrored IFEval answers with the pinned official scorer, on this machine's CPU."""
    subprocess.run(
        [
            *("uv", "run", "--no-project", "--python", "3.12", "--script", str(HERE / "ifeval.py"), "grade"),
            *("--cache", str(REPO / "out/inkling-writing-v1/ifeval-cache")),
            *("--answers", str(folder / "answers.jsonl"), "--out", str(folder / "report.json")),
        ],
        check=True,
    )


def terminal_update(arm):
    """The arm's last completed update: 32, or the probe step at a confirmed forgetting stop."""
    return Arm(None, arm, None, None).stopped or 32


def final(calls):
    """Freeze both terminal writers, then answer, grade and read the sealed panel and IFEval; mirror it all locally."""
    require_funding()
    terminals = {arm: calls("freeze_terminal", arm, terminal_update(arm)) for arm in "AB"}

    def writer_seed(writer, seed):
        answers = calls("final_generate", writer, seed)
        parts = in_parallel(
            {
                "grade": lambda: calls("final_grade", writer, seed),
                **{d: lambda d=d: calls("final_detect", writer, seed, d) for d in ("conpara", "binoculars")},
            }
        )
        return {"answers": answers, **parts}

    jobs = {
        f"{writer}/seed-{seed}": lambda w=writer, s=seed: writer_seed(w, s)
        for writer in ("vanilla", "step-875", "A", "B")
        for seed in (17, 29, 43)
    }
    jobs.update({f"{arm}/ifeval": lambda arm=arm: calls("final_ifeval", arm) for arm in "AB"})
    outcome = in_parallel(jobs)
    if not any("error" in json.dumps(v) for v in outcome.values()):
        mirror("final", *(f"arm-{arm}/{name}" for arm in "AB" for name in ("terminal.json", "ifeval-17")))
        for arm in "AB":
            grade_ifeval(LOCAL / f"arm-{arm}/ifeval-17")
    return {"terminals": terminals, **outcome}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("parent", "smoke", "arms", "development", "final"))
    cli.add_argument("--last", type=int, default=32)
    cli.add_argument("--update", type=int, choices=(16, 32), help="development evaluation step")
    cli.add_argument("--arms", default="AB")
    args = cli.parse_args(argv)
    folder = LOCAL / "controller"
    folder.mkdir(parents=True, exist_ok=True)
    calls = Calls(folder)
    baseline = parent(calls) if args.stage in ("parent", "arms") else None
    if args.stage == "parent":
        result = baseline
    elif args.stage == "development":
        if args.update is None:
            cli.error("development requires --update")
        result = development(calls, args.update)
    elif args.stage == "final":
        result = final(calls)
    elif args.stage == "smoke":
        result = run_arms(calls, ["S"], args.last, None, None)
    else:
        source = local_sources()
        if not source["clean"]:
            cli.error("commit halo/ and experiments/brief_writer/ and redeploy before training the registered arms")
        with (folder / "launches.jsonl").open("a") as out:
            out.write(json.dumps({**source, "arms": args.arms, "last": args.last, "time": time.time()}) + "\n")
        result = run_arms(calls, list(args.arms), args.last, baseline, source)
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 1 if '"error"' in json.dumps(result) else 0


if __name__ == "__main__":
    sys.exit(main())
