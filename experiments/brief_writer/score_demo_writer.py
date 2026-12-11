"""Score the demo's run A writer on the sealed story panel exactly as step 875 was scored, under a metered-spend cap.

Each seed's answers, critic grades and full-document ConPara and Binoculars readings are made by iteration 17's final
stages, mirrored into the local private tree, and compared with the saved vanilla and step-875 answers.
"""

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

from records import read_jsonl, write_json, write_jsonl
from shade_final import compare, counts, ifeval_paired, writer_rows
from shade_run import APP, ENVIRONMENT, LOCAL, REPO, Calls, grade_ifeval, in_parallel, mirror
from splits import read_final
from transformers import PreTrainedTokenizerFast

WRITER = "run-a"
BASELINES = ("vanilla", "step-875")
DETECTORS = ("conpara", "binoculars")
POLL_SECONDS = 60
FINAL = LOCAL / "final"
OUT = REPO / "out/inkling-writing-v1/run-a-final"
# The step-875 adapter every saved step-875 answer and its IFEval report carry.
STEP_875_ADAPTER = {
    "adapter_config.json": "0f6f76b84604133c527c12176604e36f5ceae91932406e91e133de0d0a50b8f2",
    "adapter_model.safetensors": "60f7833a6556556cddea020df4bd3c5f4939bd5a5fd7f9c44fd11b368ade248f",
}


def metered():
    """Month-to-date metered spend of the workspace, before credits."""
    summary = subprocess.run(
        ["modal", "billing", "summary", "--json"], capture_output=True, text=True, check=True
    ).stdout
    return float(json.loads(summary)["metered_cost"])


def watchdog(cap, stopped):
    """Stop the app once metered spend reaches ``cap``; ``stopped`` is set when it fires."""

    def watch():
        while not stopped.is_set():
            spent = metered()
            if spent >= cap:
                subprocess.run(["modal", "app", "stop", APP, "--env", ENVIRONMENT], check=False)
                print(json.dumps({"event": "stopped", "metered": spent, "cap": cap}), flush=True)  # noqa: T201
                stopped.set()
                return
            time.sleep(POLL_SECONDS)

    threading.Thread(target=watch, daemon=True).start()


def score_seed(calls, seed):
    """Answers at ``seed``, then the critic and both detectors in parallel, mirrored locally."""
    answers = calls("final_generate", WRITER, seed)
    parts = in_parallel(
        {
            "grade": lambda: calls("final_grade", WRITER, seed),
            **{d: lambda d=d: calls("final_detect", WRITER, seed, d) for d in DETECTORS},
        }
    )
    failed = {name: part["error"] for name, part in parts.items() if "error" in part}
    if failed:
        raise RuntimeError(f"seed {seed} stages failed: {json.dumps(failed)}")
    mirror(f"final/{WRITER}/seed-{seed}", f"final/{WRITER}/seed-{seed}-scored")
    return {"answers": answers, **parts}


def score_ifeval(calls):
    calls("final_ifeval", WRITER)
    mirror(f"final/{WRITER}/ifeval-17")
    grade_ifeval(FINAL / WRITER / "ifeval-17")


def baseline_ifeval(name):
    """A baseline's verified IFEval report, as the registered comparison reads it."""
    audit = json.loads((LOCAL / "ifeval-audit/paired.json").read_text())["arms"][name]
    report = Path(audit["original_report"]).expanduser()
    return json.loads((report if report.is_absolute() else REPO / report).read_text())


def report(seeds):
    """Counts and paired differences of run A against both baselines at ``seeds``, from the mirrored files only."""
    prompts = read_final(FINAL)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(LOCAL / "assets/inkling-tokenizer")
    adapter = read_jsonl(FINAL / WRITER / f"seed-{seeds[0]}/answers.jsonl")[0]["settings"]["adapter"]
    expected = {"vanilla": None, "step-875": STEP_875_ADAPTER}
    rows, settings = {}, {}
    for name, weights in {**expected, WRITER: adapter}.items():
        rows[name], settings[name] = writer_rows(FINAL / name, prompts, weights, tokenizer, seeds=seeds)
    if any(s != settings["vanilla"] for s in settings.values()):
        raise ValueError("writers used different generation settings")
    write_jsonl(OUT / "run-a-rows.jsonl", rows[WRITER])
    result = {
        "seeds": list(seeds),
        "adapter": adapter,
        "settings": settings[WRITER],
        "counts": {name: counts(r) for name, r in rows.items()},
        "comparisons": {f"{WRITER}-minus-{name}": compare(rows[name], rows[WRITER]) for name in BASELINES},
    }
    ifeval = FINAL / WRITER / "ifeval-17/report.json"
    if ifeval.is_file():
        own = json.loads(ifeval.read_text())
        result["ifeval"] = {
            "overall": own["overall"],
            **{f"{WRITER}-minus-{name}": ifeval_paired(baseline_ifeval(name), own) for name in BASELINES},
        }
    write_json(OUT / f"report-seeds-{'-'.join(map(str, seeds))}.json", result)
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", type=int, nargs="+", choices=(17, 29, 43), default=[17])
    cli.add_argument("--budget", type=float, required=True, help="metered dollars this invocation may add")
    cli.add_argument("--ifeval", action="store_true", help="also answer and grade the 541 IFEval prompts")
    cli.add_argument("--report-only", action="store_true", help="compare already mirrored seeds, spending nothing")
    args = cli.parse_args(argv)
    (OUT / "controller").mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        start = metered()
        stopped = threading.Event()
        watchdog(start + args.budget, stopped)
        calls = Calls(OUT / "controller")
        jobs = {f"seed-{s}": lambda s=s: score_seed(calls, s) for s in args.seeds}
        if args.ifeval:
            jobs["ifeval"] = lambda: score_ifeval(calls)
        outcome = in_parallel(jobs)
        stopped.set()
        write_json(OUT / "controller/outcome.json", {"metered_start": start, "metered_end": metered(), **outcome})
        failed = {k: v["error"] for k, v in outcome.items() if isinstance(v, dict) and "error" in v}
        if failed:
            raise SystemExit(json.dumps(failed, indent=1))
    summary = report(args.seeds)
    print(json.dumps({"counts": summary["counts"], "ifeval": summary.get("ifeval", {}).get("overall")}, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
