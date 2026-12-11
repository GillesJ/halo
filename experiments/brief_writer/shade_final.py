"""Paired first-attempt comparison of writers on the sealed premises: the four registered writers with IFEval, one
writer at one seed as score_writer.sh leaves it, and any two writers aggregated from those per-seed folders."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import quantiles

import numpy as np
from compare import BOOTSTRAP_DRAWS, paired_summary
from generate import completion_spans
from records import file_sha256, index_by_id, read_jsonl, write_json, write_jsonl
from shade_probes import collapsed
from shade_schedule import SEED
from splits import read_final
from transfer_report import DETECTORS, answer_rows
from transformers import PreTrainedTokenizerFast

WRITERS = ("vanilla", "step-875", "A", "B")
SEEDS = (17, 29, 43)
COMPARISONS = (
    ("B", "step-875"),
    ("B", "A"),
    ("B", "vanilla"),
    ("A", "step-875"),
    ("A", "vanilla"),
    ("step-875", "vanilla"),
)
MEASURES = ("0.05", "0.01", "complete", "covered", "scorable_pass", "quality", "collapsed", "words")
BUDGET = 4096
STEP_875 = "full/dpo-pedrotti/checkpoints/checkpoint-875"
IFEVAL_AUDIT = "iteration-17/ifeval-audit"
THRESHOLDS = {d: Path(__file__).with_name("final-thresholds") / f"{d}.json" for d in DETECTORS}


def adapters(root):
    """The adapter hashes each writer's answers must carry: none, step 875's, and each arm's frozen terminal."""
    step = root / STEP_875
    found = {
        "vanilla": None,
        "step-875": {f: file_sha256(step / f) for f in ("adapter_config.json", "adapter_model.safetensors")},
    }
    for arm in ("A", "B"):
        terminal = json.loads((root / f"iteration-17/arm-{arm}/terminal.json").read_text())
        found[arm] = {f: terminal[f] for f in ("adapter_config.json", "adapter_model.safetensors")}
    return found


def writer_rows(folder, prompts, adapter, tokenizer, seeds=SEEDS):
    """Verified rows of one writer at each seed, each marked with its seed and repetition collapse."""
    rows, settings = [], None
    for seed in seeds:
        run = folder / f"seed-{seed}"
        if not run.is_dir():
            raise FileNotFoundError(f"{run}: no answers at seed {seed}")
        readings = {d: run / d / "readings.jsonl" for d in DETECTORS}
        found, spec = answer_rows(
            prompts,
            run / "answers.jsonl",
            run.with_name(run.name + "-scored") / "instances.jsonl",
            readings,
            THRESHOLDS,
            adapter,
            seed,
        )
        if settings not in (None, spec):
            raise ValueError(f"{folder}: seeds used different generation settings")
        settings = spec
        tokens = index_by_id(read_jsonl(run / "answers.jsonl"))
        for row in found:
            ids = tokens[row["id"]]["output_token_ids"]
            spans = completion_spans(tokenizer, ids, BUDGET)[0] or []
            visible = [t for start, end in spans for t in ids[start:end]]
            rows.append({**row, "seed": seed, "collapsed": int(bool(visible) and collapsed(visible))})
    return rows, settings


def clusters(base, candidate):
    """Premise clusters of ``[base, candidate]`` row pairs, the seeds of a premise kept together; every premise must
    carry the same seeds in both writers."""

    def grouped(rows):
        out = {}
        for row in rows:
            out.setdefault(row["group_id"], {})[row["seed"]] = row
        return out

    a, b = grouped(base), grouped(candidate)
    seeds = sorted({row["seed"] for row in base})
    if a.keys() != b.keys() or any(a[g].keys() != set(seeds) or b[g].keys() != set(seeds) for g in a):
        raise ValueError("writers cover different premises or seeds")
    return [[(a[g][s], b[g][s]) for s in seeds] for g in sorted(a)]


def compare(base, candidate):
    pairs = clusters(base, candidate)

    def measure(key, missing_values=None):
        pairs_of = [[[x[key], y[key]] for x, y in seeds] for seeds in pairs]
        return paired_summary(pairs_of, missing_values=missing_values, bootstrap_seed=SEED)

    return {key: measure(key) for key in MEASURES} | {"worst_case_quality": measure("quality", (10, 1))}


def counts(rows):
    return {
        "assigned": len(rows),
        **{k: sum(r[k] for r in rows) for k in ("0.05", "0.01", "complete", "covered", "collapsed")},
        "quality_scored": sum(r["quality"] is not None for r in rows),
        "quality_mean": float(np.mean(rated))
        if (rated := [r["quality"] for r in rows if r["quality"] is not None])
        else None,
        "word_quartiles": quantiles([r["words"] for r in rows], n=4, method="inclusive"),
        "detectors": {
            d: {
                "flags": sum(r["detectors"][d]["flag"] is True for r in rows),
                "status": dict(Counter(r["detectors"][d]["status"] for r in rows)),
            }
            for d in DETECTORS
        },
    }


def human_false_positives():
    """Flags among the frozen human audit documents at each detector's 5% and 1% calibration cuts."""
    return {d: json.loads(path.read_text())["levels"] for d, path in THRESHOLDS.items()}


def ifeval_reports(root, expected):
    """IFEval reports of the four writers, each checked against its answers, adapter and the shared grader."""
    audit = json.loads((root / IFEVAL_AUDIT / "paired.json").read_text())["arms"]
    paths = {arm: root / f"iteration-17/arm-{arm}/ifeval-17/report.json" for arm in ("A", "B")}
    for name in ("vanilla", "step-875"):
        report = Path(audit[name]["original_report"]).expanduser()
        paths[name] = report if report.is_absolute() else root.resolve().parent.parent / report
        if file_sha256(paths[name].with_name("answers.jsonl")) != audit[name]["answers_sha256"]:
            raise ValueError(f"{name}: IFEval answers differ from the audit")
    reports = {w: json.loads(paths[w].read_text()) for w in WRITERS}
    shared = ("data_sha256", "generation_seed", "grader_seed", "grader_packages")
    for writer, report in reports.items():
        if report["settings"]["adapter"] != expected[writer]:
            raise ValueError(f"{writer}: IFEval answers came from other weights")
        if any(report[k] != reports["vanilla"][k] for k in shared) or (
            report["settings"]["sampling"] != reports["vanilla"]["settings"]["sampling"]
        ):
            raise ValueError(f"{writer}: IFEval was generated or graded differently")
    return reports


def ifeval_paired(base, candidate):
    """Paired prompt-level strict and loose IFEval differences in percentage points, prompts resampled."""
    a, b = index_by_id(base["rows"]), index_by_id(candidate["rows"])
    if a.keys() != b.keys() or len(a) != 541:
        raise ValueError("IFEval reports cover different prompts")
    out = {}
    rng = np.random.default_rng(SEED)
    keys = sorted(a)
    indices = rng.integers(len(keys), size=(BOOTSTRAP_DRAWS, len(keys)))
    for field in ("strict_pass", "loose_pass"):
        delta = np.array([int(b[k][field]) - int(a[k][field]) for k in keys], dtype=float)
        out[field] = {
            "gained": int((delta > 0).sum()),
            "lost": int((delta < 0).sum()),
            "delta_pp": 100 * delta.mean(),
            "paired_bootstrap95_pp": (100 * np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])).tolist(),
        }
    return out


def report(root):
    final = root / "iteration-17/final"
    prompts = read_final(final)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(root / "iteration-17/assets/inkling-tokenizer")
    expected = adapters(root)
    writers, settings = {}, {}
    for writer in WRITERS:
        writers[writer], settings[writer] = writer_rows(final / writer, prompts, expected[writer], tokenizer)
        write_jsonl(final / f"{writer}-rows.jsonl", writers[writer])
    if any(s != settings["vanilla"] for s in settings.values()):
        raise ValueError("writers used different generation settings")
    ifeval = ifeval_reports(root, expected)
    result = {
        "panel_sha256": file_sha256(final / "prompts.jsonl"),
        "adapters": expected,
        "settings": settings["vanilla"],
        "counts": {w: counts(rows) for w, rows in writers.items()},
        "comparisons": {f"{a}-minus-{b}": compare(writers[b], writers[a]) for a, b in COMPARISONS},
        "human_false_positives": human_false_positives(),
        "ifeval": {
            "overall": {w: ifeval[w]["overall"] for w in WRITERS},
            "comparisons": {f"{a}-minus-{b}": ifeval_paired(ifeval[b], ifeval[a]) for a, b in COMPARISONS},
        },
        "rows_sha256": {w: file_sha256(final / f"{w}-rows.jsonl") for w in WRITERS},
    }
    write_json(root / "iteration-17/final-report.json", result)
    return result


def writer_summary(data, run, seed, adapter_dir, tokenizer_dir):
    """Summary of one writer at one seed, scored by the one-command evaluator, against the frozen human cuts."""
    adapter = (
        {f: file_sha256(adapter_dir / f) for f in ("adapter_config.json", "adapter_model.safetensors")}
        if adapter_dir
        else None
    )
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)
    rows, settings = writer_rows(run.parent, read_final(data), adapter, tokenizer, seeds=(seed,))
    write_jsonl(run.parent / "rows.jsonl", rows)
    found = counts(rows)
    summary = {
        "seed": seed,
        "adapter": adapter,
        "settings": settings,
        "joint_pass_rate_5pct": found["0.05"] / found["assigned"],
        "joint_pass_rate_1pct": found["0.01"] / found["assigned"],
        "counts": found,
        "human_false_positives": human_false_positives(),
        "rows_sha256": file_sha256(run.parent / "rows.jsonl"),
    }
    write_json(run.parent / "summary.json", summary)
    return summary


def scored_writer(outs):
    """Rows of one writer across score_writer.sh output folders, one seed each, and the first folder's summary; every
    folder's rows are checked against its own summary."""
    rows, summaries = [], []
    for out in outs:
        summary = json.loads((out / "summary.json").read_text())
        if file_sha256(out / "rows.jsonl") != summary["rows_sha256"]:
            raise ValueError(f"{out}: rows.jsonl differs from its summary")
        found = read_jsonl(out / "rows.jsonl")
        if {row["seed"] for row in found} != {summary["seed"]}:
            raise ValueError(f"{out}: rows carry seeds other than {summary['seed']}")
        if any(summary["seed"] == s["seed"] for s in summaries):
            raise ValueError(f"{out}: repeated seed {summary['seed']}")
        first = summaries[0] if summaries else summary
        if (summary["adapter"], summary["settings"]) != (first["adapter"], first["settings"]):
            raise ValueError(f"{out}: seeds of one writer used different weights or generation settings")
        rows.extend(found)
        summaries.append(summary)
    return rows, summaries[0]


def aggregate(base_outs, candidate_outs):
    """Counts and premise-clustered paired comparison of two writers, each scored by score_writer.sh at every seed."""
    (base, base_summary), (candidate, candidate_summary) = scored_writer(base_outs), scored_writer(candidate_outs)
    if base_summary["settings"] != candidate_summary["settings"]:
        raise ValueError("writers used different generation settings")
    return {
        "seeds": sorted({row["seed"] for row in base}),
        "adapters": {"base": base_summary["adapter"], "candidate": candidate_summary["adapter"]},
        "counts": {"base": counts(base), "candidate": counts(candidate)},
        "comparison": compare(base, candidate),
        "human_false_positives": human_false_positives(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    paired_cli = stages.add_parser("report", help="the registered four-writer comparison")
    paired_cli.add_argument("root", type=Path, help="the artifact root, out/inkling-writing-v1")
    one = stages.add_parser("writer", help="one writer at one seed, as score_writer.sh leaves it")
    one.add_argument("--data", type=Path, required=True, help="the rebuilt final panel")
    one.add_argument("--run", type=Path, required=True, help="the seed-<seed> answer folder")
    one.add_argument("--seed", type=int, required=True)
    one.add_argument("--adapter", type=Path, help="the PEFT adapter the answers were generated with")
    one.add_argument("--tokenizer", type=Path, required=True, help="the writer's tokenizer folder")
    pair = stages.add_parser("aggregate", help="two writers across seeds, from score_writer.sh output folders")
    pair.add_argument("--base", type=Path, nargs="+", required=True, help="the base writer's OUT folder per seed")
    pair.add_argument("--candidate", type=Path, nargs="+", required=True, help="the candidate writer's OUT folders")
    args = cli.parse_args()
    if args.stage == "report":
        summary = {"counts": report(args.root)["counts"]}
    elif args.stage == "writer":
        summary = writer_summary(args.data, args.run, args.seed, args.adapter, args.tokenizer)
    else:
        summary = aggregate(args.base, args.candidate)
    print(json.dumps(summary, indent=1))  # noqa: T201
