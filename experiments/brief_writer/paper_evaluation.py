"""Score a fitted paper-scale adapter on development, then on the held-out partitions after a verified development win."""

import json
import subprocess
import sys
from pathlib import Path

from paper_collection import PUBLISHED_METHODS, published_counts
from records import atomic_writer, file_sha256, write_json
from training_control import APP, finalist, stage_timeout

HERE = Path(__file__).resolve().parent
METHOD = "dpo-paper"


def final_report(folder, comparison, base_if, trained_if):
    p = comparison["datasets"]["writingbench"]
    if (
        comparison["seeds"] != [17, 29, 43]
        or p["assigned_groups"] != 555
        or p["detector_eligible_english_groups"] != 555
        or comparison["datasets"]["beemo"]["assigned_groups"] != 200
    ):
        raise ValueError("the final comparison requires all English WritingBench and Beemo prompts at three seeds")

    def clears(metric, margin):
        bounds = p[metric]["paired_group_bootstrap95"]
        return bounds is not None and bounds[0] > margin

    detector = clears("joint_unflagged_native_all_assigned", 0)
    matched = p["joint_unflagged_native_paired_full"]["candidate_minus_base"]
    quality = clears("paired_rubric_mean_out_of_10", -0.5)
    sensitivity = clears("rubric_worst_case_on_all_assigned", -0.5)
    outcomes = {
        "detector_gain_all_assigned": detector,
        "detector_gain_observed_on_matched_full_answers": matched is not None and matched > 0,
        "paired_quality_preserved": quality,
        "quality_preserved_in_missing_rating_sensitivity": sensitivity,
    }
    lines = [
        "# Paired WritingBench results",
        "",
        "555 English assignments at three seeds. Intervals resample source assignments and keep their three seeds together.",
        "",
        "| Outcome | Vanilla | Trained | Paired change (95% interval) |",
        "|---|---:|---:|---:|",
    ]
    for key, name, scale, unit in (
        ("joint_unflagged_native_all_assigned", "Passed both native detectors, all assignments", 100, "%"),
        ("joint_unflagged_native_paired_full", "Passed both native detectors, both writers scored in full", 100, "%"),
        ("joint_unflagged_calibrated_all_assigned", "Passed both calibrated detectors, all assignments", 100, "%"),
        ("paired_rubric_mean_out_of_10", "Paired original writing rubrics / 10", 1, ""),
        ("rubric_worst_case_on_all_assigned", "Writing rubrics with worst-case missing ratings / 10", 1, ""),
    ):
        metric = p[key]
        if not metric or not metric["paired_group_bootstrap95"]:
            lines.append(f"| {name} | — | — | Unavailable |")
            continue
        low, high = (v * scale for v in metric["paired_group_bootstrap95"])
        change = metric["candidate_minus_base"] * scale
        delta_unit = " pp" if scale == 100 else ""
        lines.append(
            f"| {name} | {scale * metric['base']:.2f}{unit} | {scale * metric['candidate']:.2f}{unit} "
            f"| {change:+.2f}{delta_unit} [{low:+.2f}, {high:+.2f}] |"
        )
    lines.extend(
        [
            "",
            "The detector gain requires a lower interval bound above zero on all assignments. Writing-quality preservation requires a lower bound above −0.5 points.",
            f"Detector gain on all assignments: {'established' if detector else 'unresolved'}. "
            f"Quality preservation on paired ratings: {'established' if quality else 'unresolved'}. "
            f"Quality preservation under worst-case missing ratings: {'established' if sensitivity else 'unresolved'}.",
            f"On 541 IFEval prompts, strict accuracy was {base_if['strict_prompt_accuracy']:.1%} for vanilla and "
            f"{trained_if['strict_prompt_accuracy']:.1%} for the trained writer.",
            "The holdout JSON contains the separate Beemo transfer results and per-detector scoring coverage.",
            "",
        ]
    )
    with atomic_writer(folder / "holdout.md") as f:
        f.write("\n".join(lines))
    return outcomes


def evaluate(root, baseline, ifeval_cache, call, *, size="full", candidate=METHOD, retry=False):
    if candidate in PUBLISHED_METHODS:
        published_counts(candidate, size)
    elif candidate != METHOD and (size, candidate) != ("screened-pilot", "dpo-paper-ld"):
        raise ValueError("the length comparison evaluates only the screened pilot")
    folder = root / size / candidate
    receipt = json.loads((folder / "trained.json").read_bytes())
    base_dev = baseline / "vllm-development-scored"
    if not (base_dev / "complete.json").is_file() or receipt["steps"] != {"screened-pilot": 8, "full": 875}[size]:
        raise ValueError("the complete vanilla development baseline and registered final optimizer step are required")
    comparison = folder / "comparison"
    references = [(base_dev, comparison)]
    if candidate == "dpo-paper-ld":
        original = folder.parent / METHOD / "development-17-scored"
        if not (original / "complete.json").is_file():
            raise ValueError("the length comparison requires the scored original DPO pilot")
        references.append((original, folder / "comparison-to-dpo"))

    def submit(stage, *args):
        return call(
            stage,
            *args,
            timeout=stage_timeout(stage, *args),
            rate=1.5 if stage == "export" else 6,
            application=APP,
            pilot=size != "full",
            retry=retry,
        )

    def pull(method, suite, seed):
        subprocess.run([sys.executable, HERE / "pull_training.py", size, method, suite, "--seed", seed], check=True)

    def score(method, suite, seed):
        submit("generate", size, method, suite, seed)
        grade_args = [size, method, suite, seed]
        if suite == "holdout" and (method, seed) != ("vanilla", "17"):
            grade_args.append(True)
        scored = submit("grade", *grade_args)
        pull(method, suite, seed)
        if file_sha256(root / size / method / f"{suite}-{seed}-scored/report.json") != scored["report_sha256"]:
            raise ValueError("downloaded scores differ from the completed grading job")
        return scored

    analyse = ["uv", "run", "--no-project", "--python", "3.12", "--with", "numpy==2.4.6", "python"]
    submit("export", size, candidate)
    dev = score(candidate, "development", "17")
    for reference, destination in references:
        subprocess.run(
            [
                *analyse,
                HERE / "training_report.py",
                "--base",
                reference,
                "--candidate",
                folder / "development-17-scored",
                "--out",
                destination,
            ],
            check=True,
        )
    development = json.loads((comparison / "comparison.json").read_bytes())
    passed = development["observed_development_gate"]
    if size == "screened-pilot" or not passed:
        result = {"development_passed": passed, "report": str(comparison / "comparison.md")}
        if candidate == "dpo-paper-ld":
            result["original_dpo_comparison"] = str(folder / "comparison-to-dpo/comparison.md")
        return result
    finalist(root, [{"key": ["grade", "full", candidate, "development"], "state": "done", "result": dev}])
    seeds = ("17", "29", "43")
    for seed in seeds:
        for method in ("vanilla", candidate):
            score(method, "holdout", seed)
    target = comparison / "holdout.json"
    # compare.py requires a new output file. Publish the entire comparison atomically on a resumed run.
    from tempfile import TemporaryDirectory  # noqa: PLC0415

    with TemporaryDirectory(dir=comparison) as tmp:
        out = Path(tmp) / "holdout.json"
        subprocess.run(
            [
                *analyse,
                HERE / "compare.py",
                "--base",
                *(root / "full/vanilla" / f"holdout-{s}-scored" for s in seeds),
                "--candidate",
                *(folder / f"holdout-{s}-scored" for s in seeds),
                "--out",
                out,
            ],
            check=True,
        )
        out.replace(target)
    submit("generate", "full", candidate, "ifeval", "17")
    pull(candidate, "ifeval", "17")
    scored = folder / "ifeval-17/report.json"
    subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--python",
            "3.12",
            "--script",
            HERE / "ifeval.py",
            "grade",
            "--cache",
            ifeval_cache,
            "--answers",
            folder / "ifeval-17/answers.jsonl",
            "--out",
            scored,
        ],
        check=True,
    )
    base, candidate = [json.loads(p.read_bytes()) for p in (baseline / "ifeval/profile-8/report.json", scored)]
    for k in ("data_sha256", "revision", "generation_seed", "grader_seed", "grader_packages"):
        if base[k] != candidate[k]:
            raise ValueError(f"IFEval comparison differs on {k}")
    for k in ("engine_image", "engine_version", "engine_options", "reasoning_effort", "sampling", "template_sha256"):
        if base["settings"][k] != candidate["settings"][k]:
            raise ValueError(f"IFEval inference differs on {k}")
    if [r["id"] for r in base["rows"]] != [r["id"] for r in candidate["rows"]] or len(base["rows"]) != 541:
        raise ValueError("incomplete IFEval cohort")
    write_json(
        comparison / "ifeval.json",
        {"vanilla": base["overall"], "trained": candidate["overall"], "adapter_sha256": receipt["adapter_sha256"]},
    )
    outcomes = final_report(comparison, json.loads(target.read_bytes()), base["overall"], candidate["overall"])
    return {
        "development_passed": True,
        "holdout_outcomes": outcomes,
        "holdout": str(comparison / "holdout.md"),
        "ifeval": str(comparison / "ifeval.json"),
    }
