"""Write a paired development report for a trained writer and the frozen vanilla run."""

import argparse
from pathlib import Path

from compare import compare_runs, paired_summary
from records import atomic_writer, index_by_id, read_jsonl, write_json


def passes_development_gate(overall, stories):
    return bool(
        overall["mage_flag"]["paired_observed"]
        and stories["quality"]["paired_observed"]
        and overall["mage_flag"]["candidate_minus_base"] < 0
        and stories["quality"]["candidate_minus_base"] > 0
        and min(x["completion"]["candidate_minus_base"] for x in (overall, stories)) >= 0
    )


def report(base, candidate, out):
    result = compare_runs([base], [candidate])
    if result["conditions"]["suite"] != "development" or result["seeds"] != [17]:
        raise ValueError("the first experiment requires seed 17 on development")
    left, right = (index_by_id(read_jsonl(p / "instances.jsonl")) for p in (base, candidate))
    if len(left) != 216 or len(result["datasets"]) != 3:
        raise ValueError("expected all 216 development assignments")

    def measure(keys, metric):
        return paired_summary([[[metric(left[k]), metric(right[k])]] for k in keys])

    def flag(row):
        return row["detectors"]["mage"]["native_flag"]

    def success(row):
        return row["status"] == "ok" and flag(row) is False

    summary = {}
    for dataset in ("all", "tellmeastory", "beemo", "raid"):
        keys = sorted(k for k, r in left.items() if dataset == "all" or r["dataset"] == dataset)
        summary[dataset] = {
            "completion": measure(keys, lambda r: r["status"] == "ok"),
            "mage_flag": measure(keys, flag),
            "complete_unflagged": measure(keys, success),
            "quality": measure(keys, lambda r: r["quality"]["mean"]),
        }
    goal = passes_development_gate(summary["all"], summary["tellmeastory"])
    result.update(development=summary, observed_development_gate=goal)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "comparison.json", result)
    reference = "Reference adapter" if result["writers"]["base"].get("adapter") else "Vanilla"
    lines = [
        "# Inkling writing development comparison",
        "",
        "Seed 17. Both arms use the same frozen briefs, per-item seeds, native template, runtime and decoding. Differences use prompts observed in both arms. Completion and complete, unflagged output use every assigned prompt.",
        "",
        f"| Panel | Metric | Paired / assigned | {reference} | Candidate | Difference [95% CI] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dataset, metrics in summary.items():
        for metric, values in metrics.items():
            n = values["paired_observed"]
            interval = values["paired_group_bootstrap95"]
            if not n:
                lines.append(f"| {dataset} | {metric} | 0 / {values['assigned_per_arm']} | — | — | — |")
                continue
            label = {
                "mage_flag": "MAGE flagged",
                "complete_unflagged": "Complete and unflagged",
                "quality": "Rubric / 10",
                "completion": "Complete",
            }[metric]
            scale = 1 if metric == "quality" else 100
            unit = "" if metric == "quality" else "%"
            delta_unit = "" if metric == "quality" else " pp"
            ci = f"[{scale * interval[0]:+.2f}, {scale * interval[1]:+.2f}]" if interval else "unavailable"
            lines.append(
                f"| {dataset} | {label} | {n} / {values['assigned_per_arm']} | {scale * values['base']:.2f}{unit} | "
                f"{scale * values['candidate']:.2f}{unit} | {scale * values['candidate_minus_base']:+.2f}{delta_unit} {ci} |"
            )
    lines.extend(
        [
            "",
            f"The observed development gate {'passed' if goal else 'was missed'}. It requires a lower overall MAGE flag rate, a higher paired story rubric score and stable or higher completion on the complete panel and the stories.",
            "",
            "The intervals are paired bootstraps across source prompts at one decoding seed. The JSON includes each arm’s rating coverage and a worst-case quality sensitivity analysis. The open critic supplies an automated assessment. Final WritingBench, independent detectors and human literary preference require separate measurements.",
            "",
        ]
    )
    with atomic_writer(out / "comparison.md") as f:
        f.write("\n".join(lines))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "candidate", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report(args.base, args.candidate, args.out)
