"""Per-detector flag rates, writing ratings and their assignment denominators."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from quality import apply_ratings, reader_protocol
from records import atomic_writer, file_sha256, read_jsonl, write_jsonl


def supports_detection(row):
    return row.get("language", "en") == "en"


def rate(decisions):
    observed = [decision for decision in decisions if decision is not None]
    flagged, n, assigned = sum(observed), len(observed), len(decisions)
    fraction = flagged / n if n else None
    interval = None
    if n:
        z = 1.959963984540054
        center = (fraction + z**2 / (2 * n)) / (1 + z**2 / n)
        spread = z * math.sqrt(fraction * (1 - fraction) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
        interval = [max(0.0, center - spread), min(1.0, center + spread)]
    return {
        "flagged": flagged,
        "scored": n,
        "assigned": assigned,
        "rate": fraction,
        "wilson95_on_scored": interval,
        "assigned_rate_bounds": [flagged / assigned, (flagged + assigned - n) / assigned] if assigned else None,
    }


def calibrated_cutoff(scores, audit_count):
    # A strict upper-tail order statistic keeps ties at the cutoff unflagged.
    n = len(scores)
    if n < 400 or audit_count < 200:
        return None
    return sorted(scores)[n - (n + 1) // 20]


def above(value, cutoff):
    return None if value is None or cutoff is None else value > cutoff


def detector_panel(rows, controls, detector, threshold):
    raw = [r["detectors"][detector] for r in rows]
    cal = [
        c["detectors"][detector]["score"]
        for c in controls
        if c["split"] == "calibration" and c["detectors"][detector]["score"] is not None
    ]
    audit = [c["detectors"][detector] for c in controls if c["split"] == "audit"]
    cutoff = calibrated_cutoff(cal, sum(a["score"] is not None for a in audit))
    for value in raw:
        value["native_flag"] = above(value["score"], threshold)
        window = value["score"] if value["score"] is not None else value.get("prefix_score")
        value["native_window_flag"] = above(window, threshold)
        value["partial_generation_flag"] = above(value.get("partial_generation_score"), threshold)
        value["calibrated_flag"] = above(value["score"], cutoff)
    return {
        "native_threshold_strict_gt": threshold,
        "native_full": rate([d["native_flag"] for d in raw]),
        "native_window_including_prefix": rate([d["native_window_flag"] for d in raw]),
        "unfinished_visible_outputs": rate(
            [d["partial_generation_flag"] for d in raw if d["status"] == "generation_token_limit"]
        ),
        "score_status": dict(Counter(d["status"] for d in raw)),
        "human_calibration_assigned": sum(c["split"] == "calibration" for c in controls),
        "human_calibration_scored": len(cal),
        "human_audit_native_fpr": rate([above(a["score"], threshold) for a in audit]) if audit else None,
        "calibrated_threshold_strict_gt": cutoff,
        "calibrated_full_at_nominal_5pct_fpr": rate([d["calibrated_flag"] for d in raw])
        if cutoff is not None
        else None,
        "human_audit_calibrated_fpr": rate([above(a["score"], cutoff) for a in audit]) if cutoff is not None else None,
    }


def joint_pass(rows, names, flag):
    eligible = [r for r in rows if all(r["detectors"][name][flag] is not None for name in names)]
    passed = sum(not any(r["detectors"][name][flag] for name in names) for r in eligible)
    return {
        "passed": passed,
        "scored_by_all": len(eligible),
        "assigned": len(rows),
        "pass_rate_on_scored": passed / len(eligible) if eligible else None,
        "confirmed_pass_rate_on_assigned": passed / len(rows) if rows else None,
    }


def writing_quality(rows):
    ratings = [r["quality"]["mean"] for r in rows if r["quality"]["mean"] is not None]
    return {
        "mean_out_of_10": mean(ratings) if ratings else None,
        "rated": len(ratings),
        "assigned": len(rows),
        "status": dict(Counter(r["quality"]["status"] for r in rows)),
    }


def rubric_sources(rows):
    return sorted(
        {
            r.get("rubric_source", "WritingBench" if r["dataset"] == "writingbench" else "Project editorial")
            for r in rows
        }
    )


def summarize(instances, controls, run):
    panels = {}
    for dataset in dict.fromkeys(r["dataset"] for r in instances):
        rows = [r for r in instances if r["dataset"] == dataset]
        english = [r for r in rows if supports_detection(r)]
        people = [r for r in controls if r["dataset"] == dataset and supports_detection(r)]
        detectors = {
            name: detector_panel(english, people, name, spec["threshold"]) for name, spec in run["detectors"].items()
        }
        panel = {
            "assigned": len(rows),
            "generation_status": dict(Counter(r["status"] for r in rows)),
            "detectors": detectors,
        }
        if any("language" in r for r in rows):
            panel["assigned_by_language"] = dict(Counter(r.get("language", "en") for r in rows))
        if len(detectors) > 1:
            panel["all_detectors_unflagged_full"] = joint_pass(english, detectors, "native_flag")
            if all(p["calibrated_threshold_strict_gt"] is not None for p in detectors.values()):
                panel["all_detectors_unflagged_calibrated_full"] = joint_pass(english, detectors, "calibrated_flag")
        writing = [r for r in rows if r.get("rubric")]
        if writing:
            panel["writing_quality"] = writing_quality(writing)
            if dataset != "writingbench" or any("rubric_source" in row for row in writing):
                panel["rubric_sources"] = rubric_sources(writing)
            if any(not supports_detection(r) for r in writing):
                panel["english_writing_quality"] = writing_quality([r for r in writing if supports_detection(r)])
        panels[dataset] = panel
    return panels


def fraction_text(result):
    if result["rate"] is None:
        return "—"
    return f"{result['flagged']}/{result['scored']} ({result['rate']:.1%})"


def write_report(out, instances, controls, run):
    panels = summarize(instances, controls, run)
    write_jsonl(out / "instances.jsonl", instances)
    artifacts = {"instances.jsonl": file_sha256(out / "instances.jsonl")}
    if controls:
        write_jsonl(out / "control-scores.jsonl", controls)
        artifacts["control-scores.jsonl"] = file_sha256(out / "control-scores.jsonl")
    with atomic_writer(out / "report.json") as file:
        json.dump({"run": run, "datasets": panels, "sha256": artifacts}, file, indent=2, allow_nan=False)
        file.write("\n")
    lines = [
        "# Writing evaluation",
        "",
        f"{run['settings']['model']} · {run['suite']} · seed {run['seed']} · {len(instances)} assigned prompts",
        "",
        "Detectors score English assignments. Each rate gives AI flags divided by the number scored. "
        "The native-window column includes prefixes cut at the detector’s input limit. "
        "Human calibration uses complete texts from the same dataset.",
        "",
        "| Dataset | Detector | All prompts | English prompts | Full answer | Native window | Calibrated full | Human audit at calibrated cutoff |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, panel in panels.items():
        for name, measurement in panel["detectors"].items():
            cells = [
                fraction_text(measurement[key]) if measurement[key] is not None else "—"
                for key in (
                    "native_full",
                    "native_window_including_prefix",
                    "calibrated_full_at_nominal_5pct_fpr",
                    "human_audit_calibrated_fpr",
                )
            ]
            n_english = measurement["native_full"]["assigned"]
            lines.append(f"| {dataset} | {name} | {panel['assigned']} | {n_english} | " + " | ".join(cells) + " |")
    if "format" in run["settings"]:
        lines += [
            "",
            "Imported WritingBench responses carry a declared model and seed. "
            "Their generation settings and finish reasons are unavailable.",
        ]
    for dataset, panel in panels.items():
        if "all_detectors_unflagged_full" in panel:
            j = panel["all_detectors_unflagged_full"]
            lines += [
                "",
                f"{dataset} had {j['passed']} complete answers unflagged by every detector out of "
                f"{j['assigned']} English assignments. All detectors scored {j['scored_by_all']} answers in full.",
            ]
        for key, scope in (
            ("writing_quality", "all writing assignments"),
            ("english_writing_quality", "English writing assignments"),
        ):
            if key in panel:
                q = panel[key]
                score = "pending" if q["mean_out_of_10"] is None else f"{q['mean_out_of_10']:.2f}/10"
                rubric = "WritingBench" if dataset == "writingbench" else "Project editorial"
                lines += [
                    "",
                    f"{dataset} · {rubric} rubric mean **{score}**. Rated {q['rated']}/{q['assigned']} of {scope}.",
                ]
        if dataset == "writingbench":
            lines += ["", "WritingBench has no matched human false-positive audit."]
    lines += ["", "[Instance results](instances.jsonl) · [Thresholds, coverage and intervals](report.json)"]
    with atomic_writer(out / "report.md") as file:
        file.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Apply blind writing ratings to a saved run and keep its detector scores."
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--rater", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prior = json.loads((args.run / "report.json").read_bytes())
    for name in ("instances.jsonl", "control-scores.jsonl"):
        if name in prior["sha256"] and file_sha256(args.run / name) != prior["sha256"][name]:
            raise ValueError(f"{name} differs from its scored report")
    instances = read_jsonl(args.run / "instances.jsonl")
    controls = read_jsonl(args.run / "control-scores.jsonl") if "control-scores.jsonl" in prior["sha256"] else []
    apply_ratings(instances, args.ratings, args.rater)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_report(
        args.out,
        instances,
        controls,
        {
            **prior["run"],
            "quality_rater": args.rater,
            "quality_protocol": reader_protocol(),
            "ratings_sha256": file_sha256(args.ratings),
        },
    )


if __name__ == "__main__":
    main()
