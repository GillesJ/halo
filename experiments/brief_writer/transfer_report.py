"""Verify and compare the four writers on the registered first-attempt development panel."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median, quantiles

from compare import paired_summary
from records import file_sha256, index_by_id, matched_answers, read_jsonl, write_json, write_jsonl

DETECTORS = ("conpara", "binoculars")


def story_target(prompt):
    """First requested word count, including the lower endpoint of a range."""
    for sentence in re.split(r"[.!?\n]", prompt):
        if re.search(r"\bwords?\b", sentence, re.I):
            number = re.search(r"\b\d[\d,]*\b", sentence)
            if number:
                return int(number[0].replace(",", ""))
    raise ValueError("unrecognized word-count requirement in the frozen story panel")


def panel(root, name, prompts):
    iteration = root / "iteration-15"
    if name == "vanilla":
        raw = iteration / "vanilla/answers.jsonl"
        grades = iteration / "vanilla/instances.jsonl"
        adapter = None
    else:
        folder = root / ("full/dpo-pedrotti" if name == "parent" else f"screened-pilot/dpo-transfer-{name}")
        raw = folder / "development-17/answers.jsonl"
        grades = folder / "development-17-scored/instances.jsonl"
        fit = json.loads((folder / "trained.json").read_bytes())
        checkpoint = folder / "checkpoints" / f"checkpoint-{fit['steps']}"
        adapter = {f: file_sha256(checkpoint / f) for f in ("adapter_model.safetensors", "adapter_config.json")}
        if adapter["adapter_model.safetensors"] != fit["adapter_sha256"]:
            raise ValueError(f"{name}: downloaded checkpoint differs from training receipt")
    readings = {d: iteration / name / d / "readings.jsonl" for d in DETECTORS}
    cuts = {d: iteration / (d + "-thresholds.json") for d in DETECTORS}
    return answer_rows(prompts, raw, grades, readings, cuts, adapter)


def answer_rows(prompts, raw, grades, readings, thresholds, adapter, seed=17):
    """One verified first-attempt row per assignment: completion, both detector readings and the critic grade."""
    answers = matched_answers(prompts, read_jsonl(raw), seed)
    if answers[0]["settings"]["adapter"] != adapter:
        raise ValueError(f"{raw}: answers were generated with different weights")
    ratings = index_by_id(read_jsonl(grades))
    detectors = {d: index_by_id(read_jsonl(path)) for d, path in readings.items()}
    cuts = {d: json.loads(Path(path).read_bytes()) for d, path in thresholds.items()}
    ids = {r["id"] for r in answers}
    if any(v.keys() != ids for v in [ratings, *detectors.values()]):
        raise ValueError(f"{raw}: mismatched grading assignments")
    rows = []
    for a in answers:
        key = a["id"]
        reads = {d: detectors[d][key] for d in DETECTORS}
        q = ratings[key]
        if (
            q["text_sha256"] != a["text_sha256"]
            or q["adapter"] != adapter
            or any(
                r["text"] != a["text_sha256"] or r["protocol"] != cuts[d]["protocol"] or r["seed"] != seed
                for d, r in reads.items()
            )
        ):
            raise ValueError(f"{key}: score has wrong text, seed or protocol")
        row = {
            "id": key,
            "group_id": a["group_id"],
            "dataset": a["dataset"],
            "source_id": a["source_id"],
            "text_sha256": a["text_sha256"],
            "words": q["word_count"],
            "requested_words": story_target(a["prompt"]) if a["dataset"] == "tellmeastory" else None,
            "quality": q["quality"]["mean"] if q["quality"]["status"] == "rated" else None,
            "complete": int(a["status"] == "ok"),
            "covered": int(all(r["status"] == "ok" for r in reads.values())),
        }
        for level in ("0.05", "0.01"):
            row[level] = int(
                row["complete"]
                and row["covered"]
                and all(r["score"] <= cuts[d]["levels"][level]["cut"] for d, r in reads.items())
            )
        row["scorable_pass"] = row["0.05"] if row["covered"] else None
        row["detectors"] = {
            d: {
                "status": r["status"],
                "flag": r["score"] > cuts[d]["levels"]["0.05"]["cut"] if r["status"] == "ok" else None,
            }
            for d, r in reads.items()
        }
        rows.append(row)
    settings = {k: v for k, v in answers[0]["settings"].items() if k not in ("revision", "adapter")}
    return rows, settings


def paired(a, b, **bootstrap):
    if [r["group_id"] for r in a] != [r["group_id"] for r in b]:
        raise ValueError("unmatched groups")

    def measure(key, missing_values=None):
        pairs = [[[x[key], y[key]]] for x, y in zip(a, b, strict=True)]
        return paired_summary(pairs, missing_values=missing_values, **bootstrap)

    return {k: measure(k) for k in ("0.05", "0.01", "quality", "complete", "covered", "scorable_pass")} | {
        "worst_case_quality": measure("quality", (10, 1))
    }


def report(root):
    iteration = root / "iteration-15"
    prompts = read_jsonl(iteration / "data-v3/development.jsonl")
    if len(prompts) != 216 or len({r["group_id"] for r in prompts}) != len(prompts):
        raise ValueError("development requires one assignment for each of the 216 prompt groups")
    writers = {}
    settings = None
    for name in ("vanilla", "parent", "random", "ranked"):
        writers[name], spec = panel(root, name, prompts)
        if settings is not None and settings != spec:
            raise ValueError("generation settings differ")
        settings = spec
    counts, comparisons, qualified = {}, {}, []
    for name, rows in writers.items():
        counts[name] = {
            **{k: sum(r[k] for r in rows) for k in ("0.05", "0.01", "complete", "covered")},
            "assigned": len(rows),
            "quality_scored": sum(r["quality"] is not None for r in rows),
            "by_source": dict(Counter(r["dataset"] for r in rows)),
            "output_word_quartiles": quantiles([r["words"] for r in rows], n=4, method="inclusive"),
        }
        counts[name]["detectors"] = {
            d: {
                "flags": sum(r["detectors"][d]["flag"] is True for r in rows),
                "status": dict(Counter(r["detectors"][d]["status"] for r in rows)),
            }
            for d in DETECTORS
        }
        by_length = {}
        for low, high in ((0, 1000), (1000, 1500), (1500, 10000)):
            group = [r for r in rows if r["requested_words"] is not None and low <= r["requested_words"] < high]
            if group:
                by_length[str(low)] = {
                    "assigned": len(group),
                    "passes": sum(r["0.05"] for r in group),
                    "complete": sum(r["complete"] for r in group),
                    "median_words": median(r["words"] for r in group),
                }
        counts[name]["stories_by_requested_minimum_or_target"] = by_length
        write_jsonl(iteration / name / "development-rows.jsonl", rows)
        if name == "vanilla":
            continue
        comparisons[name] = {}
        for baseline in ("vanilla", "parent"):
            a = writers[baseline]
            comparisons[name][baseline] = {
                "all": paired(a, rows),
                "stories": paired(
                    [r for r in a if r["dataset"] == "tellmeastory"],
                    [r for r in rows if r["dataset"] == "tellmeastory"],
                ),
            }
        if name == "parent":
            continue
        comp = comparisons[name]["parent"]
        gain = comp["all"]["0.05"]
        gates = {
            "gain_at_least_five_points": gain["candidate_minus_base"] >= 0.05,
            "gain_lower_bound_positive": gain["paired_group_bootstrap95"][0] > 0,
        }
        for group, values in comp.items():
            gates[group + "_completion"] = values["complete"]["candidate_minus_base"] >= 0
            delta = values["quality"]["candidate_minus_base"]
            gates[group + "_quality"] = delta is not None and delta >= -0.5
        comparisons[name]["gates"] = gates
        if all(gates.values()):
            qualified.append(name)
    winner = max(
        qualified,
        key=lambda n: (
            comparisons[n]["parent"]["all"]["0.05"]["candidate_minus_base"],
            comparisons[n]["parent"]["stories"]["quality"]["candidate"],
            n == "random",
        ),
        default=None,
    )
    human = {}
    audit = {}
    for detector in DETECTORS:
        cuts = json.loads((iteration / (detector + "-thresholds.json")).read_bytes())
        human[detector] = cuts["levels"]
        rows = read_jsonl(iteration / "controls" / detector / "readings.jsonl")
        audit[detector] = {
            (r["id"], r["text"]): r["score"] > cuts["levels"]["0.05"]["cut"] if r["status"] == "ok" else None
            for r in rows
            if r["split"] == "audit"
        }
    a, b = audit.values()
    if len(a) != 500 or a.keys() != b.keys():
        raise ValueError("the human audit must pair the same 500 texts across detectors")
    flags = [(a[k], b[k]) for k in a if None not in (a[k], b[k])]
    human["either_at_5pct"] = {
        "assigned": len(a),
        "both_scored": len(flags),
        "flags_among_both_scored": sum(map(any, flags)),
    }
    result = {
        "counts": counts,
        "comparisons": comparisons,
        "human_audit": human,
        "qualified": qualified,
        "winner": winner,
    }
    write_json(iteration / "development-results.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(report(cli.parse_args().root)["counts"])  # noqa: T201
