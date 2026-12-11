"""Compare writing quality and full-answer detector flags on the same assignments and seeds."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from records import file_sha256, index_by_id, matched_answers, read_jsonl, sha256_text
from report import rubric_sources, summarize, supports_detection

BOOTSTRAP_SEED = 20261201
BOOTSTRAP_DRAWS = 10_000
WRITER_ID = ("model", "revision", "adapter")
PROMPT_FIELDS = (
    "dataset",
    "revision",
    "source_id",
    "source_row_id",
    "source_split",
    "group_id",
    "split",
    "stratum",
    "prompt_sha256",
)
OPTIONAL_PROMPT_FIELDS = (
    "language",
    "parent_dataset",
    "parent_split",
    "parent_revision",
    "parent_id",
    "rubric",
    "rubric_source",
)


def prompt_identity(row):
    return {k: row[k] for k in PROMPT_FIELDS} | {k: row[k] for k in OPTIONAL_PROMPT_FIELDS if k in row}


def load_run(path):
    report_file = path / "report.json"
    report = json.loads(report_file.read_bytes())
    run, hashes = report["run"], report["sha256"]
    settings = run["settings"]
    shared = {
        "model",
        "revision",
        "sampling",
        "tokenizer_revision",
        "template_sha256",
        "reasoning_effort",
        "attention",
        "dtype",
        "torch",
        "cuda",
        "gpu",
        "generator_sha256",
    }
    engine = settings.get("engine", "transformers")
    runtimes = {
        "transformers": {"transformers", "deterministic_algorithms", "cublas_workspace_config"},
        "vllm": {"engine_version", "engine_image", "engine_options", "chunk_size", "scheduling", "base_revision"},
    }
    if "format" in settings or engine not in runtimes or not shared | runtimes[engine] <= settings.keys():
        raise ValueError(f"{path}: pairing requires native writer settings and hardware")
    sampling = settings["sampling"]
    required = {"do_sample", "max_new_tokens", "use_cache", "eos_token_id", "pad_token_id"}
    if sampling.get("do_sample"):
        required.update(("temperature", "top_p", "top_k"))
    if not required <= sampling.keys() or type(sampling["do_sample"]) is not bool:
        raise ValueError(f"{path}: incomplete native decoding settings")
    if run["scoring"]["detectors"] != run["detectors"] or not run["detectors"]:
        raise ValueError(f"{path}: detector settings differ from the recorded scoring configuration")
    for spec in run["detectors"].values():
        if not spec.get("revisions") or spec.get("comparison") != ">" or not math.isfinite(spec["threshold"]):
            raise ValueError(f"{path}: detector snapshot or operating point unavailable")
    if not {"device", "gpu", "torch", "transformers", "tokenizers", "code_sha256"} <= run["scoring"].keys():
        raise ValueError(f"{path}: missing detector runtime")
    quality = run.get("quality_protocol", {})
    if (
        quality.get("method") not in ("reader", "critic")
        or not quality.get("code_sha256")
        or not run.get("quality_rater")
        or (quality["method"] == "critic" and not {"model", "revision", "template_sha256"} <= quality.keys())
    ):
        raise ValueError(f"{path}: incomplete writing judge identity or protocol")
    if type(run["seed"]) is not int:
        raise ValueError(f"{path}: invalid seed")
    for name in ("instances.jsonl", "control-scores.jsonl"):
        artifact = path / name
        if (name == "instances.jsonl" or name in hashes or artifact.exists()) and file_sha256(artifact) != hashes.get(
            name
        ):
            raise ValueError(f"{path}: {name} differs from its report")
    instances = read_jsonl(path / "instances.jsonl")
    rows = index_by_id(instances)
    if len({r["group_id"] for r in instances}) != len(rows):
        raise ValueError(f"{path}: more than one assignment per source group")
    identity = {k: settings.get(k) for k in WRITER_ID}
    assigned = {}
    for key, row in rows.items():
        row_identity = (row["model"], row["model_revision"], row["adapter"])
        if row["seed"] != run["seed"] or type(row["item_seed"]) is not int or row_identity != tuple(identity.values()):
            raise ValueError(f"{key}: mixed writer or seed inside {path}")
        if row["prompt_sha256"] != sha256_text(row["prompt"]) or row["text_sha256"] != sha256_text(row["text"]):
            raise ValueError(f"{key}: prompt or answer hash mismatch")
        if row["detectors"].keys() != run["detectors"].keys():
            raise ValueError(f"{key}: incomplete or unexpected detector set")
        for reading in row["detectors"].values():
            score = reading["score"]
            if score is not None and (not math.isfinite(score) or row["status"] != "ok"):
                raise ValueError(f"{key}: invalid full-answer detector score")
        q = row.get("quality", {})
        if q.get("mean") is not None and (
            q["status"] != "rated" or q["rater"] != run["quality_rater"] or not 1 <= q["mean"] <= 10
        ):
            raise ValueError(f"{key}: inconsistent writing rating")
        assigned[key] = prompt_identity(row)
    # Reader-rated derivatives retain the instance and control files and the original generation digests.
    if (path / "prompts.jsonl").exists() or (path / "answers.jsonl").exists() or "ratings_sha256" not in run:
        for name in ("prompts", "answers"):
            if file_sha256(path / f"{name}.jsonl") != run[f"{name}_sha256"]:
                raise ValueError(f"{path}: {name} differs from its generation digest")
        native = matched_answers(read_jsonl(path / "prompts.jsonl"), read_jsonl(path / "answers.jsonl"), run["seed"])
        if rows.keys() != index_by_id(native).keys() or any(
            a["settings"] != settings
            or prompt_identity(a) != assigned[a["id"]]
            or any(a.get(k) != rows[a["id"]].get(k) for k in ("text_sha256", "status", "item_seed"))
            for a in native
        ):
            raise ValueError(f"{path}: instances differ from the saved generation")
    controls = read_jsonl(path / "control-scores.jsonl") if "control-scores.jsonl" in hashes else []
    if summarize(instances, controls, run) != report["datasets"]:
        raise ValueError(f"{path}: report summary differs from its instance scores")
    conditions = {
        k: run[k]
        for k in (
            "protocol",
            "source",
            "suite",
            "manifest_sha256",
            "prompts_sha256",
            "scoring",
            "quality_rater",
            "quality_protocol",
        )
    }
    conditions["generation"] = {k: v for k, v in settings.items() if k not in WRITER_ID}
    conditions["control_scores_sha256"] = hashes.get("control-scores.jsonl")
    conditions["calibrated_cutoffs"] = {
        ds: {name: d["calibrated_threshold_strict_gt"] for name, d in panel["detectors"].items()}
        for ds, panel in report["datasets"].items()
    }
    return (
        run["seed"],
        identity,
        conditions,
        assigned,
        rows,
        {
            "report_sha256": file_sha256(report_file),
            "instances_sha256": hashes["instances.jsonl"],
            "answers_sha256": run["answers_sha256"],
        },
    )


def paired_summary(pairs, *, missing_values=None, bootstrap_seed=BOOTSTRAP_SEED):
    """Estimate the mean within-group contrast, retaining all paired seeds in a sampled group."""
    data = np.asarray(pairs, dtype=float) if pairs else np.empty((0, 1, 2))  # source group, seed, arm
    observed = ~np.isnan(data)
    matched = observed.all(axis=2)
    result = {
        "assigned_per_arm": int(matched.size),
        "source_groups": len(data),
        "base_observed": int(observed[:, :, 0].sum()),
        "candidate_observed": int(observed[:, :, 1].sum()),
        "paired_observed": int(matched.sum()),
    }
    if missing_values is not None:
        group_means = np.where(observed, data, missing_values).mean(axis=1)
    else:
        eligible = matched.any(axis=1)
        sums = np.where(matched[:, :, None], data, 0).sum(axis=1)
        group_means = sums[eligible] / matched[eligible].sum(axis=1, keepdims=True)
    n = len(group_means)
    result["groups_in_estimate"] = n
    base, candidate = group_means.mean(axis=0).tolist() if n else (None, None)
    interval = None
    if n > 1:
        deltas = group_means[:, 1] - group_means[:, 0]
        rng = np.random.default_rng(bootstrap_seed)
        indices = rng.integers(n, size=(BOOTSTRAP_DRAWS, n), dtype=np.int32)
        interval = np.quantile(deltas[indices].mean(axis=1), [0.025, 0.975]).tolist()
    return {
        **result,
        "base": base,
        "candidate": candidate,
        "candidate_minus_base": candidate - base if n else None,
        "paired_group_bootstrap95": interval,
    }


def dataset_panel(groups, cutoffs):
    english = [group for group in groups if supports_detection(group[0][0])]

    def measure(selected, read, *, missing_values=None):
        pairs = [[[read(base), read(candidate)] for base, candidate in seeds] for seeds in selected]
        return paired_summary(pairs, missing_values=missing_values)

    def flag_rate(name, field):
        return measure(english, lambda row: row["detectors"][name][field])

    def joint_rate(field, *, all_assigned):
        def accepted(row):
            flags = [row["detectors"][name][field] for name in cutoffs]
            return None if None in flags else not any(flags)

        return measure(english, accepted, missing_values=(0, 0) if all_assigned else None)

    def writing_scores(selected):
        def rubric_mean(row):
            return row["quality"]["mean"]

        return {
            "paired_rubric_mean_out_of_10": measure(selected, rubric_mean),
            "rubric_worst_case_on_all_assigned": measure(selected, rubric_mean, missing_values=(10, 1)),
        }

    panel = {
        "assigned_groups": len(groups),
        "detector_eligible_english_groups": len(english),
        "detectors": {
            name: {
                "native_full_flag_rate": flag_rate(name, "native_flag"),
                "native_window_flag_rate": flag_rate(name, "native_window_flag"),
                "calibrated_full_flag_rate": flag_rate(name, "calibrated_flag") if cutoff is not None else None,
            }
            for name, cutoff in cutoffs.items()
        },
    }
    if len(cutoffs) > 1:
        panel["joint_unflagged_native_all_assigned"] = joint_rate("native_flag", all_assigned=True)
        panel["joint_unflagged_native_paired_full"] = joint_rate("native_flag", all_assigned=False)
        panel["joint_unflagged_calibrated_all_assigned"] = (
            joint_rate("calibrated_flag", all_assigned=True) if None not in cutoffs.values() else None
        )
    writing = [group for group in groups if group[0][0].get("rubric")]
    if writing:
        panel["rubric_sources"] = rubric_sources([group[0][0] for group in writing])
        english_writing = [group for group in writing if supports_detection(group[0][0])]
        panel.update(writing_scores(english_writing))
        if len(english_writing) < len(writing):
            panel["all_language_writing_quality"] = writing_scores(writing)
    return panel


def compare_runs(base, candidate):
    common = assignments = None
    writers, artifacts, observations = {}, {}, {}
    for arm, paths in (("base", base), ("candidate", candidate)):
        observations[arm], artifacts[arm] = {}, {}
        for path in paths:
            seed, writer, conditions, assigned, rows, files = load_run(Path(path))
            if seed in observations[arm]:
                raise ValueError(f"{arm}: repeated seed {seed}")
            if arm in writers and writers[arm] != writer:
                raise ValueError(f"{arm}: mixed checkpoints across seeds")
            if common is not None and common != conditions:
                changed = sorted(k for k in common if common[k] != conditions[k])
                raise ValueError(f"{path}: incompatible evaluation conditions: {changed}")
            if assignments is not None and assigned != assignments:
                raise ValueError(f"{path}: assignment IDs, provenance, prompts or rubrics differ")
            writers[arm], common, assignments = writer, conditions, assigned
            artifacts[arm][seed], observations[arm][seed] = files, rows
    if not observations["base"] or observations["base"].keys() != observations["candidate"].keys():
        raise ValueError("base and candidate must cover identical, nonempty seed sets")
    seeds = sorted(observations["base"])
    for seed in seeds:
        if any(
            row["item_seed"] != observations["candidate"][seed][key]["item_seed"]
            for key, row in observations["base"][seed].items()
        ):
            raise ValueError(f"per-prompt random seeds differ for seed {seed}")
    first = observations["base"][seeds[0]]
    panels = {}
    for ds, cutoffs in common["calibrated_cutoffs"].items():
        ids = sorted(key for key, row in first.items() if row["dataset"] == ds)

        groups = [
            [(observations["base"][seed][key], observations["candidate"][seed][key]) for seed in seeds] for key in ids
        ]
        panels[ds] = dataset_panel(groups, cutoffs)
    return {
        "writers": writers,
        "seeds": seeds,
        "conditions": common,
        "inputs": artifacts,
        "datasets": panels,
        "estimator": "Candidate minus base, equal weight per source group. Detector rates and primary rubric scores "
        "use English prompts. The all-language rubric result includes every language. Full-answer flags and paired "
        "rubric means use shared scored assignments. Joint pass counts a missing score as failure on that arm. "
        "The quality sensitivity assigns 10 to missing base ratings and 1 to missing candidate ratings.",
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "draws": BOOTSTRAP_DRAWS,
            "unit": "source group with all paired seeds",
            "interval": "two-sided 95% percentile, conditional on observed groups and fixed cutoffs",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, nargs="+", type=Path)
    parser.add_argument("--candidate", required=True, nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new comparison JSON file")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    content = json.dumps(compare_runs(args.base, args.candidate), indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(content + "\n")


if __name__ == "__main__":
    main()
