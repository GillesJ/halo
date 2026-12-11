"""Verify local Inkling 2 Mini baseline exports and summarize the two runs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import ifeval
from journal import Journal
from records import atomic_writer, file_sha256, index_by_id, json_digest, matched_answers, read_jsonl, write_json
from report import detector_panel, fraction_text, supports_detection, writing_quality
from run_state import verify_complete
from splits import FROZEN_SPLIT_SHA256, PROTOCOL
from writer_release import BASE, REVISION

# Canonical JSON digest of the pinned Google rows, independent of journal key ordering.
IFEVAL_ASSIGNMENTS_SHA256 = "abe90cfb247d9a2d3511ac0c4a35f98bd6d37d968d0b77fe7ebc283072489748"


def verify_baseline(settings, *, sampled):
    if (
        (settings["model"], settings["revision"]) != (BASE, REVISION)
        or settings.get("adapter") is not None
        or settings["sampling"]["do_sample"] is not sampled
    ):
        raise ValueError("expected the pinned vanilla Inkling 2 Mini with the suite's decoding settings")


def load_writing(directory):
    if not verify_complete(directory, Journal(directory / "journal")):
        raise ValueError(f"{directory}: writing run is missing its completion marker")
    report_file = directory / "report.json"
    report = json.loads(report_file.read_bytes())
    run = report["run"]
    prompts, answers, instances = (directory / f"{name}.jsonl" for name in ("prompts", "answers", "instances"))
    digests = {name: file_sha256(directory / name) for name in ("complete.json", "answers.jsonl", "report.json")}
    if (
        (run["protocol"], run["suite"], run["source"]) != (PROTOCOL, "development", "all")
        or file_sha256(prompts) != run["prompts_sha256"]
        or run["prompts_sha256"] != FROZEN_SPLIT_SHA256["development.jsonl"]
        or run["answers_sha256"] != digests["answers.jsonl"]
        or set(run["detectors"]) != {"mage"}
        or run["quality_protocol"]["method"] != "critic"
    ):
        raise ValueError(f"{directory}: expected the complete frozen development run with MAGE and the critic")
    assigned = matched_answers(read_jsonl(prompts), read_jsonl(answers), run["seed"])
    verify_baseline(assigned[0]["settings"], sampled=True)
    scored = index_by_id(read_jsonl(instances))
    if run["settings"] != assigned[0]["settings"] or scored.keys() != index_by_id(assigned).keys():
        raise ValueError(f"{directory}: writing scores do not match the saved answers")
    for row in assigned:
        instance = scored[row["id"]]
        if any(instance.get(k) != v for k, v in row.items() if k not in ("output_token_ids", "settings")):
            raise ValueError(f"{row['id']}: writing score row differs from its saved answer")

    rows = list(scored.values())
    return {
        "run": run,
        "assigned": len(assigned),
        "generation_status": dict(Counter(row["status"] for row in assigned)),
        "stop_reasons": dict(Counter(row["stop_reason"] for row in assigned)),
        "mage": detector_panel(
            [row for row in rows if supports_detection(row)],
            [],
            "mage",
            run["detectors"]["mage"]["threshold"],
        ),
        "critic": writing_quality([row for row in rows if row.get("rubric")]),
        "datasets": report["datasets"],
        "sha256": digests,
    }


def load_ifeval(directory):
    answers_file, report_file = directory / "answers.jsonl", directory / "report.json"
    report = json.loads(report_file.read_bytes())
    settings, seed = report["settings"], report["generation_seed"]
    verify_baseline(settings, sampled=False)
    rows = report["rows"]
    answers = index_by_id(read_jsonl(answers_file))
    if (
        report["revision"] != ifeval.REVISION
        or report["data_sha256"] != ifeval.INPUT["sha256"]
        or report["grader_seed"] != ifeval.GRADER_SEED
        or answers.keys() != index_by_id(rows).keys()
    ):
        raise ValueError(f"{directory}: IFEval report must cover every answer from the pinned release")

    original_rows = []
    for row in rows:
        answer = answers[row["id"]]
        original = {key: answer[key] for key in ("key", "prompt", "instruction_id_list", "kwargs")}
        source_id = str(original["key"])
        provenance = {
            "id": f"ifeval:{source_id}",
            "source_id": source_id,
            "dataset": "ifeval",
            "revision": ifeval.REVISION,
            "source_split": "data/input_data.jsonl",
            "split": "holdout",
        }
        prompt = {**original, **provenance, "group_id": provenance["id"]}
        matched_answers([prompt], [answer], seed)
        if (
            answer["settings"] != settings
            or any(row[field] != expected for field, expected in provenance.items())
            or any(row[field] != answer[field] for field in ("instruction_id_list", "kwargs", "status", "text_sha256"))
        ):
            raise ValueError(f"{row['id']}: IFEval check row differs from its saved answer or constraints")
        for field, verdict in (("checks", "strict_pass"), ("loose_checks", "loose_pass")):
            checks = row[field]
            if (
                len(checks) != len(original["instruction_id_list"])
                or any(type(check) is not bool for check in checks)
                or row[verdict] is not all(checks)
            ):
                raise ValueError(f"{row['id']}: inconsistent IFEval {field} or {verdict}")
        original_rows.append(original)

    if json_digest(original_rows) != IFEVAL_ASSIGNMENTS_SHA256:
        raise ValueError(f"{directory}: saved prompts differ from Google's pinned IFEval assignment file")
    overall = ifeval.summarize(rows)
    if overall != report["overall"]:
        raise ValueError(f"{directory}: IFEval aggregate differs from its per-prompt checks")
    return {
        **{name: value for name, value in report.items() if name != "rows"},
        "stop_reasons": dict(Counter(row["stop_reason"] for row in answers.values())),
        "sha256": {path.name: file_sha256(path) for path in (answers_file, report_file)},
    }


def load_writer_metrics(path, answer_hash, assigned, complete):
    metrics = json.loads(path.read_bytes())
    if (
        metrics["answers_sha256"] != answer_hash
        or metrics["assigned"] != assigned
        or metrics["completed"] != assigned
        or metrics["complete_answers"] != complete
    ):
        raise ValueError(f"{path}: writer metrics differ from the verified answers")
    return {**metrics, "sha256": file_sha256(path)}


def render(summary):
    writing, instruction = summary["writing"], summary["ifeval"]
    overall, run = instruction["overall"], writing["run"]
    assigned = overall["assigned"]
    constraints = overall["instructions_assigned"]
    lines = [
        "# Inkling 2 Mini baseline",
        "",
        f"`{BASE}` at `{REVISION}` with seed {run['seed']}.",
        "",
        "| Suite | Writer | GPU | Reasoning effort | New-token cap |",
        "|---|---|---|---:|---:|",
    ]
    for suite, settings in (("Writing development", run["settings"]), ("IFEval", instruction["settings"])):
        engine = settings.get("engine", "Transformers")
        lines.append(
            f"| {suite} | {engine} | {settings.get('gpu', '—')} | {settings.get('reasoning_effort', '—')} | "
            f"{settings['sampling'].get('max_new_tokens', '—')} |"
        )
    lines += [
        "",
        "## Writing development",
        "",
        "| Source | Complete / assigned | MAGE AI flags / full scores | Critic ratings / assigned | Mean / 10 |",
        "|---|---:|---:|---:|---:|",
    ]
    panels = {
        **writing["datasets"],
        "Total": {**writing, "detectors": {"mage": writing["mage"]}, "writing_quality": writing["critic"]},
    }
    for name, panel in panels.items():
        critic = panel["writing_quality"]
        score = critic["mean_out_of_10"]
        lines.append(
            f"| {name} | {panel['generation_status'].get('ok', 0)}/{panel['assigned']} | "
            f"{fraction_text(panel['detectors']['mage']['native_full'])} | "
            f"{critic['rated']}/{critic['assigned']} | {f'{score:.2f}' if score is not None else '—'} |"
        )
    lines += [
        "",
        "MAGE rates cover full English answers scored within the detector input limit. "
        "Critic means cover answers with a valid score on every criterion.",
        "",
        "## IFEval",
        "",
        "| Metric | Passed / assigned | Rate |",
        "|---|---:|---:|",
        f"| Strict prompt pass | {overall['strict_passed']}/{assigned} | {overall['strict_prompt_accuracy']:.1%} |",
        f"| Loose prompt pass | {overall['loose_passed']}/{assigned} | {overall['loose_prompt_accuracy']:.1%} |",
        f"| Strict instruction pass | {overall['strict_instructions_passed']}/{constraints} | "
        f"{overall['strict_instruction_accuracy']:.1%} |",
        f"| Loose instruction pass | {overall['loose_instructions_passed']}/{constraints} | "
        f"{overall['loose_instruction_accuracy']:.1%} |",
        f"| Complete and strict pass | {overall['complete_strict_passed']}/{assigned} | "
        f"{overall['complete_strict_prompt_accuracy']:.1%} |",
        f"| Complete answer | {overall['completion_statuses'].get('ok', 0)}/{assigned} | "
        f"{overall['completion_statuses'].get('ok', 0) / assigned:.1%} |",
        "",
        "## Generation stops",
        "",
        "| Suite | Stop reason | Answers |",
        "|---|---|---:|",
    ]
    for suite, stops in (("Writing development", writing["stop_reasons"]), ("IFEval", instruction["stop_reasons"])):
        lines.extend(f"| {suite} | `{reason}` | {count} |" for reason, count in sorted(stops.items()))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writing", type=Path, required=True, help="downloaded, sealed writing scorer directory")
    parser.add_argument("--ifeval", type=Path, required=True, help="downloaded IFEval answers.jsonl and report.json")
    parser.add_argument("--writing-metrics", type=Path, help="optional writer-metrics.json from writing generation")
    parser.add_argument("--out", type=Path, required=True, help="private directory for baseline-report.json and .md")
    args = parser.parse_args(argv)
    writing, instruction = load_writing(args.writing), load_ifeval(args.ifeval)
    if writing["run"]["seed"] != instruction["generation_seed"]:
        raise ValueError("the writing and IFEval runs use different generation seeds")
    if args.writing_metrics:
        writing["writer_metrics"] = load_writer_metrics(
            args.writing_metrics,
            writing["sha256"]["answers.jsonl"],
            writing["assigned"],
            writing["generation_status"].get("ok", 0),
        )
    if (path := args.ifeval / "writer-metrics.json").exists():
        instruction["writer_metrics"] = load_writer_metrics(
            path,
            instruction["sha256"]["answers.jsonl"],
            instruction["overall"]["assigned"],
            instruction["overall"]["completion_statuses"].get("ok", 0),
        )
    summary = {"writing": writing, "ifeval": instruction}
    markdown = render(summary)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_json(args.out / "baseline-report.json", summary)
    with atomic_writer(args.out / "baseline-report.md") as file:
        file.write(markdown)


if __name__ == "__main__":
    main()
