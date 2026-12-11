import json

import baseline_report
import ifeval
import pytest
from journal import Journal
from records import file_sha256, json_digest, sha256_text, write_json, write_jsonl
from report import write_report
from run_state import seal_run
from splits import PROTOCOL
from writer_release import BASE, REVISION


def answers(prompts, *, sampled):
    settings = {"model": BASE, "revision": REVISION, "adapter": None, "sampling": {"do_sample": sampled}}
    return [
        {
            **prompt,
            "text": "A saved prediction.",
            "text_sha256": sha256_text("A saved prediction."),
            "prompt_sha256": sha256_text(prompt["prompt"]),
            "seed": 17,
            "settings": settings,
            "status": status,
            "stop_reason": reason,
        }
        for prompt, status, reason in zip(prompts, ("ok", "token_limit"), ("eos", "token_limit"), strict=True)
    ]


@pytest.fixture
def baseline_exports(tmp_path, monkeypatch):
    writing, hard = tmp_path / "writing", tmp_path / "ifeval"
    prompts = [
        {"id": str(key), "prompt": f"Writing assignment {key}", "dataset": "raid", "rubric": [{"name": "Prose"}]}
        for key in range(2)
    ]
    prediction = answers(prompts, sampled=True)
    write_jsonl(writing / "prompts.jsonl", prompts)
    write_jsonl(writing / "answers.jsonl", prediction)
    prompts_hash = file_sha256(writing / "prompts.jsonl")
    monkeypatch.setitem(baseline_report.FROZEN_SPLIT_SHA256, "development.jsonl", prompts_hash)
    instances = [{k: v for k, v in row.items() if k != "settings"} for row in prediction]
    instances[0].update(detectors={"mage": {"status": "scored", "score": 0.9}}, quality={"status": "rated", "mean": 7})
    instances[1].update(
        detectors={"mage": {"status": "generation_token_limit", "score": None, "partial_generation_score": 0.3}},
        quality={"status": "incomplete_generation", "mean": None},
    )
    run = {
        "protocol": PROTOCOL,
        "suite": "development",
        "source": "all",
        "seed": 17,
        "settings": prediction[0]["settings"],
        "prompts_sha256": prompts_hash,
        "answers_sha256": file_sha256(writing / "answers.jsonl"),
        "detectors": {"mage": {"threshold": 0.5}},
        "quality_protocol": {"method": "critic"},
    }
    write_report(writing, instances, [], run)
    write_json(writing / "request.json", {"request": run})
    write_json(writing / "timing.json", {"phases": []})
    journal = Journal(writing / "journal")
    journal.compute("detector", {"id": "0"}, lambda: {"score": 0.9})
    seal_run(writing, journal, None)

    original = [
        {
            "key": key,
            "prompt": f"IFEval assignment {key}",
            "instruction_id_list": ["test"],
            "kwargs": [{"z": 1, "a": 2}],
        }
        for key in range(2)
    ]
    monkeypatch.setattr(baseline_report, "IFEVAL_ASSIGNMENTS_SHA256", json_digest(original))
    prompts = [
        {
            **row,
            "id": f"ifeval:{row['key']}",
            "group_id": f"ifeval:{row['key']}",
            "source_id": str(row["key"]),
            "dataset": "ifeval",
            "revision": ifeval.REVISION,
            "source_split": "data/input_data.jsonl",
            "split": "holdout",
        }
        for row in original
    ]
    prediction = answers(prompts, sampled=False)
    write_jsonl(hard / "answers.jsonl", [json.loads(json.dumps(row, sort_keys=True)) for row in prediction])
    rows = [
        {
            key: row[key]
            for key in (
                "id",
                "dataset",
                "revision",
                "source_id",
                "source_split",
                "split",
                "status",
                "text_sha256",
                "instruction_id_list",
                "kwargs",
            )
        }
        | {"checks": [True], "strict_pass": True, "loose_checks": [True], "loose_pass": True}
        for row in prediction
    ]
    write_json(
        hard / "report.json",
        {
            "revision": ifeval.REVISION,
            "data_sha256": ifeval.INPUT["sha256"],
            "generation_seed": 17,
            "grader_seed": ifeval.GRADER_SEED,
            "settings": prediction[0]["settings"],
            "rows": rows,
            "overall": ifeval.summarize(rows),
        },
    )
    return writing, hard


def test_baseline_report_keeps_coverage_and_partial_strict_pass(tmp_path, baseline_exports):
    writing, hard = baseline_exports
    for directory in (writing, hard):
        write_json(
            directory / "writer-metrics.json",
            {
                "answers_sha256": file_sha256(directory / "answers.jsonl"),
                "assigned": 2,
                "completed": 2,
                "complete_answers": 1,
            },
        )
    out = tmp_path / "summary"
    baseline_report.main(
        [
            "--writing",
            str(writing),
            "--ifeval",
            str(hard),
            "--out",
            str(out),
            "--writing-metrics",
            str(writing / "writer-metrics.json"),
        ]
    )
    result = json.loads((out / "baseline-report.json").read_bytes())
    assert result["writing"]["mage"]["native_full"]["flagged"] == 1
    assert result["writing"]["mage"]["native_full"]["scored"] == 1
    assert result["writing"]["mage"]["unfinished_visible_outputs"]["scored"] == 1
    assert result["writing"]["critic"]["rated"] == 1
    assert result["ifeval"]["overall"]["strict_passed"] == 2
    assert result["ifeval"]["overall"]["loose_instructions_passed"] == 2
    assert result["ifeval"]["overall"]["complete_strict_passed"] == 1
    for name in ("writing", "ifeval"):
        assert result[name]["writer_metrics"]["answers_sha256"] == result[name]["sha256"]["answers.jsonl"]
    md = (out / "baseline-report.md").read_text()
    assert "| Total | 1/2 | 1/1 (100.0%) | 1/2 | 7.00 |" in md
    assert "| Complete and strict pass | 1/2 | 50.0% |" in md
    assert "A saved prediction" not in md


def test_baseline_report_rejects_modified_artifacts(baseline_exports):
    writing, hard = baseline_exports
    with (writing / "instances.jsonl").open("a") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="completed artifact differs at instances.jsonl"):
        baseline_report.load_writing(writing)

    path = hard / "report.json"
    report = json.loads(path.read_bytes())
    report["rows"][0]["text_sha256"] = sha256_text("Different prediction.")
    write_json(path, report)
    with pytest.raises(ValueError, match="check row differs from its saved answer"):
        baseline_report.load_ifeval(hard)
