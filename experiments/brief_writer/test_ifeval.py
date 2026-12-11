import json
import sys
from types import SimpleNamespace

import ifeval
import pytest
from records import file_sha256, read_jsonl, sha256_text


def example(key):
    return {
        "key": key,
        "prompt": f"Prompt {key}",
        "instruction_id_list": ["length_constraints:number_words"],
        "kwargs": [{"num_words": 2, "relation": "at least"}],
    }


def test_prepare_holds_out_the_complete_publisher_file(tmp_path, monkeypatch):
    path = tmp_path / "input_data.jsonl"
    examples = [example(i) for i in range(541)]
    path.write_text("".join(json.dumps(x) + "\n" for x in examples))
    monkeypatch.setattr(ifeval, "INPUT", {"filename": path.name, "sha256": file_sha256(path), "url": path.as_uri()})
    monkeypatch.setattr(ifeval, "grader_files", lambda _: None)
    out = tmp_path / "prepared"
    monkeypatch.setattr(sys, "argv", ["ifeval.py", "prepare", "--cache", str(tmp_path), "--out", str(out)])
    ifeval.main()
    full = read_jsonl(out / "ifeval-full.jsonl")
    assert {row["id"] for row in full} == {f"ifeval:{i}" for i in range(541)}
    for row, original in zip(full, examples, strict=True):
        assert row["source_split"] == "data/input_data.jsonl" and row["split"] == "holdout"
        assert {k: row[k] for k in original} == original
    retired = out / "ifeval-development.jsonl"
    assert not retired.exists()
    retired.touch()
    with pytest.raises(ValueError, match="fresh --out directory"):
        ifeval.main()


def test_local_assignments_require_the_pinned_release(tmp_path):
    with pytest.raises(ValueError, match="missing from the cache"):
        ifeval.assignments(tmp_path, local_files_only=True)
    (tmp_path / ifeval.INPUT["filename"]).write_text("{}\n")
    with pytest.raises(ValueError, match="differs from its pinned source"):
        ifeval.assignments(tmp_path, local_files_only=True)


def test_grade_counts_every_assignment_and_validates_greedy_answers():
    prompts = [
        {
            **example(i),
            "id": f"ifeval:{i}",
            "source_id": str(i),
            "source_split": "data/input_data.jsonl",
            "split": "holdout",
        }
        for i in range(5)
    ]
    prompts[1]["instruction_id_list"].append("length_constraints:number_paragraphs")
    prompts[1]["kwargs"].append({"num_paragraphs": 1})
    settings = {"model": "fixture", "revision": "fixture", "sampling": {"do_sample": False}}
    answers = [
        {
            **p,
            "settings": settings,
            "seed": 17,
            "text": text,
            "status": status,
            "prompt_sha256": sha256_text(p["prompt"]),
            "text_sha256": sha256_text(text),
        }
        for p, status, text in zip(
            prompts[:4],
            ("ok", "length", "length", "empty"),
            ("two words", "partial answer\n\nextra paragraph", "partial answer", ""),
            strict=True,
        )
    ]

    def check(item, text):
        assert item.instruction_id_list[0] == "length_constraints:number_words"
        checks = [len(text.split()) >= item.kwargs[0]["num_words"]]
        if len(item.instruction_id_list) == 2:
            checks.append(len(text.split("\n\n")) == item.kwargs[1]["num_paragraphs"])
        return SimpleNamespace(follow_instruction_list=checks, follow_all_instructions=all(checks))

    grader = SimpleNamespace(
        InputExample=SimpleNamespace,
        test_instruction_following_strict=lambda item, texts: check(item, texts[item.prompt]),
        test_instruction_following_loose=lambda item, texts: check(item, texts[item.prompt].split("\n\n")[0]),
    )
    report = ifeval.grade(prompts, list(reversed(answers)), 17, grader)
    overall = report["overall"]
    assert overall["strict_prompt_accuracy"] == 2 / 5
    assert overall["loose_prompt_accuracy"] == 3 / 5
    assert overall["strict_instruction_accuracy"] == 3 / 6
    assert overall["loose_instruction_accuracy"] == 4 / 6
    assert overall["complete_strict_prompt_accuracy"] == 1 / 5
    assert overall["failed_constraints"] == {
        "length_constraints:number_words": 2,
        "length_constraints:number_paragraphs": 1,
    }
    assert [r["status"] for r in report["rows"]] == ["ok", "length", "length", "empty", "missing_answer"]
    assert overall["assigned"] == 5
    assert overall["instructions_assigned"] == 6
    assert report["rows"][1]["checks"] == [True, False]
    assert report["rows"][1]["loose_checks"] == [True, True]
    assert all(row["source_split"] == "data/input_data.jsonl" and row["split"] == "holdout" for row in report["rows"])
    assert report["rows"][-1]["text_sha256"] is None
    settings["sampling"]["do_sample"] = True
    with pytest.raises(ValueError, match="greedy"):
        ifeval.grade(prompts, answers, 17, grader)
    settings["sampling"]["do_sample"] = False
    answers[0]["kwargs"] = [{}]
    with pytest.raises(ValueError, match="differs from the assignment"):
        ifeval.grade(prompts, answers, 17, grader)
