import json
import sys
from copy import deepcopy
from types import SimpleNamespace

import evaluate
import pytest
import splits
import torch
from critic import load_critic, messages_for, parse_rating
from evaluate import published_responses, read_split, reuse_controls, score_answers
from prepare import PROTOCOL
from quality import apply_ratings, reader_packet
from records import file_sha256, matched_answers, read_jsonl, write_jsonl
from report import calibrated_cutoff, summarize, write_report


def prompt(idx):
    return {
        "id": f"writingbench:{idx}",
        "source_id": str(idx),
        "group_id": f"writingbench:{idx}",
        "dataset": "writingbench",
        "revision": "pinned-data",
        "split": "development",
        "stratum": "writing",
        "prompt": f"Do not show this instruction in the output {idx}.",
        "rubric": [
            {
                "name": f"rule {i}",
                "description": "one published criterion",
                **dict.fromkeys(("1-2", "3-4", "5-6", "7-8", "9-10"), "band"),
            }
            for i in range(5)
        ],
    }


def test_one_answer_for_every_measurement(tmp_path):
    prompts = [prompt(i) for i in range(4)]
    raw = tmp_path / "responses.jsonl"
    write_jsonl(
        raw,
        [
            {"index": 3, "response": ""},
            {"index": 2, "response": "long answer"},
            {"index": 0, "response": "  A visible answer.\n"},
            {"index": 1, "response": "other answer"},
        ],
    )
    rows = published_responses(prompts, raw, "fixture", "v1", 17)
    assert matched_answers(prompts, list(reversed(rows)), 17) == rows
    with pytest.raises(ValueError, match="every assigned"):
        matched_answers(prompts, rows[:-1], 17)
    with pytest.raises(ValueError, match="hash differs"):
        matched_answers(prompts, [dict(rows[0], text="edited"), *rows[1:]], 17)
    with pytest.raises(ValueError, match="seed"):
        matched_answers(prompts, [dict(rows[0], seed=2), *rows[1:]], 17)
    with pytest.raises(ValueError, match="rubric"):
        matched_answers(prompts, [dict(rows[0], rubric=[]), *rows[1:]], 17)
    with pytest.raises(ValueError, match="duplicate"):
        matched_answers(prompts, [rows[1], *rows[1:]], 17)
    seen = []

    def loader(name, device):
        def detector(text):
            seen.append((name, text))
            if text == "long answer":
                return {"score": None, "tokens": 513, "status": "overflow", "prefix_score": 4.0}
            return {"score": 4.0 if text == rows[0]["text"] else 3.0, "tokens": 8, "status": "ok"}

        return detector

    packet = reader_packet(rows)
    score_answers(rows, [], ["first", "second"], "cpu", loader=loader)
    assert seen == [(n, rows[i]["text"]) for n in ("first", "second") for i in range(3)]
    assert {b["text"] for b in packet} == {r["text"] for r in rows[:3]}
    spec = {"first": {"threshold": 3.0}, "second": {"threshold": 3.0}}
    run = {"settings": rows[0]["settings"], "seed": 17, "suite": "smoke", "detectors": spec}
    write_report(tmp_path, rows, [], run)
    report = json.loads((tmp_path / "report.json").read_bytes())["datasets"]["writingbench"]
    measure = report["detectors"]["first"]
    assert measure["native_full"]["flagged"] == 1
    assert measure["native_full"]["scored"] == 2
    assert measure["native_full"]["assigned"] == 4
    assert measure["native_full"]["assigned_rate_bounds"] == [0.25, 0.75]
    assert measure["native_window_including_prefix"]["rate"] == 2 / 3
    assert measure["calibrated_threshold_strict_gt"] is None
    assert report["all_detectors_unflagged_full"]["confirmed_pass_rate_on_assigned"] == 0.25
    assert report["writing_quality"]["mean_out_of_10"] is None
    assert all(
        r["source_id"] == p["source_id"] and p["revision"] == r["revision"]
        for p, r in zip(prompts, read_jsonl(tmp_path / "instances.jsonl"), strict=True)
    )
    rated = tmp_path / "completed.jsonl"
    write_jsonl(rated, [dict(packet[0], scores=[1, 2, 3, 4, 5]), dict(packet[1], scores=[None] * 4 + [6])])
    apply_ratings(rows, rated, "blind panel")
    quality = summarize(rows, [], run)["writingbench"]["writing_quality"]
    assert quality["mean_out_of_10"] == 3 and quality["rated"] == 1 and quality["assigned"] == 4
    write_jsonl(rated, [dict(packet[1], scores=[6, 6, 6, 6, None])])
    apply_ratings(rows, rated, "blind panel")
    assert summarize(rows, [], run)["writingbench"]["writing_quality"]["mean_out_of_10"] == 4.5
    write_jsonl(rated, [dict(packet[1], scores=[1, 6, 6, 6, 6])])
    with pytest.raises(ValueError, match="conflicting"):
        apply_ratings(rows, rated, "blind panel")
    for changes in ({"text": "swapped"}, {"rubric": []}, {"scores": [True] * 5}):
        write_jsonl(rated, [dict(packet[0], **changes)])
        with pytest.raises(ValueError):
            apply_ratings(rows, rated, "blind panel")


def test_unfinished_answer_cannot_earn_a_detector_pass():
    rows = [dict(prompt(1), status="token_limit", text="a visible fragment")]
    assert not reader_packet(rows)
    score_answers(
        rows,
        [],
        ("a", "b"),
        "cpu",
        loader=lambda *_: lambda text: {"tokens": 7, "score": -1, "status": "ok"},
    )
    panel = summarize(rows, [], {"detectors": {n: {"threshold": 0} for n in ("a", "b")}})["writingbench"]
    detector = panel["detectors"]["a"]
    assert detector["native_full"]["scored"] == detector["native_window_including_prefix"]["scored"] == 0
    assert detector["unfinished_visible_outputs"]["scored"] == 1
    assert panel["all_detectors_unflagged_full"]["confirmed_pass_rate_on_assigned"] == 0


def test_calibration_ties_coverage_and_source_isolation(tmp_path):
    assert calibrated_cutoff(list(range(400)), 200) == 380
    assert calibrated_cutoff([1] * 399, 250) is None
    assert calibrated_cutoff([1] * 500, 199) is None
    control_scores = [
        {
            "id": f"human-{i}",
            "dataset": "raid",
            "text": f"Human passage {i}",
            "split": "calibration" if i < 400 else "audit",
            "detectors": {"d": {"score": i if i < 400 else 380 + (i == 400), "status": "ok"}},
        }
        for i in range(600)
    ]
    rows = [
        {"dataset": ds, "status": "ok", "detectors": {"d": {"score": 381, "status": "ok"}}} for ds in ("raid", "beemo")
    ]
    run = {"detectors": {"d": {"threshold": 100}}}
    summary = summarize(rows, control_scores, run)
    raid = summary["raid"]["detectors"]["d"]
    assert raid["human_audit_calibrated_fpr"]["rate"] == 1 / 200
    assert raid["calibrated_full_at_nominal_5pct_fpr"]["rate"] == 1
    assert summary["beemo"]["detectors"]["d"]["calibrated_threshold_strict_gt"] is None
    spec = {"cpu": True}
    scored = tmp_path / "control-scores.jsonl"
    write_jsonl(scored, control_scores)
    (tmp_path / "report.json").write_text(
        json.dumps({"run": {"scoring": spec}, "sha256": {scored.name: file_sha256(scored)}})
    )
    controls = [{k: v for k, v in r.items() if k != "detectors"} for r in control_scores]
    reuse_controls(tmp_path, controls, spec)
    assert controls == control_scores
    with pytest.raises(ValueError, match="different scorer"):
        reuse_controls(tmp_path, controls, {})
    with pytest.raises(ValueError, match="passage"):
        reuse_controls(tmp_path, [dict(controls[0], text="replacement"), *controls[1:]], spec)


def test_publisher_import_and_manifest_integrity(tmp_path, monkeypatch):
    path = tmp_path / "smoke.jsonl"
    write_jsonl(path, [prompt(0), prompt(1)])
    manifest = {"protocol": PROTOCOL, "files_sha256": {path.name: file_sha256(path)}}
    monkeypatch.setattr("splits.FROZEN_SPLIT_SHA256", manifest["files_sha256"].copy())
    assert read_split(tmp_path, "smoke", manifest, "writingbench") == [prompt(0), prompt(1)]
    with pytest.raises(ValueError, match="prepared manifest"):
        read_split(tmp_path, "smoke", dict(manifest, protocol="earlier-split"), "writingbench")
    write_jsonl(path, [{"index": 0, "response": "answer"}])
    with pytest.raises(ValueError, match="prepared manifest"):
        read_split(tmp_path, "smoke", manifest, "writingbench")
    with pytest.raises(ValueError, match="missing WritingBench assignment"):
        published_responses([prompt(0), prompt(1)], path, "fixture", "rev", 17)
    write_jsonl(path, [{"index": 0, "response": "A"}, {"index": "0", "response": "B"}])
    with pytest.raises(ValueError, match="unique"):
        published_responses([prompt(0)], path, "fixture", "rev", 17)
    write_jsonl(
        path,
        [{"index": 0, "response": "<think>private</think>\n\nfinal"}, {"index": 1, "response": "<think>unfinished"}],
    )
    parsed = published_responses([prompt(0), prompt(1)], path, "fixture", "rev", 17)
    assert [(r["text"], r["status"]) for r in parsed] == [("final", "ok"), ("", "unparsed_channels")]


def test_check_saved_development_answers_counts_work_without_loading_models(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    data.mkdir()
    rows = [dict(prompt(i), dataset="tellmeastory") for i in range(3)]
    split = data / "development.jsonl"
    write_jsonl(split, rows)
    pinned = {split.name: file_sha256(split)}
    monkeypatch.setattr(splits, "FROZEN_SPLIT_SHA256", pinned)
    (data / "manifest.json").write_text(json.dumps({"protocol": PROTOCOL, "files_sha256": pinned}))
    raw = tmp_path / "published.jsonl"
    write_jsonl(raw, [{"index": 0, "response": "ok"}, {"index": 1, "response": "part"}, {"index": 2, "response": ""}])
    saved = published_responses([prompt(i) for i in range(3)], raw, "fixture", "rev", 17)
    saved = [{**answer, **row} for answer, row in zip(saved, rows, strict=True)]
    saved[1]["status"] = "token_limit"
    source = tmp_path / "answers.jsonl"
    write_jsonl(source, reversed(saved))
    clean = []
    monkeypatch.setattr(evaluate, "require_mage_cleaner", lambda: clean.append(True))
    monkeypatch.setattr(evaluate, "scorer_spec", lambda *_: pytest.fail("preflight initialized scoring"))
    args = ["--data", str(data), "--suite", "development", "--answers", str(source), "--check-answers"]

    evaluate.main(args)
    assert clean == [True]
    assert json.loads(capsys.readouterr().out) == {
        "assigned": 3,
        "datasets": {"tellmeastory": 3},
        "generation_status": {"ok": 1, "token_limit": 1, "empty": 1},
        "detectors": ["mage"],
        "full_answers_per_detector": 1,
        "partial_answers_per_detector": 1,
        "controls_per_detector": 0,
        "quality": "critic",
        "quality_eligible": 1,
        "critic_criteria": 5,
    }

    write_jsonl(source, saved[:-1])
    with pytest.raises(ValueError, match="every assigned"):
        evaluate.main(args)


def test_official_writing_set_is_final_only_and_scores_english_answers(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    path = data / "holdout.jsonl"
    rows = [dict(prompt(i), language=lang, split="holdout") for i, lang in enumerate(("zh", "en"))]
    write_jsonl(path, rows)
    pinned = {path.name: file_sha256(path)}
    monkeypatch.setattr(splits, "FROZEN_SPLIT_SHA256", pinned)
    (data / "manifest.json").write_text(json.dumps({"protocol": PROTOCOL, "files_sha256": pinned}))
    imported = tmp_path / "published.jsonl"
    write_jsonl(imported, [{"index": 1, "response": "English answer"}, {"index": 0, "response": "中文回答"}])
    seen = []

    def loader(name, _device):
        def detector(text):
            seen.append((name, text))
            return {"score": 0.0, "tokens": 2, "status": "ok"}

        return detector

    monkeypatch.setattr(evaluate, "score_answers", lambda *a, **kw: score_answers(*a, **kw, loader=loader))
    args = [
        "evaluate.py",
        "--data",
        str(data),
        "--source",
        "writingbench",
        "--device",
        "cpu",
        "--quality",
        "reader",
        "--model",
        "fixture",
        "--revision",
        "test",
        "--writingbench-responses",
        str(imported),
    ]
    for opts, expected in (([], 2), (["--english-only"], 1)):
        out = tmp_path / str(expected)
        monkeypatch.setattr(sys, "argv", [*args, "--suite", "holdout", "--out", str(out), *opts])
        evaluate.main()
        scored = read_jsonl(out / "instances.jsonl")
        panel = json.loads((out / "report.json").read_bytes())["datasets"]["writingbench"]
        assert (
            len(scored) == len(read_jsonl(out / "ballots.jsonl")) == panel["writing_quality"]["assigned"] == expected
        )
        assert panel["all_detectors_unflagged_full"]["assigned"] == 1
        if expected == 2:
            assert scored[0]["detectors"]["conpara"]["status"] == "unsupported_language"
    assert seen == [("conpara", "English answer"), ("binoculars", "English answer")] * 2
    for suite in ("smoke", "development"):
        monkeypatch.setattr(sys, "argv", [*args, "--suite", suite, "--out", str(tmp_path / suite)])
        with pytest.raises(SystemExit) as exc:
            evaluate.main()
        assert exc.value.code == 2 and not (tmp_path / suite).exists()


def test_critic_scores_exact_saved_text_once_per_criterion(monkeypatch, tmp_path):
    row = {**prompt(1), "text": "same\n\nanswer"}
    templates = {"evaluate_system": "grade", "evaluate_prompt": "{query}|{response}|{criteria}"}
    assert row["text"] in messages_for(row, row["rubric"][0], templates)[1]["content"]
    assert parse_rating('{"score":true,"reason":"invalid"}') is None
    assert parse_rating('{"score":10,"reason":""}') is None
    assert parse_rating("bare 10") is None
    seen = []

    class Batch(dict):
        def to(self, device):
            return self

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            seen.append(messages[-1]["content"])
            return Batch(input_ids=torch.tensor([[1, 2]]))

        def decode(self, tokens, **kwargs):
            assert tokens.tolist() == [3]
            return '```json\n{"score":8,"reason":"addresses the brief"}\n```'

    def generate(**options):
        assert options["temperature"] == options["repetition_penalty"] == 1.0
        assert (options["top_p"], options["top_k"], options["max_new_tokens"]) == (0.95, 0, 2048)
        return torch.tensor([[1, 2, 3]])

    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4096), generate=generate)
    monkeypatch.setattr("critic.load_templates", lambda cache: templates)
    monkeypatch.setattr("critic.AutoTokenizer.from_pretrained", lambda *a, **k: Tokenizer())
    monkeypatch.setattr(
        "critic.AutoModelForCausalLM.from_pretrained", lambda *a, **k: SimpleNamespace(eval=lambda: model)
    )
    score = load_critic("cpu", tmp_path)
    assert score(row)["mean"] == 8
    assert seen == [messages_for(row, c, templates)[1]["content"] for c in row["rubric"]]
    monkeypatch.setattr(Tokenizer, "decode", lambda *_args, **_kw: "unusable grade")
    attempts = score(row)
    assert attempts["status"] == "incomplete_rating" and attempts["mean"] is None
    assert [c["attempts"] for c in attempts["criteria"]] == [3] * 5
    model.config.max_position_embeddings = 10
    assert score(deepcopy(row))["mean"] is None
