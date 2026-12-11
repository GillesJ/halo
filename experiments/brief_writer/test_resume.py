import json
from collections import Counter
from types import SimpleNamespace

import critic
import evaluate
import pytest
import splits
import torch
from records import file_sha256, read_jsonl, sha256_text, write_json, write_jsonl
from run_state import phase, progress
from splits import PROTOCOL, development_rubric


def test_phase_records_start_and_load_before_work_returns(tmp_path):
    states = []

    def snapshot():
        states.append(json.loads((tmp_path / "timing.json").read_bytes())["phases"][-1])

    with phase(tmp_path, "writer", snapshot) as loaded:
        assert states[-1]["started_at"] > 0 and not states[-1]["finished"]
        loaded(1.25)
        assert states[-1]["load_seconds"] == 1.25 and not states[-1]["finished"]
    assert states[-1]["finished"] and states[-1]["seconds"] >= states[0]["seconds"]


def test_resume_after_detector_and_criterion_crashes(tmp_path, monkeypatch):
    data = tmp_path / "data"
    prompts = [
        {
            "id": uid,
            "group_id": uid,
            "dataset": "beemo",
            "source_id": uid,
            "stratum": "writing",
            "source_split": "train",
            "split": "development",
            "revision": "fixture",
            "prompt": f"Write about {uid}",
            "language": "en",
            "rubric": development_rubric,
        }
        for uid in ("alpha", "beta", "empty")
    ]
    write_jsonl(data / "development.jsonl", prompts)
    pinned = {"development.jsonl": file_sha256(data / "development.jsonl")}
    monkeypatch.setattr(splits, "FROZEN_SPLIT_SHA256", pinned)
    write_json(data / "manifest.json", {"protocol": PROTOCOL, "files_sha256": pinned})
    settings = {"model": "fixture", "revision": "v1"}
    answers = [
        dict(
            r,
            settings=settings,
            seed=17,
            status="ok" if text else "empty",
            text=text,
            text_sha256=sha256_text(text),
            prompt_sha256=sha256_text(r["prompt"]),
        )
        for r, text in zip(prompts, ("first", "second", ""), strict=True)
    ]
    inputs = tmp_path / "native.jsonl"
    write_jsonl(inputs, answers)
    out = tmp_path / "run"
    args = [
        "--data",
        str(data),
        "--answers",
        str(inputs),
        "--suite",
        "development",
        "--device",
        "cpu",
        "--cache",
        str(tmp_path / "refs"),
        "--out",
        str(out),
    ]
    calls = Counter()
    failures = {"second", "criterion"}
    monkeypatch.setattr(evaluate, "require_mage_cleaner", lambda: None)

    def detector_loader(*_args):
        calls["detector_load"] += 1

        def score(text):
            calls[text] += 1
            if text in failures:
                failures.remove(text)
                raise RuntimeError("interrupted detector")
            return {"score": 4.0, "tokens": 1, "status": "ok"}

        return score

    score_answers = evaluate.score_answers
    monkeypatch.setattr(evaluate, "score_answers", lambda *a, **k: score_answers(*a, **k, loader=detector_loader))

    class Tokens(dict):
        def to(self, _device):
            return self

    tokenizer = SimpleNamespace(
        apply_chat_template=lambda *a, **k: Tokens(input_ids=torch.tensor([[1]])),
        decode=lambda *a, **k: '{"score": 7, "reason": "fixture"}',
    )

    def judge_model(*_args, **_kwargs):
        calls["judge_load"] += 1

        def generate(**_options):
            calls["grade"] += 1
            if calls["grade"] == 2 and "criterion" in failures:
                failures.remove("criterion")
                raise RuntimeError("interrupted critic")
            return torch.tensor([[1, 2]])

        model = SimpleNamespace(generate=generate, config=SimpleNamespace(max_position_embeddings=4096))
        return SimpleNamespace(eval=lambda: model)

    monkeypatch.setattr(
        critic, "load_templates", lambda _: {"evaluate_prompt": "{criteria} {response}", "evaluate_system": "grade"}
    )
    monkeypatch.setattr(critic.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(critic.AutoModelForCausalLM, "from_pretrained", judge_model)
    commits = []
    with pytest.raises(RuntimeError, match="interrupted detector"):
        evaluate.main(args, commit=lambda: commits.append(1))
    first = progress(out)
    assert commits and not first["complete"] and first["answers"] == 3
    assert json.loads((out / "request.json").read_bytes())["request"]["writer"]["settings"] == settings
    assert first["missing"]["detector"]["mage"] == ["beta", "empty"]
    ballots = (out / "ballots.jsonl").read_bytes()
    with pytest.raises(RuntimeError, match="interrupted critic"):
        evaluate.main([*args, "--resume"])
    second = progress(out)
    assert second["missing"]["critic"] == {"alpha": [1], "beta": [0, 1]}
    assert second["missing"]["detector"]["mage"] == []
    evaluate.main([*args, "--resume"])
    done = progress(out)
    assert done["complete"] and done["criterion_results"] == 4 and done["missing"]["critic"] == {}
    assert calls == {"first": 1, "second": 2, "detector_load": 2, "judge_load": 2, "grade": 5}
    phases = json.loads((out / "timing.json").read_bytes())["phases"]
    assert sum(p["computed_items"] for p in phases if p["stage"] == "critic") == 4
    assert sum(p["computed_items"] for p in phases if p["stage"] == "detector") == 3
    assert all(p["peak_device_allocated_bytes"] is None for p in phases)
    assert (out / "ballots.jsonl").read_bytes() == ballots
    rows = read_jsonl(out / "instances.jsonl")
    assert [r["quality"]["mean"] for r in rows] == [7, 7, None]
    assert [r["id"] for r in rows] == ["alpha", "beta", "empty"]
    report = json.loads((out / "report.json").read_bytes())["datasets"]
    assert report["beemo"]["detectors"]["mage"]["native_full"]["assigned"] == 3

    before = calls.copy()
    evaluate.main([*args, "--resume"])
    assert calls == before
    fresh = tmp_path / "from-pilot"
    evaluate.main([*args[:-1], str(fresh), "--reuse-from", str(out)])
    assert calls == before and progress(fresh)["complete"]
    reused = json.loads((fresh / "timing.json").read_bytes())["phases"]
    assert all(p["computed_items"] == 0 for p in reused)
    assert [p["reused_items"] for p in reused] == [0, 3, 4]
    undisturbed = tmp_path / "uninterrupted"
    evaluate.main([*args[:-1], str(undisturbed)])
    assert json.loads((undisturbed / "report.json").read_bytes())["datasets"] == report

    with pytest.raises(ValueError, match="run settings differ"):
        evaluate.main([*args, "--resume", "--seed", "29"])
    (fresh / "prompts.jsonl").unlink()
    with pytest.raises(ValueError, match="completed artifact differs at prompts.jsonl"):
        evaluate.main([*args[:-1], str(fresh), "--resume"])
    assert not (fresh / "prompts.jsonl").exists()
    (out / "report.md").write_text("changed")
    with pytest.raises(ValueError, match="completed artifact differs"):
        evaluate.main([*args, "--resume"])


def test_final_panel_is_graded_on_the_editorial_rubric_without_detectors(tmp_path, monkeypatch):
    data = tmp_path / "final"
    prompts = [
        {
            "id": f"writingprompts:{uid}",
            "group_id": uid,
            "dataset": "writingprompts",
            "revision": "archive",
            "source_id": uid,
            "source_split": "test",
            "split": "holdout",
            "language": "en",
            "prompt": f"Write an original short story from this premise.\n\n{uid}",
            "source_rows": [1],
        }
        for uid in ("g1", "g2")
    ]
    write_jsonl(data / "prompts.jsonl", prompts)
    write_json(data / "manifest.json", {"groups": 2})
    monkeypatch.setattr(splits, "FINAL_PANEL_SHA256", file_sha256(data / "prompts.jsonl"))
    settings = {"model": "fixture", "revision": "v1"}
    answers = [
        dict(
            r,
            settings=settings,
            seed=29,
            status="ok",
            text=t,
            text_sha256=sha256_text(t),
            prompt_sha256=sha256_text(r["prompt"]),
        )
        for r, t in zip(splits.read_final(data), ("one story", "another story"), strict=True)
    ]
    write_jsonl(tmp_path / "answers.jsonl", answers)

    class Tokens(dict):
        def to(self, _device):
            return self

    tokenizer = SimpleNamespace(
        apply_chat_template=lambda *a, **k: Tokens(input_ids=torch.tensor([[1]])),
        decode=lambda *a, **k: '{"score": 6, "reason": "fixture"}',
    )
    model = SimpleNamespace(
        generate=lambda **_: torch.tensor([[1, 2]]), config=SimpleNamespace(max_position_embeddings=4096)
    )
    monkeypatch.setattr(critic, "load_templates", lambda _: {"evaluate_prompt": "{criteria}", "evaluate_system": "s"})
    monkeypatch.setattr(critic.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    monkeypatch.setattr(
        critic.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: SimpleNamespace(eval=lambda: model)
    )
    out = tmp_path / "scored"
    args = ["--data", str(data), "--suite", "final", "--seed", "29", "--device", "cpu", "--answers"]
    evaluate.main([*args, str(tmp_path / "answers.jsonl"), "--cache", str(tmp_path / "c"), "--out", str(out)])
    rows = read_jsonl(out / "instances.jsonl")
    assert [r["quality"]["mean"] for r in rows] == [6, 6]
    assert all(r["rubric"] == development_rubric and r["detectors"] == {} for r in rows)
    write_jsonl(data / "prompts.jsonl", prompts[:1])
    with pytest.raises(ValueError, match="sealed final panel"):
        splits.read_final(data)
