import json
import sys

import pytest
from compare import compare_runs, main, paired_summary
from records import file_sha256, read_jsonl, sha256_text, write_jsonl
from report import summarize, write_report

SAMPLING = {
    "do_sample": True,
    "max_new_tokens": 512,
    "use_cache": True,
    "eos_token_id": 2,
    "pad_token_id": 1,
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
}


def saved_run(
    path, arm, seed, *, settings_changes=None, rater="reader", scorer="code", controls=None, bilingual=False
):
    settings = {
        "model": "same Mini base",
        "revision": "pinned",
        "adapter": "tuned" if arm == "candidate" else None,
        "sampling": SAMPLING,
        "reasoning_effort": 0.2,
        "tokenizer_revision": "release",
        "template_sha256": "chat",
        "attention": "eager",
        "dtype": "bf16",
        "torch": "2",
        "transformers": "5",
        "cuda": "13",
        "gpu": "RTX",
        "deterministic_algorithms": True,
        "cublas_workspace_config": ":4096:8",
        "generator_sha256": "generator",
        **(settings_changes or {}),
    }
    spec = {
        n: {"threshold": 0, "comparison": ">", "revisions": {"snapshot": "pin"}} for n in ("conpara", "binoculars")
    }
    prompts, answers, instances = [], [], []
    datasets = ["writingbench", "writingbench", "raid"]
    if bilingual:
        datasets.append("writingbench")
    for i, ds in enumerate(datasets):
        key = f"{ds}:{i}"
        prompt = {
            "id": key,
            "group_id": key,
            "source_id": str(i),
            "source_row_id": str(i),
            "source_split": "source",
            "stratum": "essay",
            "dataset": ds,
            "revision": "dataset-rev",
            "split": "holdout",
            "prompt": f"Prompt {i}",
        }
        if ds == "writingbench":
            prompt["rubric"] = [f"criterion {j}" for j in range(5)]
        if bilingual:
            prompt["language"] = "zh" if i == 3 else "en"
        text = f"text {arm} {i} {seed}"
        answer = {
            **prompt,
            "seed": seed,
            "item_seed": seed + i,
            "settings": settings,
            "text": text,
            "status": "ok",
            "text_sha256": sha256_text(text),
            "prompt_sha256": sha256_text(prompt["prompt"]),
        }
        prompts.append(prompt)
        answers.append(answer)
        flag = int(i == 0) if arm == "base" else (None if i == 1 and seed == 29 else int(i == 1))
        readings = {
            "conpara": {
                "score": flag,
                "status": "ok" if flag is not None else "overflow",
                "prefix_score": 1 if flag is None else None,
            },
            "binoculars": {"score": -1, "status": "ok", "prefix_score": None},
        }
        if prompt.get("language") == "zh":
            readings = {name: {"score": None, "status": "unsupported_language"} for name in spec}
        instance = {
            **{k: v for k, v in answer.items() if k != "settings"},
            "model": settings["model"],
            "model_revision": settings["revision"],
            "adapter": settings["adapter"],
            "detectors": readings,
        }
        if ds == "writingbench":
            ratings = {
                ("base", 17): [8, 5],
                ("base", 29): [6, 9],
                ("candidate", 17): [8, 6],
                ("candidate", 29): [8, None],
            }
            rating = (2 if arm == "base" else 10) if i == 3 else ratings[(arm, seed)][i]
            instance["quality"] = {
                "status": "rated" if rating is not None else "awaiting_reader",
                "mean": rating,
                "rater": rater,
            }
        instances.append(instance)
    path.mkdir()
    write_jsonl(path / "prompts.jsonl", prompts)
    write_jsonl(path / "answers.jsonl", answers)
    run = {
        "protocol": "fixture-v1",
        "source": "all",
        "suite": "holdout",
        "seed": seed,
        "settings": settings,
        "manifest_sha256": "manifest",
        "prompts_sha256": file_sha256(path / "prompts.jsonl"),
        "answers_sha256": file_sha256(path / "answers.jsonl"),
        "quality_rater": rater,
        "quality_protocol": {"method": "reader", "code_sha256": "rubric"},
        "detectors": spec,
        "scoring": {
            "device": "cuda",
            "gpu": "RTX",
            "tokenizers": "1",
            "torch": "2",
            "transformers": "5",
            "code_sha256": scorer,
            "detectors": spec,
        },
    }
    write_report(path, instances, controls or [], run)
    return path


def test_comparison_pairs_identical_outputs_and_resamples_groups(tmp_path, monkeypatch):
    base = [saved_run(tmp_path / f"base{s}", "base", s) for s in (29, 17)]
    tuned = [saved_run(tmp_path / f"tuned{s}", "candidate", s) for s in (17, 29)]
    out = tmp_path / "comparison.json"
    monkeypatch.setattr(
        sys, "argv", ["compare.py", "--base", *map(str, base), "--candidate", *map(str, tuned), "--out", str(out)]
    )
    main()
    result = json.loads(out.read_text())
    assert result["seeds"] == [17, 29] and result["writers"]["candidate"]["adapter"] == "tuned"
    wb = result["datasets"]["writingbench"]
    m = wb["detectors"]["conpara"]["native_full_flag_rate"]
    assert (m["base"], m["candidate"], m["candidate_minus_base"]) == (0.5, 0.5, 0)
    assert (m["assigned_per_arm"], m["candidate_observed"], m["paired_observed"], m["source_groups"]) == (4, 3, 3, 2)
    assert m["paired_group_bootstrap95"] == [-1, 1]
    q = wb["paired_rubric_mean_out_of_10"]
    assert (q["base"], q["candidate"], q["candidate_minus_base"], q["paired_group_bootstrap95"]) == (6, 7, 1, [1, 1])
    worst = wb["rubric_worst_case_on_all_assigned"]
    assert (worst["candidate_minus_base"], worst["paired_observed"], worst["assigned_per_arm"]) == (-1.25, 3, 4)
    assert wb["joint_unflagged_native_all_assigned"]["candidate"] == 0.5
    assert wb["joint_unflagged_native_paired_full"]["paired_observed"] == 3
    assert wb["detectors"]["conpara"]["native_window_flag_rate"]["paired_observed"] == 4
    assert wb["joint_unflagged_calibrated_all_assigned"] is None
    assert "paired_rubric_mean_out_of_10" not in result["datasets"]["raid"]
    assert compare_runs(base[::-1], tuned[::-1])["datasets"] == result["datasets"]
    with pytest.raises(FileExistsError):
        main()
    assert paired_summary([[(None, 1)], [(1, None)]])["candidate_minus_base"] is None


def test_bilingual_quality_and_english_detector_denominators(tmp_path):
    base = saved_run(tmp_path / "base", "base", 17, bilingual=True)
    candidate = saved_run(tmp_path / "candidate", "candidate", 17, bilingual=True)
    single = json.loads((base / "report.json").read_text())["datasets"]["writingbench"]
    assert single["assigned_by_language"] == {"en": 2, "zh": 1}
    assert single["writing_quality"]["mean_out_of_10"] == 5
    assert single["english_writing_quality"]["mean_out_of_10"] == 6.5
    assert single["detectors"]["conpara"]["native_full"]["assigned"] == 2
    assert single["all_detectors_unflagged_full"]["confirmed_pass_rate_on_assigned"] == 0.5
    assert "| writingbench | conpara | 3 | 2 |" in (base / "report.md").read_text()

    panel = compare_runs([base], [candidate])["datasets"]["writingbench"]
    assert (panel["assigned_groups"], panel["detector_eligible_english_groups"]) == (3, 2)
    paired = panel["paired_rubric_mean_out_of_10"]
    assert (paired["base"], paired["candidate_minus_base"], paired["assigned_per_arm"]) == (6.5, 0.5, 2)
    full = panel["all_language_writing_quality"]["paired_rubric_mean_out_of_10"]
    assert (full["base"], full["candidate_minus_base"], full["assigned_per_arm"]) == (5, 3, 3)
    assert panel["joint_unflagged_native_all_assigned"]["base"] == 0.5
    assert panel["detectors"]["conpara"]["native_full_flag_rate"]["assigned_per_arm"] == 2


def test_project_rubric_covers_only_graded_assignments():
    rows = [
        {"dataset": "raid", "status": "ok", "detectors": {"d": {"score": 1, "status": "ok"}}},
        {"dataset": "raid", "status": "ok", "detectors": {"d": {"score": 1, "status": "ok"}}},
    ]
    rows[0].update(rubric=["clarity"], rubric_source="halo-editorial-v1", quality={"status": "rated", "mean": 7})
    panel = summarize(rows, [], {"detectors": {"d": {"threshold": 0}}})["raid"]
    assert panel["assigned"] == 2 and panel["writing_quality"]["assigned"] == 1
    assert panel["writing_quality"]["mean_out_of_10"] == 7 and panel["rubric_sources"] == ["halo-editorial-v1"]


@pytest.mark.parametrize("field", ["language", "parent_dataset", "parent_split", "parent_revision", "parent_id"])
def test_optional_source_provenance_matches_native_and_reader_runs(tmp_path, field):
    base = saved_run(tmp_path / "base", "base", 17)
    candidate = saved_run(tmp_path / "candidate", "candidate", 17)
    run = json.loads((candidate / "report.json").read_text())["run"]
    rows = read_jsonl(candidate / "instances.jsonl")
    rows[0][field] = "en" if field == "language" else "new parent"
    write_report(candidate, rows, [], run)
    with pytest.raises(ValueError, match="instances differ from the saved generation"):
        compare_runs([base], [candidate])

    (candidate / "prompts.jsonl").unlink()
    (candidate / "answers.jsonl").unlink()
    write_report(candidate, rows, [], {**run, "ratings_sha256": "reader ratings"})
    with pytest.raises(ValueError, match="assignment IDs, provenance"):
        compare_runs([base], [candidate])


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"settings_changes": {"gpu": "H200"}}, "conditions"),
        ({"settings_changes": {"sampling": {**SAMPLING, "temperature": 1}}}, "conditions"),
        ({"settings_changes": {"sampling": {}}}, "incomplete native decoding"),
        ({"rater": "different judge"}, "conditions"),
        ({"scorer": "different scorer"}, "conditions"),
        ({"settings_changes": {"format": "WritingBench index/response"}}, "native writer"),
        (
            {
                "controls": [
                    {
                        "id": "control",
                        "dataset": "raid",
                        "split": "audit",
                        "detectors": {
                            "conpara": {"score": 1},
                            "binoculars": {"score": 0},
                        },
                    }
                ]
            },
            "conditions",
        ),
    ],
)
def test_comparison_rejects_mixed_conditions(tmp_path, changes, message):
    b = saved_run(tmp_path / "base", "base", 17)
    c = saved_run(tmp_path / "candidate", "candidate", 17, **changes)
    with pytest.raises(ValueError, match=message):
        compare_runs([b], [c])


def test_seeds_provenance_and_artifacts_are_checked(tmp_path):
    b = saved_run(tmp_path / "base", "base", 17)
    c = saved_run(tmp_path / "candidate", "candidate", 29)
    with pytest.raises(ValueError, match="seed sets"):
        compare_runs([b], [c])
    with pytest.raises(ValueError, match="repeated seed"):
        compare_runs([b, b], [c])
    same = saved_run(tmp_path / "candidate17", "candidate", 17)
    path = same / "instances.jsonl"
    rows = read_jsonl(path)
    rows[0]["text"] = "substitute answer"
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match="differs from its report"):
        compare_runs([b], [same])
    report_path = same / "report.json"
    report = json.loads(report_path.read_text())
    report["sha256"]["instances.jsonl"] = file_sha256(path)
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="hash mismatch"):
        compare_runs([b], [same])


def test_reader_derivatives_pair_calibration_within_source(tmp_path):
    controls = [
        {
            "id": f"raid:control-{i}",
            "dataset": "raid",
            "split": "calibration" if i < 400 else "audit",
            "detectors": {n: {"score": 0.5} for n in ("conpara", "binoculars")},
        }
        for i in range(600)
    ]
    paths = [saved_run(tmp_path / arm, arm, 17, controls=controls) for arm in ("base", "candidate")]
    for path in paths:
        # A derivative written by report.py retains the generation digests and scored instances.
        (path / "prompts.jsonl").unlink()
        (path / "answers.jsonl").unlink()
        report_path = path / "report.json"
        report = json.loads(report_path.read_text())
        report["run"]["ratings_sha256"] = sha256_text(str(path))
        report_path.write_text(json.dumps(report))
    result = compare_runs([paths[0]], [paths[1]])
    assert result["datasets"]["raid"]["joint_unflagged_calibrated_all_assigned"]["candidate"] == 1
    assert result["conditions"]["calibrated_cutoffs"]["raid"]["conpara"] == 0.5
    assert result["datasets"]["writingbench"]["detectors"]["conpara"]["calibrated_full_flag_rate"] is None


def test_comparison_pairs_vllm_arms_and_rejects_mixed_engines(tmp_path):
    settings = {
        "engine": "vllm",
        "engine_version": "test-version",
        "engine_image": "test-image",
        "engine_options": {"max_num_seqs": 8},
        "chunk_size": 32,
        "scheduling": "offline-in-process",
        "base_revision": "frozen",
    }
    base = saved_run(tmp_path / "vllm-base", "base", 17, settings_changes=settings)
    candidate = saved_run(tmp_path / "vllm-candidate", "candidate", 17, settings_changes=settings)
    compare_runs([base], [candidate])
    serial = saved_run(tmp_path / "serial", "candidate", 17)
    with pytest.raises(ValueError, match="conditions"):
        compare_runs([base], [serial])
