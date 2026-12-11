import pytest
from journal import Journal
from records import write_jsonl
from shade_detector import audit_summary
from shade_grader import agreement, ballot, weighted_points


def test_fresh_and_replayed_grades_have_identical_file_hash_input(tmp_path):
    journal = Journal(tmp_path / "journal")
    key = {"answer": "test"}
    fresh = journal.compute("writing", key, lambda: {"scores": {"prose": 8, "arc": 7}, "quality": 0.8})
    replay = journal.compute("writing", key, lambda: pytest.fail("expected journal hit"))
    for path, grade in (("fresh", fresh), ("replay", replay)):
        write_jsonl(tmp_path / path, [grade], sort_keys=True)
    assert (tmp_path / "fresh").read_bytes() == (tmp_path / "replay").read_bytes()


def test_grade_has_no_authorship_label_and_exact_integer_weights():
    r = {"prompt": "Write a scene. End at dusk.", "narrative": True, "overall_preference": -2, "source_id": 17}
    message, schema = ballot(r, "They heard the bell.")
    assert "overall_preference" not in message and "source_id" not in message
    assert "End at dusk." in message and schema["required"] == ["fulfillment", "prose", "arc", "character"]
    assert weighted_points(dict.fromkeys(schema["required"], 10), True) == 900
    with pytest.raises(ValueError):
        weighted_points({"fulfillment": True, "prose": 6}, False)


def test_publisher_denominators_include_grader_ties_and_both_gates_are_required():
    rows = [
        {"group_id": str(i), "narrative": i < 16, "overall_preference": -2, "margin": 1 if i >= 8 else 0}
        for i in range(32)
    ]
    assert agreement(rows)["narrative"]["agreement"] == 0.75
    for r in rows[:8]:
        r["margin"] = -1
    decision = agreement(rows)
    assert decision["overall"]["passed"] and not decision["narrative"]["passed"] and not decision["passed"]


def test_audit_threshold_uses_only_calibration_and_reports_missing():
    controls = [
        {
            "id": str(i),
            "split": "calibration" if i < 200 else "audit",
            "score": i % 200,
            "status": "ok",
            "genre": "article",
            "words": 200,
        }
        for i in range(300)
    ]
    controls[-1]["status"] = "missing"
    result = audit_summary(controls)
    assert result["threshold"] == 189 and result["audit"]["all"]["scored"] == 99 and result["passed"]
    for row in controls[-15:]:
        row["score"] = 200
    assert not audit_summary(controls)["passed"]
