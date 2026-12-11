import pytest
from prose_screen import select_pairs, selected_folder


def test_training_selection_preserves_order_caps_explanations_and_requires_prose_quality():
    rows = [{"id": str(i), "genre": g} for i, g in enumerate(["creative"] * 18 + ["explanatory"] * 50)]
    grades = [{"id": r["id"], "chosen": {"score": 8}, "rejected": {"score": 8}} for r in rows]
    grades[0]["rejected"]["score"] = 9
    grades[1]["chosen"] = None
    selected = select_pairs(rows, grades)
    assert len(selected) == 32 and sum(r["genre"] == "creative" for r in selected) == 16
    assert [r["id"] for r in selected] == [str(i) for i in range(2, 34)]
    with pytest.raises(ValueError, match="assignments"):
        select_pairs(rows, list(reversed(grades)))

    reverse = select_pairs(rows[::-1], grades[::-1])
    assert len(reverse) == 32 and sum(r["genre"] == "explanatory" for r in reverse) == 16


def test_supplement_is_used_only_after_original_selection_misses(tmp_path):
    summary = tmp_path / "selection.json"
    summary.write_text('{"qualifies": true}')
    assert selected_folder(tmp_path) == tmp_path
    summary.write_text('{"qualifies": false}')
    assert selected_folder(tmp_path) == tmp_path / "helpsteer2"
    (tmp_path / "helpsteer2").mkdir()
    (tmp_path / "helpsteer2/selection.json").write_text('{"qualifies": false}')
    assert selected_folder(tmp_path) == tmp_path / "derived"


def test_derived_pairs_need_a_strict_fulfillment_win_in_addition_to_prose():
    rows = [{"id": str(i), "genre": "creative", "require_fulfillment": True} for i in range(8)]
    grades = [
        {
            "id": r["id"],
            "chosen": {"score": 8},
            "rejected": {"score": 8},
            "fulfillment": {"id": r["id"], "chosen": {"score": 8}, "rejected": {"score": 7}},
        }
        for r in rows
    ]
    assert len(select_pairs(rows, grades)) == 8
    grades[0]["fulfillment"]["rejected"]["score"] = 8
    assert not select_pairs(rows, grades)
    grades[0]["fulfillment"]["id"] = "stranger"
    with pytest.raises(ValueError, match="fulfillment ratings"):
        select_pairs(rows, grades)
