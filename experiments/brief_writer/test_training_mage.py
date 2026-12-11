from unittest.mock import Mock

import pytest
from records import file_sha256, write_json, write_jsonl
from training_mage import audited_pairs, label_pair


def test_training_detector_only_breaks_complete_editorial_ties():
    row = {
        "id": "p",
        "split": "preference",
        "human": "first",
        "rejected": "second",
        "ratings": {"id": "p", "human": {"score": 8}, "draft": {"score": 7}},
    }
    scorer = Mock()
    assert not label_pair(row, scorer)["training_mage"]["prefer_draft"]
    scorer.assert_not_called()
    row["ratings"]["draft"]["score"] = 8
    scorer.side_effect = [{"status": "ok", "score": 6}, {"status": "ok", "score": 2}]
    assert label_pair(row, scorer)["training_mage"]["prefer_draft"]
    scorer.side_effect = [{"status": "ok", "score": 6}, {"status": "overflow", "score": None, "prefix_score": 1}]
    assert not label_pair(row, scorer)["training_mage"]["prefer_draft"]
    with pytest.raises(ValueError):
        label_pair({**row, "split": "holdout"}, scorer)


def test_training_recomputes_preferences_before_using_uploaded_labels(tmp_path):
    row = {
        "id": "p",
        "split": "preference",
        "human": "first",
        "rejected": "second",
        "ratings": {"id": "p", "human": {"score": 8}, "draft": {"score": 8}},
    }
    labelled = label_pair(row, lambda text: {"status": "ok", "score": 6 if text == "first" else 2})
    source, target = tmp_path / "pairs.jsonl", tmp_path / "mage-pairs/pairs.jsonl"
    write_jsonl(source, [row])
    labelled["training_mage"]["prefer_draft"] = False
    write_jsonl(target, [labelled])
    write_json(
        target.with_name("audit.json"),
        {"input_sha256": file_sha256(source), "output_sha256": file_sha256(target), "groups": 1},
    )
    with pytest.raises(ValueError, match="annotation changed"):
        audited_pairs(source, [row], pilot=True)
