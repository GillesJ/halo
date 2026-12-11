import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import transfer
from records import file_sha256


@pytest.fixture
def release(tmp_path, monkeypatch):
    rows = [
        {"id": 8, "prompt_id": "test-item", "category": "Generation", "prompt": "publish", "human_output": "human A"},
        {"id": 2, "prompt_id": "train-item", "category": "Rewrite", "prompt": "rewrite", "human_output": "human B"},
    ]
    path = tmp_path / "beemo.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    for split, ids in (("train", ["train-item", "train-item"]), ("test", ["outside-beemo", "test-item"])):
        file = tmp_path / f"{split}.parquet"
        pq.write_table(pa.table({"prompt_id": ids}), file)
        monkeypatch.setitem(
            transfer.PARENT_SOURCES,
            f"no_robots_{split}",
            {"filename": file.name, "sha256": file_sha256(file), "url": file.as_uri()},
        )
    return path, tmp_path / "cache"


def test_parent_split_follows_original_id_for_prompts_and_human_controls(release):
    path, cache = release
    result = list(transfer.beemo_rows(path, {"8": "holdout", "2": "calibration"}, cache))
    for (_, parent_id, _, payload), expected_split in zip(result, ["test", "train"], strict=True):
        assert payload["parent_split"] == expected_split
        assert payload["parent_dataset"] == "HuggingFaceH4/no_robots"
        assert payload["parent_revision"] == transfer.PARENT_REVISION
        assert payload["parent_id"] == parent_id
    assert result[0][:3] == ("8", "test-item", "Generation")
    assert result[0][3]["prompt"] == "publish" and "text" not in result[0][3]
    assert result[1][:3] == ("2", "train-item", "Rewrite")
    assert result[1][3]["text"] == "human B" and "prompt" not in result[1][3]


@pytest.mark.parametrize(
    "roles", [{}, {"8": "development"}, {"8": "calibration"}, {"8": "audit"}, {"8": "holdout", "2": "holdout"}]
)
def test_test_membership_cannot_be_reassigned_or_omitted(release, roles):
    path, cache = release
    with pytest.raises(ValueError, match="cannot have assignment"):
        list(transfer.beemo_rows(path, roles, cache))


def test_rejects_an_unselected_beemo_prompt_with_no_parent(release):
    path, cache = release
    rows = pq.read_table(path).to_pylist()
    rows[1]["prompt_id"] = "missing"
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match="has no No Robots parent"):
        list(transfer.beemo_rows(path, {"8": "holdout"}, cache))


def test_rejects_prompt_id_in_both_parent_splits(release, monkeypatch):
    path, cache = release
    file = path.parent / "test.parquet"
    pq.write_table(pa.table({"prompt_id": ["train-item", "test-item"]}), file)
    monkeypatch.setitem(transfer.PARENT_SOURCES["no_robots_test"], "sha256", file_sha256(file))
    with pytest.raises(ValueError, match="occurs in both splits"):
        list(transfer.beemo_rows(path, {"8": "holdout"}, cache))
