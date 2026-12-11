"""The public training-data layout withholds unlicensed text and restores the trained rows byte for byte."""

import json

import pytest
from records import file_sha256, sha256_text
from release_dataset import frozen_line, public_tables, rebuilt_lines, write_verified

STORY = {
    "id": "writingprompts-train:abc",
    "group_id": "writingprompts-train:abc",
    "dataset": "writingprompts",
    "revision": "archive",
    "source_id": "12",
    "source_split": "train",
    "domain": "story",
    "premise": "A lighthouse keeper finds a letter addressed to her future self.",
    "prompt": "Write an original short story from this premise.\n\nA lighthouse keeper finds a letter.",
    "kind": "story",
    "prompt_tokens": 30,
    "batch": 0,
    "split": "train",
}
RAID = {
    "id": "raid:1",
    "group_id": "raid:1",
    "dataset": "raid",
    "revision": "sha256:raid",
    "source_id": "1",
    "source_row_id": "row-1",
    "source_split": "train",
    "domain": "books",
    "prompt": 'Write the body of a plot summary for a novel titled "Tides".',
    "kind": "raid",
    "prompt_tokens": 30,
    "batch": 0,
    "split": "train",
}
HELD = {**STORY, "id": "writingprompts-train:def", "split": "validation"}
del HELD["batch"]


def public():
    tables = public_tables({"train": [STORY, RAID], "validation": [HELD]})
    return {name: table.to_pylist() for name, table in tables.items()}


def test_public_rows_withhold_forum_text_and_share_one_schema():
    tables = public_tables({"train": [STORY, RAID], "validation": [HELD]})
    assert tables["train"].schema == tables["validation"].schema
    assert str(tables["validation"].schema.field("batch").type) == "int64"
    splits = public()
    story, raid = splits["train"]
    assert story["premise"] is None and story["prompt"] is None and story["withheld"] == ["premise", "prompt"]
    assert STORY["premise"] not in json.dumps(splits)
    assert raid["prompt"] == RAID["prompt"] and raid["withheld"] == [] and raid["premise"] is None


def test_restore_rebuilds_the_trained_file(tmp_path):
    sources = {"writingprompts": {r["id"]: r for r in (STORY, HELD)}}
    lines = list(rebuilt_lines(public()["train"], sources))
    assert lines == [frozen_line(STORY), frozen_line(RAID)]
    expected = sha256_text("".join(line + "\n" for line in lines))
    write_verified(tmp_path / "train.jsonl", lines, expected)
    assert file_sha256(tmp_path / "train.jsonl") == expected


def test_restore_refuses_changed_source_text():
    changed = {**STORY, "premise": STORY["premise"].replace("future", "past")}
    with pytest.raises(ValueError, match="differs from the trained one"):
        list(rebuilt_lines(public()["train"], {"writingprompts": {STORY["id"]: changed}}))


def test_restore_refuses_a_row_missing_from_the_source():
    with pytest.raises(ValueError, match="not in the pinned"):
        list(rebuilt_lines(public()["validation"], {"writingprompts": {STORY["id"]: STORY}}))


def test_restore_writes_nothing_when_the_file_digest_differs(tmp_path):
    lines = [frozen_line(STORY)]
    with pytest.raises(ValueError, match="would differ"):
        write_verified(tmp_path / "train.jsonl", lines, sha256_text(frozen_line(RAID) + "\n"))
    assert not (tmp_path / "train.jsonl").exists()
