"""Regression checks for the published preference partition and edit labels."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from paper_collection import published_counts, published_splits, reserved_group, verify_published_pilot
from published_pairs import collect, freeze
from published_sources import beemo
from training_data import Overlap
from writer_release import BASE, REVISION


def test_full_fit_requires_the_same_pilots_development_win(tmp_path):
    method = "dpo-published-mix"
    folder = tmp_path / "screened-pilot" / method
    (folder / "comparison").mkdir(parents=True)
    (folder / "trained.json").write_text(json.dumps({"steps": 8, "adapter_sha256": "adapter"}))
    path = folder / "comparison/comparison.json"
    report = {
        "conditions": {"suite": "development"},
        "seeds": [17],
        "writers": {
            "base": {"model": BASE, "revision": REVISION, "adapter": None},
            "candidate": {"adapter": {"adapter_model.safetensors": "adapter"}},
        },
        "observed_development_gate": False,
    }
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="development"):
        verify_published_pilot(tmp_path, method)
    report["observed_development_gate"] = True
    path.write_text(json.dumps(report))
    verify_published_pilot(tmp_path, method)
    report["writers"]["candidate"]["adapter"]["adapter_model.safetensors"] = "different"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="development"):
        verify_published_pilot(tmp_path, method)


def test_matched_budgets_shared_validation_and_immutable_data(tmp_path):
    pools = {role: {s: [] for s in ("pedrotti", "litbench", "beemo")} for role in ("train", "validation")}
    for source in pools["train"]:
        for i in range(500):
            key = f"{source}/{i}"
            role = "validation" if reserved_group(key) else "train"
            pools[role][source].append({"id": key, "group_id": key, "source_split": "train", "dataset": source})
    val_hashes = set()
    for method in ("dpo-pedrotti", "dpo-published-mix", "dpo-published-edits"):
        folder = tmp_path / method
        freeze(pools, "catalog", folder, method, "screened-pilot")
        training, validation = published_splits(folder, method, "screened-pilot")
        assert (len(training), len(validation)) == (64, 12)
        val_hashes.add((folder / "validation.jsonl").read_bytes())
        freeze(pools, "catalog", folder, method, "screened-pilot")
        with (folder / "train.jsonl").open("a") as out:
            out.write("\n")
        with pytest.raises(ValueError, match="hash mismatch"):
            published_splits(folder, method, "screened-pilot")
    assert len(val_hashes) == 1
    assert sum(published_counts("dpo-published-mix", "full")["train"].values()) == 7000


def test_collect_excludes_duplicate_premises_cross_split_text_and_overlength():
    class Tokenizer:
        eos_token_id = 2

        def apply_chat_template(self, dialog, **kwargs):
            return [0] * (3072 if dialog[-1]["content"] == "oversized" else 1) + [2]

    groups = [f"source-{i}" for i in range(1000)]
    held = next(k for k in groups if reserved_group(k))
    train = [k for k in groups if not reserved_group(k)]

    def row(key, label, chosen, group_text):
        return {
            "id": label,
            "group_id": key,
            "dataset": "litbench",
            "group_text": group_text,
            "prompt": group_text,
            "chosen": chosen,
            "rejected": "rejected " + label,
        }

    rows = [
        row(held, "held", "the val response", "protected premise"),
        row(train[0], "conflict", "the val response", "different task"),
        row(train[1], "length", "oversized", "long story"),
        row(train[2], "good", "another answer", "novel premise"),
        row(train[2], "sibling", "sibling answer", "novel premise"),
    ]
    pools, _ = collect(rows, Overlap(), Tokenizer())
    assert len(pools["train"]["litbench"]) == 1
    assert pools["train"]["litbench"][0]["group_id"] == train[2]
    assert pools["validation"]["litbench"][0]["id"] == "held"


def test_beemo_joins_parent_roles_and_uses_expert_edit(tmp_path, monkeypatch):
    import published_sources  # noqa: PLC0415

    folder = tmp_path / "Beemo"
    folder.mkdir()
    roles = tmp_path / "selection.json"
    roles.write_text(json.dumps({"beemo": {"development": ["1"], "holdout": ["3"], "calibration": [], "audit": []}}))
    monkeypatch.setattr(published_sources, "SELECTION", roles)
    for split, ids in (("train", ["seen", "fresh"]), ("test", ["test"])):
        pq.write_table(pa.table({"prompt_id": ids}), folder / f"no-robots-{split}.parquet")
    records = []
    for i, parent in enumerate(("seen", "seen", "test", "fresh"), 1):
        records.append(
            dict(
                id=i,
                prompt_id=parent,
                prompt=parent,
                category="Writing",
                model="base",
                human_edits=f"editor {parent}",
                human_output="human reference",
                model_output="unedited draft",
                **{"gpt-4o_edits": "gpt edit", "llama-3.1-70b_edits": "llama edit"},
            )
        )
    pq.write_table(pa.Table.from_pylist(records), folder / "beemo.parquet")
    rows = list(beemo(tmp_path, Overlap()))
    assert [(r["source_id"], r["parent_id"], r["chosen"], r["rejected"]) for r in rows] == [
        ("4", "fresh", "editor fresh", "unedited draft")
    ]
