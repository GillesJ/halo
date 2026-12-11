import json

import pytest
import transfer_inventory as inventory


def test_restricted_validation_pairs_and_parent_leakage(tmp_path, monkeypatch):
    folder = tmp_path / "paper/published"
    pool = folder / "pool"
    pool.mkdir(parents=True)
    (folder / "coverage.json").write_text(json.dumps({"beemo/train": 1, "beemo/validation": 2}))
    groups = [f"group-{i}" for i in range(500)]
    training = next(g for g in groups if not inventory.reserved_group(g))
    validation = [g for g in groups if inventory.reserved_group(g)][:2]
    rows = [
        {"id": g, "group_id": g, "parent_id": g, "generator": generator}
        for g, generator in zip(
            [training, *validation],
            ["mistralai/Mistral-7B-Instruct-v0.1", "meta-llama/Llama-2-7b-chat-hf", "allenai/tulu-2-13b"],
            strict=True,
        )
    ]
    monkeypatch.setattr(inventory, "fetch", lambda raw: None)
    monkeypatch.setattr(inventory, "beemo", lambda raw, protected: rows)
    (pool / "beemo-train.jsonl").write_text(json.dumps(rows[0]) + "\n")
    path = pool / "beemo-validation.jsonl"
    path.write_text("\n".join(map(json.dumps, rows[1:])))
    result = inventory.audit(tmp_path)
    assert result["validation_upper_bound_after_direct_llama2_exclusion"] == 1
    assert result["validation_upper_bound_after_llama2_and_tulu2_exclusion"] == 0
    rows[1]["parent_id"] = training
    path.write_text("\n".join(map(json.dumps, rows[1:])))
    with pytest.raises(ValueError, match="group split"):
        inventory.audit(tmp_path)
