from pathlib import Path

import pytest
import train_experiment
from preference_draws import eligible_draws, screened_pairs, viable


def test_supplement_reuses_eligible_ratings_in_the_original_order():
    rows = [{"id": uid, "human": "word " * 60} for uid in ("initial", "reserve")]
    drafts = [{"id": r["id"], "policy": "p", "status": "ok", "text": "draft " * 65} for r in rows]
    ratings = [
        {"id": r["id"], "human": {"score": 8}, "draft": {"score": score}}
        for r, score in zip(rows, [8, 9], strict=True)
    ]
    inputs = eligible_draws(rows, drafts, "p")
    assert [r["id"] for r in screened_pairs(inputs, ratings, "p")] == ["initial"]
    with pytest.raises(ValueError, match="order"):
        screened_pairs(inputs, ratings[::-1], "p")
    with pytest.raises(ValueError, match="stale"):
        eligible_draws(rows, drafts, "different")


def test_preference_ablation_starts_from_vanilla_with_identical_optimizer(monkeypatch):
    monkeypatch.setattr(
        train_experiment,
        "RECIPE",
        Path(__file__).resolve().parents[2] / "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml",
    )
    assert train_experiment.initial_model("full", "dpo") == train_experiment.ROOT / "full/sft/merged"
    assert train_experiment.initial_model("full", "dpo-base") == train_experiment.SNAPSHOT
    assert train_experiment.configuration(
        "dpo-base", False, "model", "pairs", "out"
    ) == train_experiment.configuration("dpo", False, "model", "pairs", "out")


def test_only_committed_halo_checkpoints_are_resumable(tmp_path):
    for step in (2, 4, 12):
        directory = tmp_path / f"checkpoint-{step}"
        directory.mkdir()
        (directory / ("trainer_state.json" if step != 4 else "unfinished")).touch()
    assert [p.name for p in train_experiment.checkpoints(tmp_path)] == ["checkpoint-2", "checkpoint-12"]


def test_recipe_and_alignment_filters(monkeypatch):
    recipe = Path(__file__).resolve().parents[2] / "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"
    monkeypatch.setattr(train_experiment, "RECIPE", recipe)
    conf = train_experiment.configuration("sft", False, "base", "examples", "checkpoints")
    assert conf.get("test_size") is None and conf["report_to"] == "none"
    assert conf["max_length"] == 3072 and conf["assistant_message_template"] == "<|message_model|>"
    reference = {"human": "word " * 100}
    assert viable(reference, {"status": "ok", "text": "other " * 100})
    for status, words in (("token_limit", 100), ("ok", 201), ("ok", 4)):
        assert not viable(reference, {"status": status, "text": "other " * words})
