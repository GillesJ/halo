import pytest
from policy_data import label
from training_data import Overlap
from writer_release import REVISION


def test_paired_drafts_are_complete_distinct_and_ranked_by_the_locked_margin():
    a = "One " * 56
    b = "Two " * 60
    draw = {
        "writer_revision": REVISION,
        "answers": [{"seed": 17, "text": a, "status": "ok"}, {"seed": 29, "text": b, "status": "ok"}],
    }

    def score(text):
        return {"status": "ok", "score": 2.5 if text.startswith("One") else 1.5}

    seen = Overlap()
    result = label(draw, seen, score)
    assert result["eligible"] and result["chosen_seed"] == 29 and result["chosen"] == b.strip()
    assert label(draw, seen, score) is None
    draw["answers"][0]["status"] = "token_limit"
    assert label(draw, Overlap(), score) is None
    draw["answers"][1]["seed"] = 17
    with pytest.raises(ValueError, match="writer or seeds"):
        label(draw, Overlap(), score)
