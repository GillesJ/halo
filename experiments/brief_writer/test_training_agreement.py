from unittest.mock import Mock

from training_agreement import agreement


def test_strict_editorial_winner_can_be_either_author_and_needs_full_detector_margin():
    rating = {"human": {"score": 8}, "draft": {"score": 8}}
    scorer = Mock()
    assert agreement(rating, "human text", "draft", scorer) is None
    scorer.assert_not_called()
    rating["draft"]["score"] = 9

    def read(x):
        return {"status": "ok", "score": x}

    for a, b, expected in [
        (read(2), read(1), True),
        (read(1), read(1.5), False),
        (read(2), {"status": "overflow"}, False),
    ]:
        scorer.side_effect = [a, b]
        result = agreement(rating, "human text", "draft", scorer)
        assert result["preferred"] == "draft" and result["eligible"] is expected
    rating["draft"]["score"] = 7
    scorer.side_effect = [read(0), read(1)]
    assert agreement(rating, "human text", "draft", scorer)["eligible"]
