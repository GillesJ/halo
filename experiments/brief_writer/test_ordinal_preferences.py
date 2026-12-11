from ordinal_preferences import preferred_pair


def test_ordinal_pair_requires_quality_gap_and_locks_ties_to_publisher_order():
    def row(i, helpfulness, coherence=4, words=66):
        return i, {
            "helpfulness": helpfulness,
            "correctness": 4,
            "coherence": coherence,
            "response": (f"item{i} " * words),
        }

    top = row(2, 4)
    alternatives = [row(3, 1, words=300), row(4, 3), row(7, 1), row(6, 1)]
    assert preferred_pair([*alternatives, top])[1:3] == (2, 6)
    assert preferred_pair([row(0, 4, coherence=3), row(1, 1)]) is None
