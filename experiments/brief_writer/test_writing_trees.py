from writing_trees import compare_siblings


def test_siblings_require_independent_ratings_rank_gap_and_paired_length():
    def answer(rank, score, votes, words):
        return {
            "rank": rank,
            "message_id": str(rank),
            "text": ("word " * words).strip(),
            "labels": {"name": ["quality"], "value": [score], "count": [votes]},
        }

    top = answer(0, 0.9, 3, 60)
    alternatives = [answer(1, 0.1, 3, 62), answer(2, 0.5, 1, 65), answer(3, 0.4, 3, 150)]
    prompt = "Write a bedtime story about two dogs."
    assert compare_siblings(prompt, [top, *alternatives]) is None
    valid = answer(4, 0.5, 3, 70)
    assert compare_siblings(prompt, [valid, top, *alternatives]) == ("creative", top, valid)
