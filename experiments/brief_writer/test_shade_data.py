from collections import Counter

from shade_data import classify, select_groups


def test_rounds_reproduce_disjoint_quota_assignments_and_preserve_failed_gate_counts():
    pool = [
        {
            "id": str(i),
            "group_id": str(i),
            "narrative": i < 80,
            "short_request": False,
            "genre": "creative" if i < 80 else "article",
            "requested_words": None,
        }
        for i in range(160)
    ]
    splits, failure = select_groups(pool)
    assert failure is None and (splits, failure) == select_groups(reversed(pool))
    assert Counter(row["id"] for rows in splits.values() for row in rows) == Counter(r["id"] for r in pool)
    assert all(len(rows) == 32 and sum(r["narrative"] for r in rows) == 16 for rows in splits.values())
    small, reason = select_groups(pool[:82])
    assert reason == "qualification_source_quota"
    assert len(small["qualification"]) == 18


def test_length_and_genre_are_extracted_from_the_request():
    assert classify("Write a 100–120 word news story", "creative") == (False, True, 100)
    assert classify("Write a story in 1,000 words", "creative") == (True, False, 1000)
    assert classify("Write a short goodbye note", "other") == (False, True, None)
