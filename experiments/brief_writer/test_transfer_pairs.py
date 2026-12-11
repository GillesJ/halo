from transfer_pairs import choose


def test_ranked_and_random_use_same_length_quotas_and_distinct_reproducible_groups():
    rows = []
    for i in range(32):
        length = 20 + 10 * (i // 8)
        rows.append(
            {"id": str(i), "group_id": str(i), "chosen": "x " * length, "rejected": "y " * length, "mage_gap": i}
        )
    arms = choose(rows, 16)
    assert choose(list(reversed(rows)), 16) == arms
    for sample in arms.values():
        assert sorted(len(r["chosen"].split()) for r in sample) == [v for v in (20, 30, 40, 50) for _ in range(4)]
        assert len({r["id"] for r in sample}) == 16
    assert {r["mage_gap"] for r in arms["ranked"]} == {i for i in range(32) if i % 8 >= 4}
