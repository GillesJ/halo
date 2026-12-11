from human_preferences import helpsteer2_pair, human_pair


def test_helpsteer2_validation_excluded_before_accessing_text():
    assert helpsteer2_pair({"split": "val"}, 42) is None


def test_helpsteer_signed_votes_and_prompt_source():
    a, b = "one " * 100, "two " * 90
    row = {
        "domain": "general",
        "language": "english",
        "context": [{"role": "user", "content": "Could you write a short story about a lighthouse?"}],
        "response1": a,
        "response2": b,
        "overall_preference": -2,
        "individual_preference": [{"score": -2}, {"score": -1}],
    }
    pair = human_pair(row, 95)
    assert pair["chosen"] == a.strip() and pair["source_id"] == 95 and pair["genre"] == "creative"
    row.update(overall_preference=2)
    assert human_pair(row, 95) is None
    row["individual_preference"] = [{"score": 1}, {"score": 2}]
    assert human_pair(row, 95)["chosen"] == b.strip()
