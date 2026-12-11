from training_report import passes_development_gate


def test_fewer_finished_stories_disqualifies_a_better_score_on_surviving_answers():
    overall = {
        "mage_flag": {"paired_observed": 160, "candidate_minus_base": -0.10},
        "completion": {"candidate_minus_base": 0.01},
    }
    stories = {
        "quality": {"paired_observed": 15, "candidate_minus_base": 0.4},
        "completion": {"candidate_minus_base": -25 / 52},
    }
    assert not passes_development_gate(overall, stories)
    stories["completion"]["candidate_minus_base"] = 0
    assert passes_development_gate(overall, stories)
    stories["quality"] = {"paired_observed": 0, "candidate_minus_base": None}
    assert not passes_development_gate(overall, stories)
