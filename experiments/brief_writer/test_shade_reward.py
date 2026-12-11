import collections
import math

import pytest
from shade_reward import (
    INVALID_REWARD,
    SHORT_FORM_REWARD,
    ScoringError,
    assign_reward,
    control_permutation,
    control_rewards,
    document_score,
    human_reward,
)

LONG = "word " * 150
BRIEF = {"short_request": False}


def reading(*windows):
    windows = [{"start": s, "end": e, "score": d} for s, e, d in windows]
    return {"status": "ok", "windows": windows, "score": document_score(windows)}


def test_reward_polarity_and_single_window_softmax():
    # One window recovers the release's human-class softmax: exp(h) / (exp(h) + exp(m)).
    human, machine = 0.3, 2.1
    expected = math.exp(human) / (math.exp(human) + math.exp(machine))
    assert human_reward(machine - human) == pytest.approx(expected, rel=1e-15)
    assert human_reward(-4.0) > 0.5 > human_reward(4.0)
    assert human_reward(0.0) == 0.5


def test_numerical_extremes_keep_small_rewards_and_stay_finite():
    # Rewards stay distinct far beyond GPTTrace's observed margins; float64 underflows only past about e^-745.
    assert human_reward(700.0) == pytest.approx(math.exp(-700.0), rel=1e-12)
    assert human_reward(800.0) == 0.0
    assert human_reward(-800.0) == 1.0
    assert human_reward(40.0) < human_reward(39.0)


def test_document_score_weights_newly_covered_tokens_including_the_tail():
    r = reading((0, 510, 2.0), (510, 1020, 4.0), (1020, 1417, -1.0))
    assert r["score"] == pytest.approx((510 * 2.0 + 510 * 4.0 + 397 * -1.0) / 1417)
    with pytest.raises(ScoringError):
        document_score([])
    with pytest.raises(ScoringError):
        document_score([{"start": 3, "end": 3, "score": 1.0}])


def test_outcome_precedence():
    ok = {"status": "ok", "text": LONG}
    assert assign_reward({"status": "token_limit", "text": LONG}, BRIEF)["reward"] == INVALID_REWARD
    assert assign_reward({"status": "empty", "text": ""}, {"short_request": True})["reason"] == "empty"
    short = assign_reward({"status": "ok", "text": "tiny"}, {"short_request": True})
    assert (short["kind"], short["reward"]) == ("short_form", SHORT_FORM_REWARD)
    # Short-form precedence: a long completed answer to a short brief still gets the constant.
    assert assign_reward(ok, {"short_request": True}, reading((0, 200, -9.0)))["reward"] == SHORT_FORM_REWARD
    few = assign_reward({"status": "ok", "text": "word " * 149}, BRIEF)
    assert (few["reward"], few["reason"]) == (INVALID_REWARD, "under_150_words")
    scored = assign_reward(ok, BRIEF, reading((0, 200, 1.5)))
    assert scored["kind"] == "detector" and scored["reward"] == pytest.approx(human_reward(1.5))
    assert all(math.isfinite(assign_reward(a, BRIEF)["reward"]) for a in ({"status": "parse_error", "text": ""},))


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {"status": "nonfinite", "windows": [], "score": None},
        {"status": "too_short", "windows": [], "score": None},
    ],
)
def test_missing_infrastructure_scores_never_become_labels(bad):
    with pytest.raises(ScoringError):
        assign_reward({"status": "ok", "text": LONG}, BRIEF, bad)


def test_stored_score_must_match_its_windows():
    r = reading((0, 300, 1.0))
    r["score"] = 1.5
    with pytest.raises(ScoringError):
        assign_reward({"status": "ok", "text": LONG}, BRIEF, r)


def test_control_permutation_is_deterministic_and_uniform():
    first = control_permutation(17, "group", 3, 4)
    assert first == control_permutation(17, "group", 3, 4)
    assert sorted(first) == [0, 1, 2, 3]
    counts = collections.Counter(tuple(control_permutation(17, f"g{i}", 0, 3)) for i in range(12000))
    assert len(counts) == 6
    assert all(abs(c - 2000) < 200 for c in counts.values())  # ~4.5 standard deviations
    assert control_permutation(17, "g", 0, 1) == [0] and control_permutation(17, "g", 0, 0) == []


def test_control_moves_only_detector_rewards_and_preserves_their_multiset():
    assigned = [
        {"kind": "detector", "reward": 0.1},
        {"kind": "invalid", "reward": INVALID_REWARD},
        {"kind": "detector", "reward": 0.7},
        {"kind": "detector", "reward": 0.4},
    ]
    seen = set()
    for update in range(40):
        rewards, sources = control_rewards(assigned, 17, "brief", update)
        assert rewards[1] == INVALID_REWARD
        assert sorted(rewards[i] for i in (0, 2, 3)) == [0.1, 0.4, 0.7]
        assert [assigned[s]["reward"] for s in sources] == [rewards[i] for i in (0, 2, 3)]
        seen.add(tuple(sources))
    assert len(seen) == 6  # every realized permutation, identities included, is reachable
