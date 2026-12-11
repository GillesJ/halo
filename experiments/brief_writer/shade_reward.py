"""GPTTrace trajectory rewards and the matched shuffled-reward control of iteration 17."""

import hashlib
import json
import math

MIN_WORDS = 150
SHORT_FORM_REWARD = 0.5
INVALID_REWARD = -1.0


class ScoringError(RuntimeError):
    """A detector reading is missing or unusable; the saved text is rescored, never labelled."""


def document_score(windows):
    """Mean of window logit margins d_w weighted by newly covered content tokens n_w."""
    total = sum(w["end"] - w["start"] for w in windows)
    if not windows or total <= 0 or any(w["end"] <= w["start"] for w in windows):
        raise ScoringError("a document score needs windows that cover content tokens")
    value = math.fsum((w["end"] - w["start"]) * w["score"] for w in windows) / total
    if not math.isfinite(value):
        raise ScoringError("non-finite document score")
    return value


def human_reward(score):
    """sigmoid(-score) in float64, evaluated on the side that cannot overflow or round small rewards to zero."""
    if score >= 0:
        e = math.exp(-score)
        return e / (1.0 + e)
    return 1.0 / (1.0 + math.exp(score))


def visible_words(text):
    return len(text.split())


def assign_reward(answer, brief, reading=None):
    """Return {kind, reward, reason}; a completed eligible answer without a valid reading raises ScoringError."""
    if answer["status"] != "ok":
        return {"kind": "invalid", "reward": INVALID_REWARD, "reason": answer["status"]}
    if brief["short_request"]:
        return {"kind": "short_form", "reward": SHORT_FORM_REWARD, "reason": "short_request"}
    if visible_words(answer["text"]) < MIN_WORDS:
        return {"kind": "invalid", "reward": INVALID_REWARD, "reason": "under_150_words"}
    if reading is None or reading.get("status") != "ok":
        raise ScoringError(f"no usable detector reading: {None if reading is None else reading.get('status')}")
    score = document_score(reading["windows"])
    if not math.isclose(score, reading["score"], rel_tol=0, abs_tol=1e-9):
        raise ScoringError("stored document score disagrees with its windows")
    return {"kind": "detector", "reward": human_reward(score), "reason": "gpttrace", "score": score}


def _draws(seed, group_id, update):
    """Unbounded stream of 64-bit integers derived from the experiment seed, group and update."""
    counter = 0
    while True:
        block = json.dumps([seed, group_id, update, counter]).encode()
        yield int.from_bytes(hashlib.sha256(block).digest()[:8], "big")
        counter += 1


def control_permutation(seed, group_id, update, size):
    """Uniform Fisher-Yates permutation of range(size), exact by rejection sampling."""
    order = list(range(size))
    stream = _draws(seed, group_id, update)
    for i in range(size - 1, 0, -1):
        bound = i + 1
        limit = (1 << 64) - (1 << 64) % bound
        value = next(stream)
        while value >= limit:
            value = next(stream)
        j = value % bound
        order[i], order[j] = order[j], order[i]
    return order


def control_rewards(assigned, seed, group_id, update):
    """Arm A: permute detector rewards among the group's detector-scored answers; others keep their own.

    Returns (rewards, permutation) where permutation[k] is the source index of the k-th detector slot's reward.
    """
    slots = [i for i, a in enumerate(assigned) if a["kind"] == "detector"]
    permutation = control_permutation(seed, group_id, update, len(slots))
    rewards = [a["reward"] for a in assigned]
    for target, source in zip(slots, permutation, strict=True):
        rewards[target] = assigned[slots[source]]["reward"]
    return rewards, [slots[p] for p in permutation]
