import math
from collections import Counter

import pytest
import shade_online_eval
from shade_online_eval import (
    DRAWS,
    adjusted_reader,
    answers,
    lexical_stop,
    paired,
    plain_text,
    repetition,
    reward_calibration,
    summary,
    type_token_ratio,
    validation_probes,
    verdict,
)
from shade_online_protocol import BRIEFS_PER_GENERATION, PROTOCOL, STEPS_PER_GENERATION, generation_order
from shade_pool import balanced, length_pairs, screened
from training_data import Overlap


def _rows(margins, words=300, status="ok", stop="eos"):
    return [
        {
            "id": f"b{b}#{d}",
            "brief_id": f"b{b}",
            "draw": d,
            "status": status,
            "stop_reason": stop,
            "words": words,
            "gpttrace": margins[b][d],
        }
        for b in range(len(margins))
        for d in range(DRAWS)
    ]


PARENT = [[13.0 + 0.1 * d + 0.2 * b for d in range(DRAWS)] for b in range(12)]


def test_a_clear_margin_drop_passes_and_a_small_one_does_not(monkeypatch):
    monkeypatch.setattr(shade_online_eval, "PASS_RATE_GAIN", None)
    strong = verdict(_rows(PARENT), _rows([[m - 1.2 for m in brief] for brief in PARENT]))
    assert strong["passes"] and strong["strong"] and strong["margin_drop"] == pytest.approx(1.2)
    weak = verdict(_rows(PARENT), _rows([[m - 0.3 for m in brief] for brief in PARENT]))
    assert not weak["passes"] and weak["interval"][1] < 0
    worse = verdict(_rows(PARENT), _rows([[m + 1.0 for m in brief] for brief in PARENT]))
    assert not worse["passes"] and worse["margin_drop"] == pytest.approx(-1.0)


def test_the_stop_signal_watches_length_and_unusable_answers():
    shorter = verdict(_rows(PARENT), _rows(PARENT, words=150))
    assert shorter["stop_signal"]
    unusable = [[None if d < 2 else m for d, m in enumerate(brief)] for brief in PARENT]
    assert verdict(_rows(PARENT), _rows(unusable))["stop_signal"]
    assert not verdict(_rows(PARENT), _rows(PARENT, words=320))["stop_signal"]


def test_a_writer_with_no_scorable_answers_fails_and_signals_a_stop():
    found = verdict(_rows(PARENT), _rows([[None] * DRAWS for _ in PARENT]))
    assert found["stop_signal"] and not found["passes"] and found["margin_drop"] is None


def test_paired_refuses_different_draws():
    with pytest.raises(ValueError, match="different validation draws"):
        paired(_rows(PARENT), _rows(PARENT[:-1]))


def test_answers_require_a_reading_for_every_scorable_answer():
    probes = validation_probes([{"id": "b0", "prompt": "p"}])
    assert [p["id"] for p in probes] == [f"b0#{d}" for d in range(DRAWS)]
    records = [
        {"kind": "probe", "id": p["id"], "status": "ok", "stop_reason": "eos", "visible_words": 200, "text": "a b"}
        for p in probes
    ]
    readings = {p["id"]: 12.0 for p in probes}
    assert [r["gpttrace"] for r in answers({"records": records}, readings)] == [12.0] * DRAWS
    del readings[probes[0]["id"]]
    with pytest.raises(ValueError, match="lacks its GPTTrace reading"):
        answers({"records": records}, readings)


def test_length_pairs_join_only_equal_prompt_lengths_in_arrival_order():
    rows = [{"id": i, "prompt_tokens": n} for i, n in enumerate([30, 31, 30, 32, 31, 32, 30])]
    pairs = length_pairs(rows, 3)
    assert [(a["id"], b["id"]) for a, b in pairs] == [(0, 2), (1, 4), (3, 5)]
    with pytest.raises(ValueError, match="equal-length pairs"):
        length_pairs(rows, 4)


def test_balanced_takes_an_equal_share_of_each_domain():
    rows = [{"id": i, "domain": d} for i, d in enumerate("aabbbabcccdd")]
    picked = balanced(rows, 8, key=lambda r: r["domain"])
    assert Counter(r["domain"] for r in picked) == {"a": 2, "b": 2, "c": 2, "d": 2}
    assert [r["id"] for r in picked] == sorted(r["id"] for r in picked)


def test_screened_drops_protected_and_repeated_briefs():
    index = Overlap()
    index.check("write the story of a lighthouse keeper who finds a door under the sea", insert=True)
    rows = [
        {"dataset": "raid", "prompt": "Write the story of a lighthouse keeper who finds a door under the sea."},
        {"dataset": "raid", "prompt": "Write a news article about a harbour strike in a northern port town."},
        {"dataset": "raid", "prompt": "Write a news article about a harbour strike in a northern port town!"},
    ]
    excluded = Counter()
    kept = list(screened(rows, index, excluded))
    assert [r["prompt"] for r in kept] == [rows[1]["prompt"]] and excluded == {"raid": 2}


def test_generation_order_groups_equal_prompt_lengths_in_arrival_order():
    lengths = [30, 31, 30, 32, 30, 31, 30, 31, 32]
    rows = [{"id": i, "prompt_tokens": n} for i, n in enumerate(lengths)]
    assert [r["id"] for r in generation_order(rows, 3)] == [0, 2, 4, 1, 5, 7]
    assert [r["id"] for r in generation_order(rows, 2)] == [0, 2, 1, 5, 4, 6, 3, 8]


@pytest.mark.skipif(PROTOCOL["iteration"] == "19a", reason="plan 19a takes one brief per optimizer step")
def test_the_protocol_feeds_sixteen_optimizer_steps_from_eight_briefs():
    assert (BRIEFS_PER_GENERATION, STEPS_PER_GENERATION) == (8, 16)


@pytest.mark.skipif(PROTOCOL["iteration"] != "19a", reason="plan 19a's batching")
def test_plan_19a_feeds_one_optimizer_step_per_brief():
    assert (BRIEFS_PER_GENERATION, STEPS_PER_GENERATION) == (8, 8)


SLOPE = 2.46


def test_repetition_counts_repeated_ngrams_of_lowercased_words():
    assert repetition("the cat sat on the mat", 2) == 0.0
    assert repetition("The cat the cat the cat", 2) == pytest.approx(1 - 2 / 5)
    assert repetition("a b a b a b", 3) == pytest.approx(1 - 2 / 4)
    assert repetition("two words", 3) == 0.0


def test_answers_carry_repetition_and_the_summary_the_called_human_rate():
    records = [
        {"kind": "probe", "id": f"b0#{d}", "status": "ok", "stop_reason": "eos", "visible_words": 200, "text": text}
        for d, text in enumerate(["a b c d e f", "a b a b a b", "x y z x y z", "short"])
    ]
    rows = answers({"records": records}, {"b0#0": -1.0, "b0#1": 3.0, "b0#2": -0.5, "b0#3": 2.0})
    found = summary(rows)
    assert found["called_human"] == 2 and found["called_human_rate"] == 0.5
    assert found["repetition_3"] == pytest.approx((0 + 0.5 + 0.25 + 0) / 4)


def test_the_length_adjusted_drop_takes_out_a_pure_length_effect(monkeypatch):
    monkeypatch.setattr(shade_online_eval, "LENGTH_SLOPE", SLOPE)
    parent = _rows(PARENT, words=300)
    longer = [[m - SLOPE * math.log(450 / 300) for m in brief] for brief in PARENT]
    found = verdict(parent, _rows(longer, words=450))
    assert found["margin_drop"] == pytest.approx(SLOPE * math.log(1.5))
    assert found["adjusted_drop"] == pytest.approx(0.0, abs=1e-9)
    read = adjusted_reader(parent, SLOPE)
    assert read({"brief_id": "b0", "words": 600, "gpttrace": 1.0}) == pytest.approx(1.0 + SLOPE * math.log(2))
    assert math.isnan(read({"brief_id": "b0", "words": 600, "gpttrace": None}))


def test_trigram_repetition_past_the_ratio_signals_a_stop(monkeypatch):
    monkeypatch.setattr(shade_online_eval, "REPETITION_STOP", 2.0)
    parent = [{**r, "repetition_2": 0.1, "repetition_3": 0.05} for r in _rows(PARENT)]
    calm = [{**r, "repetition_3": 0.09} for r in parent]
    looping = [{**r, "repetition_3": 0.11} for r in parent]
    assert not verdict(parent, calm)["stop_signal"]
    assert verdict(parent, looping)["stop_signal"] and verdict(parent, looping)["repetition_stop"]


def test_the_summary_counts_answers_under_the_calibrated_cut(monkeypatch):
    monkeypatch.setattr(shade_online_eval, "PASS_MARGIN", 9.28)
    margins = [[9.0, 9.28, 9.3, 12.0] for _ in range(2)]
    assert summary(_rows(margins))["passes_calibrated"] == 4
    monkeypatch.setattr(shade_online_eval, "PASS_MARGIN", None)
    assert "passes_calibrated" not in summary(_rows(margins))


def test_type_token_ratio_reads_the_first_two_hundred_lowercased_words():
    assert type_token_ratio("The cat, the CAT.") == pytest.approx(2 / 4)
    assert type_token_ratio(" ".join(f"w{i}" for i in range(200)) + " w0" * 300) == 1.0
    assert type_token_ratio("") == 0.0


def test_plain_text_strips_emphasis_and_headings_and_folds_typography():
    text = "## Title\n**Bold** and *italic* and __under__ — “quoted” it’s 2*3*4"
    assert plain_text(text) == 'Title\nBold and italic and under - "quoted" it\'s 2*3*4'


def _calibration_rows(kind, words, margins, rep=0.01, ttr=0.6):
    return [
        {
            "brief_id": f"{kind}{b}",
            "kind": kind,
            "status": "ok",
            "words": w,
            "gpttrace": m,
            "repetition_3": rep,
            "ttr_200": ttr,
        }
        for b, (ws, ms) in enumerate(zip(words, margins, strict=True))
        for w, m in zip(ws, ms, strict=True)
    ]


REWARD_19A = {
    "word_band": [0.6, 1.6],
    "word_band_max_outside": 0.15,
    "repetition_factor": 2.0,
    "length_slopes": {"story": 0.84},
}


def test_calibration_fits_the_copy_slope_within_briefs_and_keeps_fixed_slopes():
    lengths = [[300, 330, 360, 400]] * 4
    # Within each brief the margin rises 1.5 per e-fold of words; the briefs' own levels differ by 5.
    margins = [[10 + 5 * b + 1.5 * math.log(w) for w in ws] for b, ws in enumerate(lengths)]
    rows = _calibration_rows("copy", lengths, margins) + _calibration_rows("story", lengths, margins)
    found = reward_calibration(rows, REWARD_19A)
    assert found["copy"]["fitted_within_brief_slope"] == pytest.approx(1.5)
    assert found["copy"]["slope"] == pytest.approx(-1.5)
    assert found["story"]["slope"] == 0.84
    assert (
        found["copy"]["word_band"] == pytest.approx([0.6 * 345, 1.6 * 345])
        and found["copy"]["word_band_rule"] == "median"
    )


def test_calibration_widens_a_band_that_refuses_too_many_parent_draws():
    lengths = [[100 + 60 * i for i in range(20)]] * 3
    rows = _calibration_rows("copy", lengths, [[10.0] * 20] * 3)
    found = reward_calibration(rows, REWARD_19A)["copy"]
    assert found["parent_outside_median_band"] > 0.15 and found["word_band_rule"] == "percentiles"
    assert found["word_band"][0] <= 160 and found["word_band"][1] >= 1180


def test_the_gate_reads_the_paired_rise_in_the_pass_rate(monkeypatch):
    monkeypatch.setattr(shade_online_eval, "PASS_MARGIN", 9.28)
    monkeypatch.setattr(shade_online_eval, "PASS_RATE_GAIN", 0.2)
    parent = _rows([[12.0, 12.0, 12.0, 9.0] for _ in range(12)])
    rising = _rows([[8.0, 12.0, 9.0, 9.0] for _ in range(12)])
    flat = _rows([[9.5, 12.0, 12.0, 9.0] for _ in range(12)])
    found = verdict(parent, rising)
    assert found["passes"] and found["pass_rate_gain"] == pytest.approx(0.5) and found["pass_rate_interval"][0] > 0
    assert not verdict(parent, flat)["passes"]


def test_a_plainer_vocabulary_than_the_parents_fifth_percentile_signals_a_stop():
    parent = [{**r, "ttr_200": 0.50 + 0.005 * i} for i, r in enumerate(_rows(PARENT))]
    assert not lexical_stop(parent, [{**r, "ttr_200": 0.52} for r in parent])
    assert lexical_stop(parent, [{**r, "ttr_200": 0.49} for r in parent])
    assert verdict(parent, [{**r, "ttr_200": 0.49} for r in parent])["stop_signal"]
