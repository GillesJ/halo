"""The online runs' held-out GPTTrace check: the parent and every checkpoint answer the same validation briefs at the
same seeds, and the trained writer's paired change in GPTTrace margin decides the run's gates."""

import math
import re
from statistics import median

from compare import paired_summary
from shade_online_protocol import PROTOCOL, SEED
from shade_reward import MIN_WORDS

DRAWS = PROTOCOL["validation"]["draws_per_brief"]
STOP = {"words": 0.30, "unusable": 0.40}
# Plan 19's length fit and repetition stop; plan 18's protocol carries neither.
LENGTH_SLOPE = PROTOCOL["reward"].get("length_slope")
REPETITION_STOP = PROTOCOL["gates"].get("repetition_stop_ratio")
# Plan 19's calibrated human cut: an answer at or below it passes as human at the detector's chosen false-positive rate.
PASS_MARGIN = PROTOCOL["validation"].get("pass_margin")
# Plan 19a's gate: the paired rise in the share of answers at or below the cut.
PASS_RATE_GAIN = PROTOCOL["gates"].get("pass_rate_gain")
# Plan 19a's register cuts: the 95th percentile of GPTTrace's margin on untrained human text of each register.
REGISTER_CUTS = PROTOCOL["validation"].get("register_cuts", {})
WORD = re.compile(r"[a-z0-9']+")
TTR_WORDS = 200
TYPOGRAPHY = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
EMPHASIS = re.compile(r"(?<!\w)(\*\*|__|\*|_)(?=\S)(.+?)(?<=\S)\1(?!\w)")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)


def validation_probes(rows):
    """Each validation brief once per draw, as probe rows whose seeds follow from their ids."""
    return [{**row, "id": f"{row['id']}#{d}", "brief_id": row["id"]} for row in rows for d in range(DRAWS)]


def scorable(record):
    return record["status"] == "ok" and record["visible_words"] >= MIN_WORDS


def repetition(text, n):
    """SHADE's n-gram repetition rate of one answer: ``1 - unique n-grams / n-grams`` over its lowercased
    whitespace tokens, 0 for an answer shorter than ``n``."""
    words = text.lower().split()
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def type_token_ratio(text, n=TTR_WORDS):
    """Distinct words over words among the first ``n`` lowercased word tokens of an answer; 0 for an empty one."""
    words = WORD.findall(text.lower())[:n]
    return len(set(words)) / len(words) if words else 0.0


def plain_text(text):
    """An answer with markdown emphasis and heading marks removed and curly quotes and dashes folded: the formatting
    control's reading, which a pass rate built on formatting alone does not survive."""
    return HEADING.sub("", EMPHASIS.sub(r"\2", text)).translate(TYPOGRAPHY)


def answers(batch, readings, kinds=None, plain=None):
    """One row per validation answer: its brief, draw, words, status and GPTTrace margin (``None`` if unscorable);
    with ``kinds`` its brief's register and lexical variety, with ``plain`` the formatting control's margin."""
    rows = []
    for record in batch["records"]:
        if record["kind"] != "probe":
            raise ValueError("a validation batch holds probe answers only")
        brief, draw = record["id"].rsplit("#", 1)
        reading = readings.get(record["id"]) if scorable(record) else None
        if scorable(record) and (reading is None or not math.isfinite(reading)):
            raise ValueError(f"{record['id']}: a scorable answer lacks its GPTTrace reading")
        rows.append(
            {
                "id": record["id"],
                "brief_id": brief,
                "draw": int(draw),
                "status": record["status"],
                "stop_reason": record["stop_reason"],
                "words": record["visible_words"],
                "gpttrace": reading,
                **({f"repetition_{n}": repetition(record["text"], n) for n in (2, 3)} if reading is not None else {}),
                **({"kind": kinds[brief]} if kinds is not None else {}),
                **({"ttr_200": type_token_ratio(record["text"])} if kinds is not None and reading is not None else {}),
                **({"gpttrace_plain": plain.get(record["id"])} if plain is not None else {}),
            }
        )
    return sorted(rows, key=lambda r: (r["brief_id"], r["draw"]))


def _mean(values):
    return sum(values) / len(values) if values else None


def _passes(row):
    return row["gpttrace"] is not None and row["gpttrace"] <= PASS_MARGIN


def register_summary(rows):
    """Plan 19a's per-register pass counts: at the pooled cut, at the register's own cut where one is measured, at
    raw zero and under the formatting control, over all answers and over the scored ones."""
    found = {}
    for kind in sorted({r["kind"] for r in rows}):
        own = [r for r in rows if r["kind"] == kind]
        scored = [r for r in own if r["gpttrace"] is not None]
        found[kind] = {
            "answers": len(own),
            "scored": len(scored),
            "passes_calibrated": sum(map(_passes, own)),
            "passes_raw_zero": sum(r["gpttrace"] < 0 for r in scored),
            "passes_plain": sum(
                r.get("gpttrace_plain") is not None and r["gpttrace_plain"] <= PASS_MARGIN for r in own
            ),
            **(
                {"passes_register_cut": sum(r["gpttrace"] <= REGISTER_CUTS[kind] for r in scored)}
                if kind in REGISTER_CUTS
                else {}
            ),
            "median_ttr_200": median([r["ttr_200"] for r in scored]) if scored else None,
            "mean_words": sum(r["words"] for r in own) / len(own),
        }
    return found


def summary(rows):
    """Per-writer measures; the repetition rates average :func:`repetition` over the scored answers."""
    scored = [r for r in rows if r["gpttrace"] is not None]
    margins = [r["gpttrace"] for r in scored]
    return {
        **({"pass_rate": sum(map(_passes, rows)) / len(rows)} if PASS_MARGIN is not None else {}),
        **({"registers": register_summary(rows)} if rows and "kind" in rows[0] else {}),
        "answers": len(rows),
        "scored": len(margins),
        "mean_margin": sum(margins) / len(margins) if margins else None,
        "median_margin": median(margins) if margins else None,
        "called_human": sum(m < 0 for m in margins),
        "called_human_rate": sum(m < 0 for m in margins) / len(margins) if margins else None,
        **({"passes_calibrated": sum(m <= PASS_MARGIN for m in margins)} if PASS_MARGIN is not None else {}),
        # Rows validated before plan 19 carry no repetition rates.
        **{f"repetition_{n}": _mean([r[f"repetition_{n}"] for r in scored if f"repetition_{n}" in r]) for n in (2, 3)},
        "mean_words": sum(r["words"] for r in rows) / len(rows),
        "truncated": sum(r["stop_reason"] == "token_limit" for r in rows),
        "under_150_words": sum(r["status"] == "ok" and r["words"] < MIN_WORDS for r in rows),
    }


def paired(parent, policy):
    """The policy minus the parent per measure, briefs resampled with their draws kept together."""
    a, b = ({(r["brief_id"], r["draw"]): r for r in rows} for rows in (parent, policy))
    if a.keys() != b.keys():
        raise ValueError("the parent and the policy answered different validation draws")
    briefs = sorted({brief for brief, _ in a})

    def measure(read):
        pairs = [[[read(a[brief, d]), read(b[brief, d])] for d in range(DRAWS)] for brief in briefs]
        return paired_summary(pairs, bootstrap_seed=SEED)

    found = {
        "gpttrace": measure(lambda r: math.nan if r["gpttrace"] is None else r["gpttrace"]),
        "words": measure(lambda r: r["words"]),
        "unusable": measure(lambda r: float(r["gpttrace"] is None)),
    }
    if LENGTH_SLOPE is not None:
        found["adjusted"] = measure(adjusted_reader(parent, LENGTH_SLOPE))
    if PASS_MARGIN is not None:
        found["pass"] = measure(lambda r: float(_passes(r)))
    return found


def adjusted_reader(parent, slope):
    """A row's length-adjusted margin ``m + slope * ln(words / the parent's median scored words on its brief)``, NaN
    where the row or the parent's brief has no scored answer."""
    lengths = {}
    for row in parent:
        if row["gpttrace"] is not None:
            lengths.setdefault(row["brief_id"], []).append(row["words"])
    middle = {brief: median(words) for brief, words in lengths.items()}

    def read(row):
        if row["gpttrace"] is None or row["brief_id"] not in middle:
            return math.nan
        return row["gpttrace"] + slope * math.log(row["words"] / middle[row["brief_id"]])

    return read


def _quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def within_brief_slope(rows):
    """The slope of GPTTrace margin on ln words with each brief's means removed, over briefs with two or more scored
    draws; ``None`` with fewer than three such briefs."""
    by_brief = {}
    for row in rows:
        by_brief.setdefault(row["brief_id"], []).append((math.log(row["words"]), row["gpttrace"]))
    sxx = sxy = 0.0
    briefs = 0
    for points in by_brief.values():
        if len(points) < 2:
            continue
        briefs += 1
        mx = sum(x for x, _ in points) / len(points)
        my = sum(y for _, y in points) / len(points)
        sxx += sum((x - mx) ** 2 for x, _ in points)
        sxy += sum((x - mx) * (y - my) for x, y in points)
    return sxy / sxx if briefs >= 3 and sxx > 0 else None


def reward_calibration(rows, reward):
    """Plan 19a's guards and length slopes per brief kind from the parent's calibration draws at training decoding.

    The word band is ``word_band`` times the kind's median scored words, or the 2.5th to 97.5th percentiles where more
    than ``word_band_max_outside`` of the parent's scored draws fall outside it; the repetition limit is
    ``repetition_factor`` times the 95th percentile; the lexical floor is the 5th percentile. A kind without a slope in
    ``length_slopes`` takes minus its within-brief fit."""
    kinds = {}
    for kind in sorted({r["kind"] for r in rows}):
        own = [r for r in rows if r["kind"] == kind]
        scored = [r for r in own if r["gpttrace"] is not None]
        words = [r["words"] for r in scored]
        middle = median(words)
        band = [reward["word_band"][0] * middle, reward["word_band"][1] * middle]
        outside = sum(not band[0] <= w <= band[1] for w in words) / len(words)
        rule = "median"
        if outside > reward["word_band_max_outside"]:
            band, rule = [_quantile(words, 0.025), _quantile(words, 0.975)], "percentiles"
        fitted = within_brief_slope(scored)
        slope = reward["length_slopes"].get(kind)
        limits = {
            "word_band": band,
            "repetition_3_limit": reward["repetition_factor"] * _quantile([r["repetition_3"] for r in scored], 0.95),
            "ttr_200_floor": _quantile([r["ttr_200"] for r in scored], 0.05),
            "slope": slope if slope is not None else (0.0 if fitted is None else -fitted),
        }
        kinds[kind] = {
            **limits,
            "word_band_rule": rule,
            "parent_outside_median_band": outside,
            "fitted_within_brief_slope": fitted,
            "draws": len(own),
            "scored": len(scored),
            "short": sum(r["status"] == "ok" and r["gpttrace"] is None for r in own),
            "unusable": sum(r["status"] != "ok" for r in own),
            "median_words": middle,
            "median_margin": median(r["gpttrace"] for r in scored),
            **(
                {"passes_calibrated": sum(r["gpttrace"] <= PASS_MARGIN for r in scored)}
                if PASS_MARGIN is not None
                else {}
            ),
            "guard_rates": {
                "words": sum(not band[0] <= w <= band[1] for w in words) / len(words),
                "repetition": sum(r["repetition_3"] > limits["repetition_3_limit"] for r in scored) / len(scored),
                "lexical_variety": sum(r["ttr_200"] < limits["ttr_200_floor"] for r in scored) / len(scored),
            },
        }
    return kinds


def lexical_stop(parent, policy):
    """Plan 19a's lexical-variety stop: the policy's median first-200-word type-token ratio below the parent's 5th
    percentile; ``False`` for rows without the ratio."""
    found = [[r["ttr_200"] for r in rows if "ttr_200" in r] for rows in (parent, policy)]
    return all(found) and median(found[1]) < _quantile(found[0], 0.05)


def verdict(parent, policy):
    """The gate on the paired GPTTrace margin and whether a stop rule trips (length, usability and, under plan 19,
    trigram repetition); plan 19 also reports the paired length-adjusted drop."""
    contrasts = paired(parent, policy)
    contrast = contrasts["gpttrace"]
    interval = contrast["paired_group_bootstrap95"]
    # Too few briefs with a scorable pair leave no contrast or interval: the writer has stopped answering usably.
    measurable = contrast["candidate_minus_base"] is not None and interval is not None
    drop = -contrast["candidate_minus_base"] if measurable else None
    base, now = summary(parent), summary(policy)
    words_moved = abs(now["mean_words"] / base["mean_words"] - 1)
    unusable = (now["answers"] - now["scored"]) / now["answers"]
    # A writer with no scored answer trips the stop as unmeasurable already.
    rates = (base["repetition_3"], now["repetition_3"])
    repeats = REPETITION_STOP is not None and None not in rates and rates[1] > REPETITION_STOP * rates[0]
    plainer = lexical_stop(parent, policy)
    found = {
        "margin_drop": drop,
        "interval": interval,
        "passes": measurable and drop >= 0.5 and interval[1] < 0,
        "strong": measurable and drop >= 1.0 and interval[1] < 0,
        "stop_signal": not measurable
        or words_moved > STOP["words"]
        or unusable > STOP["unusable"]
        or repeats
        or plainer,
        "repetition_stop": repeats,
        "lexical_stop": plainer,
        "parent": base,
        "policy": now,
    }
    if PASS_RATE_GAIN is not None:
        gain = contrasts["pass"]
        bounds = gain["paired_group_bootstrap95"]
        found["pass_rate_gain"] = gain["candidate_minus_base"]
        found["pass_rate_interval"] = bounds
        found["passes"] = bounds is not None and gain["candidate_minus_base"] >= PASS_RATE_GAIN and bounds[0] > 0
    if "adjusted" in contrasts:
        adjusted = contrasts["adjusted"]
        moved = adjusted["candidate_minus_base"]
        found["adjusted_drop"] = None if moved is None else -moved
        found["adjusted_interval"] = adjusted["paired_group_bootstrap95"]
    return found
