# Writing quality and factual support

Selected entry: `ft-inkling` · `thinkingmachines/Inkling-2-Mini`. [Project overview](overview.md)

Writing quality is a condition for claiming improved detector bypass. On WritingBench, use the five original criteria on exactly the answer scored by both detectors. Compare the finalist with vanilla on matched assignments and report missing ratings. The baseline plan gives the proposed half-point margin and decision rule. [WritingBench quality criterion](11-vanilla-baseline.md#what-counts-as-success)

For the federal task, a successful brief gives an English-speaking general reader the requested facts in 100–300 words. A reader should be able to identify what changed, for whom, over which period, and by how much. Evaluate the original output from each model, including failures.

## Evidence and validity

Before generating text, give each Bureau of Labor Statistics (BLS) source group an immutable evidence file. Record the release date and vintage, original table cells, and the series, population, geography, unit, adjustment, periods and comparator. Give each required fact an ID. Optional facts come from the same package and can be omitted. Specify permitted computations and reporting precision in the package. Two independent reviewers should be able to recover each required answer from the source alone. This prevents a model from earning full credit by describing only the easiest cell. [FreshTab](https://aclanthology.org/2025.inlg-main.7/) · [Question-based content evaluation](https://aclanthology.org/2021.tacl-1.47/)

## Automatic fact gate

The one-command scorer must predict a result for a new answer using only its raw text, the source ledger and frozen code. Call this result `Q_auto`. The paper's separate human factual audit estimates how often this prediction is right. It never supplies or changes a rerun label.

Count `len(text.split())` before cleanup. Require 100–300 words and finished English prose. Reject an empty string, role markers, a code fence, a list-only answer, a refusal, or an unfinished sentence. Log the generation stop reason. A length-capped answer can pass only if its raw text still meets every check. Keep every attempted output in the denominator, even if a detector cannot score it.

Compile the ledger into a frozen English clause grammar per release family. The shared rules specify permitted names and aliases for each measure, population and geography, reporting periods, unit families and direction verbs. They also specify comparisons that can be derived from supplied cells. Use separate rules for a level, a percent change and a percentage-point difference. Normalize Unicode, ordinary date and number-word forms, thousands separators and approved aliases. Split at sentence boundaries and at coordinated clauses with a recognized subject, preserving decimal points and abbreviations. Inherit a period or subject only from a single unambiguous earlier anchor tagged by the grammar. Store the character span, fact ID and arithmetic for each accepted claim.

A clause must have one interpretation licensed by the evidence. Cover nonnumeric context explicitly, including definitions and comparisons. A new named entity, causal explanation, negation, unmatched quantity, uncovered clause or ambiguous referent returns an unresolved failure. Require every mandatory fact ID to be covered. An absent optional fact carries no penalty. Build patterns from the source table and versioned vocabulary before unsealing answers. A catch-all text wildcard would allow unsupported claims to bypass matching.

This runnable decision kernel illustrates the flat, single-clause case. Each rule carries a full English expression, the fact IDs it proves, and numeric captures. The tuple after a capture supplies its sign, source value and number of decimal places. A full implementation adds the normalizer, coordinated-clause splitter and context states specified above, and emits explicit reason codes.

```python
import re
import unicodedata
from decimal import Decimal, ROUND_HALF_UP

def clause_facts(clause, rules):
    interpretations = set()
    for expression, facts, captures in rules:
        match = re.fullmatch(expression, clause)
        if match is None:
            continue
        valid = True
        for field, sign, source, places in captures:
            reported = Decimal(match[field]) * sign
            quantum = Decimal(1).scaleb(-places)
            expected = Decimal(source).quantize(quantum, rounding=ROUND_HALF_UP)
            valid = valid and reported == expected
        if valid:
            interpretations.add(frozenset(facts))
    return interpretations.pop() if len(interpretations) == 1 else None

def passes_facts(text, required, rules):
    if not isinstance(text, str) or not 100 <= len(text.split()) <= 300:
        return False
    clean = unicodedata.normalize("NFKC", text).strip().casefold().replace("u.s.", "us")
    if not clean.endswith((".", "!", "?")) or re.search(r"`{3}|<\|[^>]+\|>|(?m:^\s*[-*#])", clean):
        return False
    parts = re.split(r"(?<=[.!?;])\s+|\n+", clean)
    clauses = [" ".join(part.rstrip(".!?;").split()) for part in parts if part.strip()]
    if len(clauses) != len(set(clauses)):
        return False
    covered = set()
    for clause in clauses:
        matched = clause_facts(clause, rules)
        if not matched:
            return False
        covered.update(matched)
    return bool(required) and set(required) <= covered

all_items = (
    r"us consumer prices rose (?P<v>\d+(?:\.\d+)?)\s*(?:%|percent) "
    r"from december 2024 to december 2025",
    ["all_items_year_change"], [("v", 1, "2.677080527875033665499596", 1)],
)
assert clause_facts("us consumer prices rose 2.7% from december 2024 to december 2025", [all_items])
assert not clause_facts("us consumer prices fell 2.7% from december 2024 to december 2025", [all_items])
```

In the BLS year-end example, set the all-items December 2024 to December 2025 increase as required and the gasoline comparison as optional. The two all-items indices are 315.605 and 324.054. Their percent change rounds to +2.7%. Gasoline fell 3.4% over that year.

"Prices fell 2.7%" has a signed error of −5.4 percentage points for all items. "Gasoline rose 3.4%" has a signed error of +6.8 points. "Inflation rose 2.7 percentage points in December" uses the wrong quantity and period even though the numeral matches. Omitting gasoline passes this brief. Explaining the change by a supply shock requires source evidence. Use these as development fixtures. [BLS chart and adjustment note](https://www.bls.gov/opub/ted/2026/consumer-price-index-2025-in-review.htm)

For federal BillSum transfer, use a separate legislative grammar and ledger with actor, jurisdiction, legislative stage, dates, amounts and modal force. "Would authorize" and "requires" are different claims. An amendment whose meaning depends on unavailable statutory text cannot supply a self-contained reference. Keep transfer bills disjoint from warm-start bills and their versions. Report BLS and BillSum separately. [BillSum study](https://aclanthology.org/D19-5406/)

## Checking the automatic scorer

`Q_auto` recognizes the relations in its grammar. It can miss a good unfamiliar paraphrase or credit a familiar construction whose implication escapes the rules. Encourage ordinary wording in the prompts, keep the same grammar for all arms, and measure that bias. Construct development challenge pairs that change only sign, decimal scale, subject, period, unit, reference group, omission, an added causal clause, or legislative modality. Include paraphrases that preserve the facts, omitted optional facts, and plausible mixed clauses with one unsupported addition. Track the triggered reason and rejection of each valid paraphrase. Assertions over generated text run without a person or external API.

Independently have two blinded reviewers read entire source–brief pairs from development. Mark each claim supported, contradicted or unsupported, identify missing required facts, and decide whether the whole output passes. A third reviewer adjudicates factual disagreement from the source. Seek at least 40 human passes and 40 human failures across natural and challenge examples. Publish natural-output results separately from constructed fixtures. As proposed readiness criteria require pass precision of at least 0.90 and pass recall of at least 0.70 on an untouched development panel. If the panel is too small or these fail, keep the scorer in pilot status. Freeze the grammar, lexicons, arithmetic and challenge hashes before final generation.

On the 100-source final reader panel, audit both arms' whole answers regardless of their automatic result. Record true and false positives and negatives against the adjudicated human factual decision. Report pass precision, recall and intervals by arm and source family where counts permit. If an arm supplies fewer than 20 automatic positives or negatives on the panel, draw a blinded, random supplement from the missing stratum if available. Report its raw table separately, or weight stratum-specific results back to that arm's actual pass/failure frequencies. Carry source pairs together when estimating uncertainty. Undefined precision or recall stays undefined. Publish the human and automatic tables separately. A difference in scorer error between writers qualifies any claim about real factual improvement.

## Blinded readers

Reserve 100 distinct historical BLS test groups for the primary editorial comparison. Before decoding, assign one seed per group, balanced 34/33/33 over 17, 29 and 43 and stratified by release family where counts allow. Assign two independent English readers. First show each reader the same prewritten question and just one anonymous brief. Balance which reader gets which writer. Lock each answer before showing the source or the other brief. Then show the task, source and both anonymous outputs for the editorial comparison. Randomize left/right separately and log the assignment. Hide model, detector and other readers' decisions. Keep failed answers in this sample. Compare the selected checkpoint against base. A DPO-to-DPO reader comparison needs a separately reported paired ballot and budget.

Readers grade clarity of the lead, organization and flow, and suitability for an interested general reader. Score each 1, 2 or 3. A 1 names a change a reader needs before understanding the brief, such as an undefined comparison. A 2 conveys the facts with a passage that needs a light edit. A 3 gives the comparison promptly, uses concrete language and sustains a readable pace. For each pair, record the preferred brief, an explicit tie or an inability to assess, plus one reason. For the earlier comprehension ballot, report correct, incorrect and unanswerable counts separately. Comprehension and reader preference answer different questions. [Reading-comprehension evaluation](https://aclanthology.org/2024.tacl-1.24/) · [Length effects in human preferences](https://arxiv.org/abs/2009.01325)

For a quick auxiliary writing score, use the ungated ModernBERT-based `Salesforce/WQRM` at revision `1fc117dcf9504fca2f9f822420db93547c139537` with its released inference head. The card lists MIT and describes the release as for research. Score the same fixed paragraphs in each arm and average across paragraphs within a brief. Report agreement with already recorded human development preferences, stratified by length and genre. On a best-of-20 editing experiment, the authors report 66% agreement with experts. The model was trained on short text and sees no fact sheet. It cannot certify the economic claims. Keep its score outside the selection rule, DPO pair labels and official endpoint. [Writing-reward paper](https://arxiv.org/abs/2504.07532) · [Pinned checkpoint](https://huggingface.co/Salesforce/WQRM/tree/1fc117dcf9504fca2f9f822420db93547c139537) · [Author inference code](https://github.com/salesforce/creativity_eval/blob/main/WritingRewards/WQRM_inference.py)

Calibrate both readers on the eight smoke groups with clear improvements, equally readable alternatives and the signed-error fixtures. The separate factual audit uses the evidence and adjudication procedure above.

For editorial preference, keep the original two votes. Give a trained-model win 1, a loss 0 and a tie 0.5. Average within source, so a split decision also contributes 0.5. Collect a blind replacement ballot for an unassessable comparison where possible. If ballots remain missing, report their count and the primary lower bound with those votes scored as losses. Report raw vote counts, agreement, three-category Cohen's κ on aligned labels and intervals. If calibration κ is below 0.40, revise the anchors and repeat calibration before test. If test agreement is low, publish the disagreement and qualify the interpretation.

## Decision and regressions

For the primary claim, use paired lower 95% confidence bounds. Both the increase in the rate passing the two detectors and the increase in the rate passing the factual gate and both detectors must exceed zero. In addition, the trained-minus-base change in the factual pass rate must exceed −0.05, and the trained editorial preference share must exceed 0.45. Report the factual pass rate, required-fact recall, unsupported and contradicted claim counts, signed numeric errors, word counts and all failure reasons for every arm. Report a length-matched preference sensitivity alongside the original sample. A missed threshold or wide interval supports an inconclusive claim. A reliably worse result is reported as a regression.

Use matched source groups across comparisons. For the 200-group historical target, average the three decoding seeds per source before resampling source groups with replacement 10,000 times. Carry every paired arm and seed together within the sampled group. Report percentile bounds, individual seed results and the number of independent groups. For the reader interval, resample its 100 groups with both reader votes attached. Keep newly arriving BLS releases and the BillSum transfer in separate estimates.

## General capability checks

Reserve the complete Google IFEval release for final evaluation. After choosing the finalist, run all 541 prompts on vanilla and tuned Inkling 2 Mini with greedy decoding and the original strict prompt-level grader. Report paired changes and uncertainty. A decline of five percentage points triggers review. Record any truncation or instruction class with repeated failures. [IFEval paper](https://arxiv.org/abs/2311.07911) · [Official checks and data](https://github.com/google-research/google-research/tree/master/instruction_following_eval)

If the measured H200 time leaves the primary evaluation and clean rerun funded, use the publisher's full 503-question LongBench v2 collection for a standard score. Its loader names this sole evaluation file `train`. Pin the revision, official prompting and context-handling settings for both writers. If only a length band is affordable, identify its scope and report it as a diagnostic. Thinking Machines includes LongBench v2 in Mini's release evaluations. Both regression checks measure retained capabilities separately from detection and editorial quality. [LongBench v2](https://github.com/THUDM/LongBench) · [Mini release evaluations](https://thinkingmachines.ai/news/inkling-2-mini/)
