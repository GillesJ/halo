# Bypassing open AI-text detectors while preserving writing quality

Fine-tune `thinkingmachines/Inkling-2-Mini` in the `ft-inkling` track so that more of its original writing passes held-out AI-text detectors than vanilla Mini's, while preserving content-writing quality. Generate one answer per WritingBench assignment and seed. Score that same saved text for detection and for the assignment's five writing criteria. A higher writing score alone cannot establish that the project worked. [Direct-generation evidence](https://aclanthology.org/2025.findings-acl.156/)

The first general-writing training run uses the frozen human-reference corpus and private Modal workflow in the [experiment plan](12-general-writing-experiment.md).

The published-preference experiments produced the step-875 Pedrotti writer. Subsequent DPO pilots reached 153 and 150 joint detector passes on 216 development briefs, against 144 for step 875. Neither met the promotion rule. The current plan trains step 875 on real narrative and general writing briefs. It tests a SHADE-style policy with a story rubric and a staged GPTTrace v8s reward against writing alone, with an equal-budget fixed-weight comparison if funded. A frozen StealthRL humanizer challenges the detector before training. [Current SHADE-style training plan](16-inkling-shade-writing-grpo.md) · [Transfer pilot results](15-inkling-detector-transfer.md#development-decision) · [Published-preference experiment](14-published-preferences.md)

## Fastest useful result

Run the [standard writing baseline](11a-writing-eval-v3.md) first. Start with eight official Tell Me a Story validation prompts. Use the same saved answers for rubric grades and detector flags on the 216 development prompts. Reserve all 555 English WritingBench prompts for the final paired comparison. Begin the separate Bureau of Labor Statistics (BLS) task with eight checked fact sheets and a numeric-error fixture. Train a small supervised adapter on 128 qualifying federal BillSum examples while the historical BLS references are reviewed. Compare the original model and adapter on the same 32 reserved development sheets. Record the facts each brief got right, its MAGE score, blinded reader judgments and elapsed GPU time. A scored smoke batch in 30 minutes and a paired table within two hours are planning targets for a warm H200 after data preparation.

Continue supervised training on older BLS briefs. If enough preference pairs qualify, train two adapters from the same merged supervised checkpoint. Both see the same writing samples, human judgments and training budget. Only one uses MAGE to break editorial ties. This comparison can isolate what detector-aware tuning adds. Select a single contest candidate on development data, then open the locked DeBERTa-ConPara and original Falcon Binoculars results. [First benchmark](01-protocol-and-first-result.md) · [Fine-tuning and ablations](05-finetune.md)

## How to interpret a result

On the 555 English WritingBench assignments, report how many complete answers ConPara flags and how many Binoculars flags, with each denominator. The headline is the change in the share of **all assigned** answers that both detectors score in full and leave unflagged. Compare the finalist with vanilla at seeds 17, 29 and 43. Require a positive lower paired 95% bound on this change. Preserve writing quality on the same assignments. Our proposed tolerance is half a point on the ten-point rubric, with the lower paired 95% bound above −0.5. Freeze that margin before comparing checkpoints. Report uncertainty, incomplete answers and either detector's regressions. Pangram would need its own evaluation. [Baseline and decision rule](11-vanilla-baseline.md) · [Paired analysis](06-pipeline-and-analysis.md)

The separate federal-brief study tests a narrower claim about factual writing. Target 200 independent historical BLS groups and report genuinely post-freeze releases separately. Require gains on both detector bypass and the joint fact-and-detector score, plus factual and blinded editorial parity. A nominal 1% human false-positive target needs 2,000 matched calibration groups and 500 additional audit groups in this design. The 5% design needs 400 and 200. If fewer qualify, label the BLS findings as a pilot. [Data feasibility](02-data-and-splits.md) · [BLS analysis criteria](06-pipeline-and-analysis.md)

## How we test generalization

- **Fresh material.** After freezing the finalist, have an independent editor supply new assignments and rubrics for articles, copywriting and literary writing before seeing any model outputs. Check them against the training and public benchmark data. Score the same visible answers for detector bypass and quality, and report this cohort separately. For federal briefs, hold out whole release families and add genuinely new releases. Pair vanilla and tuned Mini at seeds 17, 29 and 43.
- New genres and detectors. Use original WritingBench assignments and rubrics to test articles, marketing copy and literature. RAID supplies development prompts. Beemo contributes all 200 prompts from the original No Robots test partition, with separate human texts for calibration and audit. For either primary published-data arm this tests transfer to a different source. For the optional Beemo pilot, its development items measure generalization within Beemo. Preserve the dataset revision and original row ID on every output. MAGE guides development. Freeze one finalist before scoring either writer on the holdout with ConPara and Binoculars.
- Retention of general abilities. Keep all 541 IFEval prompts for the finalist. An optional LongBench v2 result uses its published evaluation collection if measured compute permits. Run each comparison against our own vanilla Mini. The contest describes fresh-item and general regression checks without prescribing the full vendor benchmark suite. [Regression protocol](04-writing-quality.md#general-capability-checks) · [Contest rules](https://github.com/whitecircle/halo/blob/competition/AGENTS.md#post-training-tracks)

## Work plan

| Step | File | Deliverable |
|---|---|---|
| 1 | [Protocol and first result](01-protocol-and-first-result.md) | Matched baseline, first trained comparison and checkpoint selection rule |
| 2 | [Data and splits](02-data-and-splits.md) | Dated evidence ledgers, rights records and independent source partitions |
| 3 | [Open detectors](03-detectors.md) | Pinned weights, score directions, reference-parity tests, thresholds and human false-alarm audit |
| 4 | [Writing quality](04-writing-quality.md) | Executable factual gate, blind editorial and comprehension tests, general regression check |
| 5 | [Fine-tuning](05-finetune.md) | BillSum warm start, BLS SFT and a matched quality-only versus detector-aware DPO experiment |
| 6 | [Pipeline and analysis](06-pipeline-and-analysis.md) | Proposed code interfaces, one-model evaluator, uncertainty and failure handling |
| 7 | [Contest reproduction](07-contest-reproduction.md) | Track, manifest fields, clean-run requirements and December 10 hand-in |
| 8 | [Compute and credits](08-compute-and-credits.md) | GPU choices, verified job preview, Codex access, credit redemption and estimated costs |
| 9 | [Autoresearch decision](09-autoresearch.md) | Fixed Codex-and-Halo job queue, trial limits and comparison of alternative harnesses |
| 10 | [Evidence review](10-evidence-review.md) | Primary studies behind the choices and the assumptions that could invalidate a claim |
| 11 | [Vanilla baseline](11-vanilla-baseline.md) | Verified prompt inventory, three score panels, missing inputs and inference sequence |
| 11a | [Writing evaluation v3](11a-writing-eval-v3.md) | Development-time prompts, detectors, critic and commands |
| 12 | [First general-writing experiment](12-general-writing-experiment.md) | Human-reference baseline |
| 13 | [Generated-pair experiment](13-inkling-paper-dpo.md) | Prior pilot, measured collection yield and costs |
| 14 | [Published preferences](14-published-preferences.md) | Current DPO comparison, frozen source groups and dates, and Beemo edit ablation |
| 20 | [SaaS copy humanization](20-saas-copy-humanization.md) | Human pre-2020 SaaS copy corpus, DPO warm start and SHADE-style GRPO with a quality term |

## Compute and readiness

Train on one funded H200. For baseline and tuned inference, start with a private Modal RTX PRO 6000 batch if the expected Modal credit is available. HF Jobs offers the lower posted same-card rate when paying cash. Use the same validated setup for both models. [Inference decision](08-compute-and-credits.md#inference-for-vanilla-and-private-checkpoints) The installed Hugging Face CLI successfully previewed an H200 job. White Circle advertises additional Codex/API and GPU credits in a shared $5 million pool, subject to availability. The grant balance for this participant remains unverified. [Competition offers](https://whitecircle.com/halo/competition.md) · [Credit terms](https://whitecircle.com/halo/competition/terms.md)

Use a fixed queue for this contest. A new search framework would add little before the scorer, human inventory and first adapter have been validated. The outstanding GPU check is scorer parity, particularly ConPara on Halo's newer Transformers environment. Section 2's packaging convention for a new evaluator on the clean base checkout also needs confirmation before hand-in. The competition manifest records the selection. This plan records no training result, GPU charge or publication. [Reproduction details](07-contest-reproduction.md) · [Harness comparison](09-autoresearch.md)
