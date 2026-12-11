# Iteration 19 weighs five directions for a humanized, de-slopped Inkling-2-Mini

The aim is a post-trained `thinkingmachines/Inkling-2-Mini` whose original writing (copy, articles, stories) AI-text detectors do not flag, that reads as plain good prose, that stays generally capable, and that meets the `ft-inkling` rules by December 10. This page records where iteration 18 ended, what the December 6–7 literature review found, and five directions, each with its own implementation file. Nothing paid has started.

| Direction | File | What it trains | Est. cost | Likelihood of a larger measured gain by the cutoff |
|---|---|---|---|---|
| A | [GRPO with a capped, cleaned reward](19a-grpo-capped-reward.md) | Attention LoRA, detector reward, servable in vLLM | $43 | Highest: the mechanism already works on held-out briefs |
| B | [Human-prose SFT by instruction back-translation](19b-human-prose-sft.md) | Attention LoRA on licensed human prose, no detector | $12 | Medium, with the largest upside for de-slop and unseen detectors |
| C | [Detector-ranked preferences on Halo's DPO](19c-detector-ranked-preferences.md) | Attention LoRA, pairs from the writer's own draws | $9 for the first round | Medium: cheap first round, slower per GPU-hour than A |
| D | [Expert adapters with detector credit per sentence or token](19d-expert-adapters-token-credit.md) | Attention and expert LoRA, HF generation only | $80 | Low before the cutoff: no serving engine, the sealed panel is impractical in-process, unproven credit |
| E | [Full-parameter GRPO](19e-full-parameter.md) | All weights on 4×H200 | $15 probe, $300 or more a run | Not viable before the cutoff |

The recommendation is B and A in parallel, then A's reward on top of B's writer if B passes its gate, with C's first round as the fallback that runs on Halo's own trainer. [Recommendation](#recommendation) gives the reasons.

## Where iteration 18 ended

Both arms stopped at about step 690 of 1,056 ([plan 18](18-shade-online-protocol.md#results-and-stop)). The earlier reading that no answer was called human used the raw logit boundary. That boundary is not this detector's operating point. Iteration 16 calibrated a 5% human false-positive cut at a margin of 9.279 on 200 human controls (a further 100 flagged 2), and the GPTTrace card gives 9.3 for 1% and 10.7 for 0.5% ([card addendum](https://huggingface.co/nakas/gpttrace-v8s-1b/blob/ac748e32ca8c90bb8858fadc427757728e27b063/README.md) (Nakas, Hugging Face model card, 2026)).

Held-out validation, 128 answers per writer, share of scored answers passing:

| Writer | Step | Pooled cut 9.279 | Untrained-human cuts by register | Raw zero | Mean words |
|---|---|---|---|---|---|
| Parent (step 875) | — | 2 of 97 (2.1%) | 20 of 97 (20.6%) | 0 | 342 |
| B, GPTTrace reward | 256 | 16 of 97 (16.5%) | 36 of 97 (37.1%) | 0 | 359 |
| B, GPTTrace reward | 528 | 39 of 98 (39.8%) | 64 of 98 (65.3%) | 0 | 453 |
| A, shuffled control | 528 | 1 of 108 (0.9%) | 11 of 108 (10.2%) | 0 | 367 |

The register-matched cuts are the 95th percentiles of GPTTrace's margin on human text the detector did not train on: 9.646 for stories (LitBench, 2019 and later) and 13.912 for articles (Beemo answers pooled with iteration 16's federal news releases and speeches). Counting the 30 unscored answers (29 short, 1 cut) as failures, B at step 528 passes 39 of 128 (30.5%) at the pooled cut.

### What GPTTrace says about human text

Scored locally on December 6 with the training scorer (`human_baseline.py`, report in `out/inkling-writing-v1/iteration-19/human-baseline/REPORT.txt`):

| Human source | n | Median margin | 5% cut | Share at or below 0 | In the training corpora GPTTrace's card lists |
|---|---|---|---|---|---|
| RAID human, four domains | 200 | −11.41 | −8.27 | 100% | yes |
| PG19 fiction | 150 | −11.47 | −10.15 | 100% | likely |
| XSum test news | 200 | −7.00 | −0.37 | 96.5% | yes (MAGE) |
| WritingPrompts stories, validation | 200 | 0.84 | 8.83 | 44.5% | partly (MAGE) |
| LitBench stories, 2019 and later | 200 | 3.52 | 9.65 | 32.5% | no |
| Federal news releases and speeches, iteration 16's own controls | 150 | 5.5 to 6.7 | 9.45 to 10.11 | 11 to 13% | no; the 9.279 cut was fitted on 100 of them |
| Beemo human-written answers | 200 | 7.91 | 14.96 | 17.5% | no |

The last column's "no" is an inference from the card's list, which also names an undescribed 336,000-text set. GPTTrace separates its own training corpora cleanly and reads most other human prose as machine-like at raw zero. A writer that matched unseen human prose exactly would still score a median of 3 to 8. The usable target is therefore a cut near 9 to 10, and a reward that keeps rising below it trains resemblance to the detector's corpora, not human-like writing.

### What the reward selected for

From the training draws (detector synthesis): lower lexical variety and shorter words, more dialogue and first person on stories, longer paragraphs with digits and bracketed dates on RAID briefs. All 15 valid draws below zero were encyclopedia-style entries on seven RAID briefs. Arm B's training draws grew from 309 to 692 mean words. Among the eight draws of one brief, a longer story reads slightly more human (slope −0.8 per unit of ln words, r −0.2) and a longer RAID answer more machine-like (+2.4, r +0.24, arm A). The pooled −0.51 reported earlier mixed that with the drift over training, so length explains less of arm B's drop than the quarter first estimated.

## What the review found

Six unpublished literature syntheses cover the new source notes:

- Training against a detector. SHADE's 30.3% and 59.1% first-attempt rates are on its 66 training prompts, with LoRA on query and value projections only. LoRA runs with large gains used learning rates of 2e-4 to 2.8e-4 with KL 0.04 to 0.05 (DEPO: 0.7% to 89.5% in rewriting). The largest verified drop on Pangram used no detector: SFT on human prose with generated briefs (97% to 3%, 30 samples, closed model).
- What detectors key on. Supervised detectors read corpus-specific frequency cues; evasion transfers unevenly; formatting and decoding move scores with the writing unchanged.
- Sample-efficient improvement and retention. At matched rollouts GRPO beats select-and-clone; a contrastive loss with a likelihood term closes part of the gap; forgetting follows the KL shift, and on-policy data keep it small.
- MoE post-training. Every MoE recipe with a result adapts experts; token-level ratios can collapse on MoE when rollouts are reused; the pinned vLLM refuses bf16 experts and expert LoRA over packed experts.
- De-slop and copywriting. Slop counts do not track reader preference; only whole-distribution methods have detector measurements; RL on a learned reward needs a length term and a held-out scorer for checkpoint choice.
- Detector gradients and token credit. Evidence for dense credit from a classifier's attributions, used in direction D.

## Shared protocol for every direction

- **Parent.** The step-875 writer, merged at `/mnt/results/training-v1/full/dpo-pedrotti/merged` on volume `halo-inkling-writing-v3-results`, adapter sha256 `60f7833a…248f`.
- **Briefs.** Plan 18's pool (1,024 training briefs, 32 validation) plus a copy slice: marketing briefs from the Apache-2.0 [Marketing Instruct 4k](https://huggingface.co/datasets/suehuynh/marketing-instruct-4k/tree/7a46ef57d52954334f28df0a7b78f0d855bf6f14) (Hugging Face dataset) release, screened like the others (`shade_pool.py`), 256 for training and 16 for validation.
- **Validation.** 48 validation briefs × 4 draws at temperature 0.7, top-p 0.8, top-k 20, 4,096 tokens, paired with the parent by brief and seed. Reported per register: pass rate at 9.279, at the register-matched cuts above and at raw zero; the paired margin drop with a brief-clustered 95% interval; words; trigram repetition; type-token ratio of the first 200 words; slop-list hits per 1,000 words.
- **Held-out detectors.** DeBERTa-ConPara and Falcon Binoculars at their frozen 5% cuts never enter any reward or selection. A checkpoint is promoted only if its both-detector pass rate does not fall against the parent.
- **Gates.** Pass: the pooled-cut pass rate rises by at least 20 points with a positive lower bound. Stop: mean words outside ±30% of the parent, over 40% of answers cut or under 150 words, trigram repetition above twice the parent's, or type-token ratio below the parent's 5th percentile, at two validations in a row.
- **Final.** The sealed 300 WritingPrompts premises at seeds 17, 29 and 43 through `score_writer.sh`, with GPTTrace added beside ConPara, Binoculars, the critic and IFEval (541 prompts, greedy). A fresh copy panel of 100 unseen marketing briefs is reported separately.
- **Retention.** IFEval strict accuracy within two points of the parent. If it falls, sweep the adapter scale from 0.5 to 1.0 and take the smallest scale that holds the pass rate (retention synthesis).
- **Contest fit.** Attention adapters fold into the released packed weights (`export_vllm.py`) and serve in vLLM, so the one-command evaluation stays as it is. Training data, code and the model go public only on the participant's word. The eval premises stay out of every training pool, checked by `shade_pool.py`'s screens.

## Recommendation

1. Measure the result that exists. Score arm B's step-528 adapter on the final panel at seed 17 with all three detectors, the critic and IFEval, about $8. It is the only trained writer with a held-out GPTTrace gain, and its quality and transfer are unmeasured.
2. Run A and B in parallel. A is the most likely to raise the pass rate further: the same mechanism took held-out passes from 2% to 40% in 528 steps, and its known faults (length, a reward that keeps rising below the cut, a low learning rate) have documented fixes. B is the cheapest test of the largest effect in the literature and the only one aimed at prose quality and at detectors we cannot train on.
3. Stack them if B passes. Run A's reward from B's writer for 33 generation batches.
4. Keep C's first round ready. It needs no new generation and runs on Halo's own DPO trainer, which matters if the judges weigh the trainer.
5. Leave D and E. D's writer cannot be served by the pinned engine, which puts the sealed panel out of reach, and its token credit is unproven; E does not fit the time or the budget.

Estimated spend for steps 1 to 3 with one three-seed final: about $104. The stacked run of step 3 is the item to drop if spend nears the budget.

## Budget and time

| Item | Hours on one RTX PRO 6000 | Est. cost |
|---|---|---|
| Arm B step-528 on the final panel, seed 17 | 2 | $8 |
| A: probe, 66 generation batches (528 steps of 8 rows), four validations | 10.5 | $43 |
| B: brief generation, SFT, two validations | 2.9 | $12 |
| A's reward on B's writer, 33 generation batches, two validations | 5.1 | $21 |
| Final panel, three seeds, IFEval, critic | 5 | $20 |
| C, first round (fallback) | 2.2 | $9 |

Costs use the controller's $4.07 per GPU-hour and plan 18's pace as run: about 470 seconds per generation batch, 138 generated tokens per second in-process and about 600 training tokens per second.
