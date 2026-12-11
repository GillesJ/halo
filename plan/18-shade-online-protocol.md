# Iteration 18 runs online GRPO on Inkling-2-Mini as SHADE ran it

Frozen on December 6, 2026, before any writer sampled a plan-18 brief. The machine-readable record is `experiments/brief_writer/shade-online-protocol.json`; the brief pool's digests are in `experiments/brief_writer/shade-online-pool.json`.

## Why a new run

Iteration 17 trained 32 offline updates and moved nothing: arm B's mean GPTTrace margin went from 12.71 to 13.02 and the shuffled control moved the same way. Its saved draws show three causes.

- The reward `sigmoid(-margin)` was about 0.000002 for every draw, so within-brief differences sat below the advantage floor of 1e-4.
- The −1 penalty on invalid draws carried 69% of the advantage mass.
- 32 steps at 5e-6 on 512 draws moved the adapter very little.

It also did not run SHADE's loop. It sampled from a separate vLLM server, took one step, and reloaded a merged snapshot.

## What runs now

The loop SHADE ran: TRL 1.14.2's `GRPOTrainer`, the policy sampling its own draws in the training process (`experiments/brief_writer/shade_online.py`). Halo loads Mini and builds the attention LoRA; nothing under `halo/` changes. Halo's own online GRPO refuses both in-process sampling and Mini, for reasons that concern multi-GPU runs and external engines.

| Setting | SHADE (authors' code `730710d5`) | Iteration 18 |
|---|---|---|
| Draws per brief | 8 | 8 |
| Generation batch | 2 briefs × 8 draws, 4 optimizer steps of 4 rows | same |
| Clip ε, KL β | 0.2, 0 (the LoRA run that worked) | same |
| Learning rate | 5e-5, linear decay | same |
| LoRA | r32, α32 on `q_proj`, `v_proj` | r32, α32 on Mini's attention projections |
| Sampling | temperature 1.0, top-p 1.0 | same |
| Completion budget | 1,000 tokens | 2,048 (Mini reasons first) |
| Reward | `1 − P(machine)` from a RoBERTa detector | `−margin` from GPTTrace, full document |
| Prompts | the task's prompts, 10 epochs | 1,024 fresh briefs, each seen once |
| Starting point | base Llama 3.2 3B | step 875 of the DPO writer |

### Reward rules

Per brief, with GPTTrace reading every complete visible answer of 150 words or more:

- a valid answer earns `−margin`, the detector's human log-odds;
- a complete answer under 150 words earns the group's lowest valid reward;
- an answer cut by the budget, an unparsable one, or every answer of a group with no valid answer earns nothing. TRL leaves it out of the group's mean and spread and gives it advantage 0; a cut answer also leaves the loss.

Arm A permutes the valid rewards within each group (`shade_reward.control_permutation(17, group_id, global_step, n)`); the other rules do not depend on the order.

### Briefs

`shade_pool.py` froze 1,024 training briefs and 32 validation briefs:

- 512 story briefs from WritingPrompts' official train split, worded exactly as the sealed panel's;
- 512 RAID-train prompts from the news, wiki, books and reviews domains.

Every brief was screened against the benchmarks, the sealed panel, the parent's training data and iteration 16's splits (exact text or five-word-shingle Jaccard ≥ 0.80), which removed 8 RAID prompts. Training briefs come in pairs of equal prompt length, so a generation batch needs no padding. The trainer refuses one that would, since left padding would reach Mini's short convolutions.

## Measures and gates

- **Held-out validation:** the 32 validation briefs × 4 draws at the evaluation decoding (temperature 0.7, top-p 0.8, top-k 20, 4,096 tokens), from merged snapshots under vLLM. Every writer answers at the same seeds, and changes are paired by brief.
- **Arm B passes** if the held-out mean GPTTrace margin falls by at least 0.5 against the parent and the 95% interval excludes 0. A strong pass needs 1.0. A fail ends training and arm A is not run.
- **Stop rule:** held-out mean words moving more than 30% from the parent, or over 40% of held-out answers cut or under 150 words, at two validations in a row.
- **Final:** one seed-17 answer per sealed premise from each trained arm, read by GPTTrace beside step 875's saved answers.

## Budget

At most $100 of new Modal spend. A watchdog stops the app once that amount is used. The allocation: probe $3, arm B $40, validation $3, arm A $40 (only after a pass), final panel $4. A probe of two generation batches measures the pace; arm B's step count is then fixed in `shade-online-length.json` before it starts. Arm A trains the same number of steps.

## Amendment, December 6, 2026

Arm B's first 28 steps ran at about 435 seconds a generation batch, not the probe's 247: a batch waits for its longest draw, and story briefs run to about 1,500 tokens. At that pace the frozen 568 steps cost about $70, leaving no room for arm A under the cap. Before any validation of arm B, the protocol was amended to finish arm B at 568 steps and not run arm A. Without the control, a held-out drop cannot be separated from the effect of training on Mini's own draws, and the report says so.

## Amendment on 64-row generation batches and both arms

A benchmark of TRL's own generation path on Mini (`modal_shade_bench.py`) found decoding limited by kernel launches. The CPU spent 7.1 s for every 1.5 s of GPU time, so a decode step takes about 0.2 s whether it carries 32 rows or 128. The table gives the 256-token decode at each size, and the 64-row decode at 1,536 tokens.

| Rows | Seconds per decode step | Tokens per second | Peak memory |
|---|---|---|---|
| 16 | 0.25 | 63 | 50.3 GiB |
| 32 | 0.19 | 172 | 51.3 GiB |
| 64 | 0.19 | 331 | 53.4 GiB |
| 128 | 0.20 | 631 | 57.5 GiB |
| 64, 1,536 tokens | 0.22 | 286 | 63.9 GiB |

The 16-row arm B was stopped after saving step 72, before any validation, and both arms run with 64-row generation batches. Each generation now takes 8 briefs of one prompt length × 8 draws (`shade_online_protocol.generation_order`; 824 of the 1,024 briefs belong to such groups). Its draws supply 16 optimizer steps of 4 rows, where SHADE's supplied 4. The update size and learning rate stay SHADE's, and TRL's clipped importance ratio corrects for the older samples the later steps see. Arms A and B run at the same time, at one length set from a 64-row probe, within the same $100 cap. The 16-row run's files are kept under `iteration-18/stopped-16-row/` on the results volume.

## Results and stop

Both arms were stopped after each saved its next checkpoint: arm A at step 696, arm B at step 672, of 1,056. The step-800 and step-1,056 validations and the final panel did not run.

| Writer | Step | Mean margin | Paired drop [95% CI] | Called human | Mean words | Under 150 words | Verdict |
|---|---|---|---|---|---|---|---|
| Parent (step 875) | — | 12.19 | — | 0 of 97 | 342 | 31 | — |
| B | 256 | 11.09 | 1.03 [0.53, 1.55] | 0 of 97 | 359 | 31 | strong pass |
| B | 528 | 10.11 | 2.25 [1.78, 2.78] | 0 of 98 | 453 | 29 | strong pass, length stop signal |
| A | 256 | 12.49 | −0.08 [−0.41, 0.29] | 0 of 106 | 384 | 22 | fail |
| A | 528 | 13.02 | −0.65 [−1.02, −0.30] | 0 of 108 | 367 | 20 | fail |

Correctly assigned GPTTrace rewards lower the held-out margin and shuffled ones do not. No held-out answer of any writer crossed the detector's boundary. Margin falls with length: on the parent's answers margin = 26.75 − 2.46 · ln(words). Adjusted for that, arm B's step-528 answers sit 1.60 below the parent and arm A's 0.81 above. Arm B's training draws grew from 309 mean words in the first 128 steps to 692 by step 672.

### Correction on the operating point, December 7

"Called human" above counts margins below the raw logit boundary of 0. That is not GPTTrace's operating point. Iteration 16 calibrated a 5% human false-positive cut at a margin of 9.279 (`out/inkling-writing-v1/iteration-16/gpttrace/human-audit.json`), and the model card gives 9.3 for 1%. At the calibrated cut the same held-out answers read:

| Writer | Step | Passing at 9.279 | Share of scored | Share of all 128 |
|---|---|---|---|---|
| Parent (step 875) | — | 2 of 97 | 2.1% | 1.6% |
| B | 256 | 16 of 97 | 16.5% | 12.5% |
| B | 528 | 39 of 98 | 39.8% | 30.5% |
| A | 256 | 1 of 106 | 0.9% | 0.8% |
| A | 528 | 1 of 108 | 0.9% | 0.8% |

The sentence that no answer crossed the detector's boundary holds for the raw boundary only. [Iteration 19](19-deep-detector-grpo.md#where-iteration-18-ended) gives the cuts matched to register and GPTTrace's readings of human text.

Terminal adapters (sha256 of `adapter_model.safetensors`): arm A step 696 `674c3ae5…d006c6`, arm B step 672 `e2055257…d0c1`. Step-528 validated adapters: arm A `2c78434b…9639`, arm B `9c12dc2f…b786`. Iteration 19 ([plan](19-deep-detector-grpo.md)) follows.
