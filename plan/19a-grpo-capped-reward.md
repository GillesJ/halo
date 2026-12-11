# Direction A runs online GRPO on the attention adapter with a capped, cleaned detector reward

Part of [iteration 19](19-deep-detector-grpo.md). This is plan 18's trainer with its three measured faults fixed: answers that more than doubled in length, a reward that kept rising below the detector's operating point, and a learning rate a quarter of what worked elsewhere. The writer stays an attention LoRA, so it folds into the released weights and serves in vLLM.

## Why this is the most likely to work

- The mechanism is measured on held-out briefs: arm B took the pass rate at the calibrated cut from 2.1% to 39.8% in 528 steps while the shuffled control stayed at 0.9% ([plan 18](18-shade-online-protocol.md#results-and-stop)).
- At matched rollouts GRPO beats select-and-clone methods (retention synthesis, [Chaudhry](https://arxiv.org/abs/2610.25812) (arXiv 2026), [Xiong](https://arxiv.org/abs/2504.11343) (arXiv 2025)).
- LoRA runs that reached high pass rates used four to six times our learning rate with a small KL anchor ([DEPO](https://arxiv.org/abs/2606.00392) (Wang et al., arXiv 2026): 2e-4, KL 0.04; [StealthRL](https://aclanthology.org/2026.plurvallm-1.1/) (Ranganath and Ramesh, Pluralistic Value Alignment workshop 2026): 2.8e-4, KL 0.05; [SHADE's code](https://github.com/knife982000/voight-kampff-2026) (Tommasel and Rodriguez, repository at commit 730710d, 2026): 5e-5 on query and value only).

## Reward

For each complete answer of 150 words or more, GPTTrace reads the whole text with the calibrated scorer (`shade_scoring.score_documents`, unchanged, so iteration 16's cut applies).

1. **Length-adjusted margin.** `m_adj = m + s_k · ln(words / w_g)`, where `w_g` is the median words of the group's valid draws and `s_k` the slope for the brief's kind. `s_k` is minus the within-brief slope of margin on ln words, fitted on arm A's draws from plan 18 (the shuffled arm, so training did not shape them): 0.84 for stories, where a longer draw reads more human, and −2.44 for RAID briefs, where a longer draw reads more machine-like. Both relations are weak (r −0.21 and +0.24), so the length band among the guards carries most of the control. Copy briefs take 0 until the probe measures them.
2. **Capped utility.** `u = log σ((τ − m_adj) / T)` with τ = 8.0 and T = 1.0. Far above τ this is linear in the margin, like plan 18's reward; below τ it flattens, so an answer gains about 0.05 for moving from 5 to −5, against 2.7 for moving from 12 to 9. τ sits 1.3 below the 9.279 cut to leave room for the gap between training draws at temperature 1.0 and evaluation at 0.7. Source: the log-sigmoid transform with a reference quantile ([Wang et al.](https://arxiv.org/abs/2402.00742) (ICML 2024)), which reduced shortcut exploitation.
3. **Guards.** A valid draw takes the group's lowest reward if any of these holds:
   - its words fall outside 0.6 to 1.6 times the parent's median for the brief's kind;
   - its trigram repetition exceeds twice the parent's 95th percentile for the kind;
   - the type-token ratio of its first 200 words is below the parent's 5th percentile for the kind, because GPTTrace reads lower lexical variety as more human (detector synthesis).
4. **Short and cut draws** as in plan 18: a complete answer under 150 words takes the group's lowest valid reward, and a cut or unparsable draw takes `None`.

The parent's medians and percentiles come from a free local pass over plan 18's parent validation answers and arm A's first 64 steps (`out/inkling-writing-v1/iteration-18/`). Copy briefs get theirs from the probe.

## Settings

Plan 18's protocol (`shade-online-protocol.json`) with these changes, in a new `capped-reward-protocol.json` selected by `SHADE_PROTOCOL`:

| Setting | Plan 18 | Direction A | Source |
|---|---|---|---|
| LoRA | r32, α32, five attention projections | r32, α64, the same projections | DEPO, α = 2r in [Biderman et al.](https://arxiv.org/abs/2405.09673) (TMLR 2024) |
| Learning rate | 5e-5, linear decay | 1e-4, linear decay | Between ours and DEPO's 2e-4; see the note below the table |
| KL β to the parent | 0 | 0.04 | DEPO, [GRPO](https://arxiv.org/abs/2402.03300) (Shao et al., arXiv 2024) |
| Reward scaling | per group | per batch (`scale_rewards: batch`) | A capped reward leaves some groups with almost no spread; dividing by a group's own deviation amplifies noise ([Dr. GRPO](https://arxiv.org/abs/2503.20783) (Liu et al., arXiv 2025)) |
| Importance ratio | per token, ε 0.2 | per token; sequence level if clipped tokens pass 5% | [GSPO](https://arxiv.org/abs/2507.18071) (Zheng et al., arXiv 2025), [R3](https://arxiv.org/abs/2510.11370) (Ma et al., arXiv 2025); plan 18 clipped about 2% |
| Rows per optimizer step | 4, drawn from any briefs | 8, one brief's whole group | Keeping a prompt's rollouts in one step lets their shared gradient cancel ([cancellation](https://arxiv.org/abs/2605.08666) (Cheng et al., arXiv 2026): 37.8 to 42.3 on a maths average from query-preserved batches, 45.0 with reward balancing added; for style rewards this is our inference) |
| Briefs | stories and RAID | stories, RAID and copy (40/30/30) | End use is copy |
| Start | step 875 | step 875, fresh adapter | α changes, so arm B's adapter does not carry over |

Unchanged: 8 draws per brief, 64-row generation batches of 8 briefs sharing a prompt length, DAPO loss normalization, temperature 1.0, 2,048 new tokens, `mask_truncated_completions`, checkpoints every 8 steps. A generation batch now gives 8 optimizer steps of 8 rows (`gradient_accumulation_steps: 8`), so the same 66 generation batches make 528 optimizer steps. TRL shuffles a generation batch row by row before slicing it; the trainer subclass overrides that shuffle to permute whole groups.

The sources disagree on the step size. The dense-model LoRA runs above used 2e-4 and more, while SkyRL's Mini recipe uses 2e-5 for a rank-128 adapter on every linear layer, and the MoE synthesis reads plan 18's slow margin as gradient noise from small batches. The settings answer both readings: each optimizer step is four times plan 18's (twice the rate, twice the adapter scale) on twice the rows, and there are half as many steps, so a generation batch moves the adapter about twice as far with less noise per step.

TRL computes the KL reference by switching the adapter off, one extra no-grad forward of each generation batch. With `use_bias_correction_kl` at TRL's default the term is weighted by the importance ratio.

## Implementation

All paths under `experiments/brief_writer/`.

1. **Pool.** Extend `shade_pool.py` with a `copy` source: the 2,891 screened copy prompts of the plan-13 intake ([marketing briefs](https://huggingface.co/datasets/suehuynh/marketing-instruct-4k/tree/7a46ef57d52954334f28df0a7b78f0d855bf6f14) (Hugging Face dataset)), run through the same screens against the sealed panel, development and holdout suites. Add 256 to training and 16 to validation, grouped by prompt token length as `shade_online_protocol.generation_order` requires. Write the new digests to the protocol.
2. **Reward.** In `shade_online.py`, `GPTTraceReward` already takes a `target`. Add a `capped_rewards(kinds, adjusted, tau, temperature)` rule beside `boundary_rewards`, the per-kind slope in `adjusted_margins`, and a `guards(text, kind)` function returning the first failed guard or `None`. Record `adjusted_margin`, `utility` and `guard` in `draws.jsonl`.
3. **Protocol.** `capped-reward-protocol.json` with `iteration: "19a"`, one arm `G`, the reward constants, the parent statistics per kind, `validation.engine: "vllm"` and `validation.pass_margin: 9.279027938842773`. `shade_online_protocol.VLLM_VALIDATION` reads that engine key in place of the iteration number.
4. **Tests** (`test_shade_online.py`), each failing when the rule breaks: a pure length change inside a group leaves `m_adj` unchanged; utility is monotone and its slope below τ − 3 is under 5% of its slope above τ + 3; each guard sends its draw to the group floor; batch scaling leaves a zero-spread group at advantage 0; every optimizer step receives the eight draws of one brief.
5. **Probe** (`shade_online_run.py probe`): two generation batches. Gates: finite loss and KL, adapter changes, peak memory under 90 GiB, clipped-token share, seconds per batch, copy briefs' length and guard statistics.
6. **Run** (`shade_online_run.py length`, then `watch G`): 528 steps with validations at 128, 264, 400 and 528 through the existing vLLM path (`export_step`, `validate_generate`, `validate_score`, `prune_snapshot`).
7. **Formatting control** at each validation: rescore the same answers with typography folded and markdown emphasis stripped. A pass rate that depends on those is reported as an artifact.

Commands, from `experiments/brief_writer` on the host:

```bash
export SHADE_PROTOCOL=capped-reward-protocol.json   # with MODAL_PROFILE set to the participant's profile
run="uv run --no-project --python 3.12 --with modal==1.7.0 --with numpy --with wandb python shade_online_run.py"
$run probe && $run length && $run watch G
$run final G
```

## As built on December 7

This direction ran first. Four choices differ from the outline above, and the protocol file records each:

- **Copy briefs ask for prose.** Most of plan 13's 2,891 copy prompts ask for tables, checklists, plans or short forms that GPTTrace cannot read. `shade_pool.long_form_copy` keeps the 337 that ask for emails, product descriptions, posts, pages, releases or stories without a word limit under 250.
- **Copy briefs anchor their own batches.** Copy prompts run longer than story and RAID prompts (median 83 tokens against 53 and 40), so few share a token length. Each copy length takes up to four copy briefs, topped up with stories of the same length from 6,000 screened premises; RAID briefs fill 20 batches of their own. The 66 batches hold 226 stories (43%), 160 RAID briefs (30%) and 142 copy briefs (27%).
- **The guards come from a calibration pass.** The parent writes 8 drafts at training decoding for each of 48 held-out briefs (16 per register) through vLLM (`shade_online_run.py calibrate`, about $3). The word band, repetition limit, lexical floor and the copy slope are frozen from those drafts in `capped-reward-calibration.json`, committed before the probe. Where more than 15% of the parent's own drafts fall outside the 0.6 to 1.6 band, that register's band becomes the parent's 2.5th to 97.5th percentiles.
- **Advantages are not scaled.** TRL's `scale_rewards: batch` divides by the spread of raw rewards over the whole batch, which includes the gaps between groups at different utility levels, so it would shrink every advantage. The protocol takes `none`, as in Dr. GRPO; the capped utility already has a bounded scale.
- **The gate reads the pass rate.** The paired share of validation answers at or below 9.279, over all answers (unscored ones count as failures), must rise by 20 points with a positive brief-clustered lower bound. Each validation also rescores every answer with markdown emphasis and heading marks removed and quotes and dashes folded, and reports pass rates per register at the register cuts.

The guard on metered spend stops every app once about $55 of new spend is used. The allocation is $3 for calibration, $4 for the probe, $38 for training, $8 for validations and $8 for the seed-17 final panel. A copy panel of 100 held-out briefs is frozen with the pool for the final report.

Commands, from `experiments/brief_writer`, with the pool uploaded to `/iteration-19a/pool` on the volume:

```bash
export SHADE_PROTOCOL=capped-reward-protocol.json
run="uv run --no-project --python 3.12 --with modal==1.7.0 --with numpy --with wandb python shade_online_run.py"
modal deploy modal_shade_online.py && $run calibrate     # writes capped-reward-calibration.json
modal deploy modal_shade_online.py && $run probe && $run length && $run watch G
```

## Gates and what would change the plan

- Pass and stop rules are the [shared protocol](19-deep-detector-grpo.md#shared-protocol-for-every-direction)'s.
- If the clipped share passes 5% or entropy falls below half the parent's, restart from the last validated checkpoint with `importance_sampling_level: sequence` and `loss_type: grpo`, clips 3e-4 and 4e-4 (GSPO).
- If the held-out detectors' pass rate falls while GPTTrace's rises, add the MAGE Longformer detector as a second reward term at weight 0.3 with its probability clipped to [0.01, 0.99] ([DEPO](https://arxiv.org/abs/2606.00392) (Wang et al., arXiv 2026) trained against it and transferred to Binoculars, 0.47 to 0.92). ConPara and Binoculars stay out of training.
- If IFEval falls more than two points, sweep the adapter scale before retraining.

## Cost

66 generation batches at the 470 seconds plan 18 ran at: 8.6 GPU-hours, about $35 at the controller's $4.07 per hour. A probe and four validations add about $8. The three-seed final is about $20.

## Risks

- Each optimizer step is four times plan 18's. The KL term, the guards and quarterly validation bound it, and the probe's clipped share is the early signal. If the share passes 5% at the probe, the first remedy is α 32.
- GPTTrace rewards resemblance to its own human corpora. The cap removes the gain from going far below the cut, but the writer may still drift toward plainer vocabulary. The type-token guard and the critic at the final measure it.
- Stock TRL runs the loop because Halo's online GRPO refuses in-process generation and Mini's weight sync. Halo loads the model, builds the adapter, exports and serves it. The writeup should say so plainly.
