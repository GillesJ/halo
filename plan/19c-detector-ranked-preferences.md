# Direction C trains detector-ranked preference pairs on Halo's DPO trainer

Part of [iteration 19](19-deep-detector-grpo.md). The writer's own draws for one brief are ranked by GPTTrace, the most human-reading draw becomes `chosen` and a length-matched worse draw `rejected`, and Halo's DPO trainer learns the preference. The detector enters through the ranking only, so its scale and saturation do not matter. Rounds alternate generation and training.

## Why try it

- Three papers evade detectors this way: [Nicks et al.](https://proceedings.iclr.cc/paper_files/paper/2024/hash/1f9f07df0992ce21698d800eaa891bd8-Abstract-Conference.html) (ICLR 2024) (useful evasion from 5,000 pairs), [HUMPA](https://arxiv.org/abs/2410.19230) (Wang et al., ICLR 2025) (a second detector's AUROC on the steered model 0.88 at 1,000 prompts and 0.62 at 10,000, LoRA DPO at 2e-4 and β 0.1) and [Rivera Soto et al.](https://arxiv.org/abs/2505.14608) (ICML 2026) (best of 20 against a random draw, after a human-text stage).
- Reranking alone moves an attribute a long way ([PPLM](https://arxiv.org/abs/1912.02164) (Dathathri et al., ICLR 2020): 19.3% to 41.5%), and plan 18's best-of-8 draw sits about 2 logits below its group mean, so the pairs carry signal.
- The first round is free of generation cost: plan 18 logged 5,504 draws with their texts.
- It runs on Halo's own DPO trainer with the recipe that produced the step-875 parent. Direction A's loop is stock TRL.

What weighs against it: at matched rollouts, select-and-clone methods trail GRPO ([Chaudhry](https://arxiv.org/abs/2610.25812) (arXiv 2026), [Xiong](https://arxiv.org/abs/2504.11343) (arXiv 2025)). A contrastive loss with a likelihood term beats cloning or DPO alone, and neither source compares it with GRPO ([BoNBoN](https://arxiv.org/abs/2406.00832) (Gui et al., NeurIPS 2024), [iterative RPO](https://arxiv.org/abs/2404.19733) (Pang et al., arXiv 2024)). Both also report that DPO without the likelihood term can lower the likelihood of both answers.

## Pairs

Round 1 uses plan 18's draws (`out/inkling-writing-v1/iteration-18/arm-{A,B}/{draws,texts}.jsonl`). Within each brief's eight draws:

1. Keep complete answers of 150 words or more that pass direction A's [guards](19a-grpo-capped-reward.md#reward) (length band, repetition, lexical variety).
2. Order by length-adjusted margin.
3. A pair is `(chosen, rejected)` with the chosen at least 2 logits lower, and the two word counts within a ratio of 0.8 to 1.25. Unmatched lengths teach length (detector-reward synthesis).
4. At most three pairs per brief across both arms, the widest gaps first.
5. Drop a pair whose chosen answer is above 12.19, the parent's held-out mean, or is an encyclopedia-style answer to a brief that asks for another form: the genre shortcut plan 18 found.

Counted on December 7 before the guards and rule 5: 728 pairs from 270 briefs. Both arms drew the same briefs, so the 1,109 pairs found arm by arm (572 and 537) shrink under the per-brief cap. That is below what the papers used: Nicks needed 5,000 pairs, and at HUMPA's 1,000 prompts the detector had barely moved. Round 1 is therefore a cheap first reading, and a second round is where the method would be judged.

Row format, the convention of the step-875 rows that `train_experiment.py` builds: `{"prompt": [{"role": "user", "content": brief}], "chosen": [{"role": "assistant", "content": answer}], "rejected": [...], "effort": "low"}`. The reasoning block is not part of the target.

Round 2 and later generate fresh draws from the current writer: 600 unused training briefs × 8 draws at temperature 1.0 through vLLM on the exported snapshot (`shade_rollout.run`, whose training preset is 0.8 and top-p 0.9 and must be changed), scored with `shade_scoring.score_documents`, paired by the same rules. Fresh draws keep the pairs on the current policy, which reaches higher reward in fewer updates when the reward peaks far from the reference ([Tajwar et al.](https://arxiv.org/abs/2404.14367) (arXiv 2024)) and forgot least in [RL's Razor](https://arxiv.org/abs/2509.04259) (Shenfeld et al., arXiv 2025).

## Recipe

`experiments/brief_writer/recipes/inkling2-mini-dpo-detector-ranked.yaml`, from `inkling2-mini-dpo-pedrotti.yaml` with these changes:

```yaml
model_name_or_path: /mnt/results/training-v1/full/dpo-pedrotti/merged
dataset: /mnt/results/iteration-19c/round-1/preference-dataset
beta: 0.1
loss_type: [sigmoid, sft]
learning_rate: 5.0e-05
lora_r: 32
lora_alpha: 64
gradient_accumulation_steps: 8
num_train_epochs: 2
warmup_steps: 8
lr_scheduler_type: cosine
max_length: 3072
save_steps: 25
eval_steps: 25
output_dir: /mnt/results/iteration-19c/round-1/checkpoints
```

- `loss_type: [sigmoid, sft]` adds the likelihood of the chosen answer, the anchor Halo's preference page recommends when both log-probabilities fall, and the term BoNBoN and iterative RPO add.
- With `use_peft: true` the reference is the model with the adapter switched off, so one card holds it.
- The learning rate sits between the step-875 stage (8e-6, 7,000 pairs) and HUMPA (2e-4). With about 700 pairs, two epochs are about 180 optimizer steps.
- Halo's SMPO is the alternative with no reference pass and a built-in anchor (`target_margin`, `chosen_sft_ratio`). It is worth one comparison only if DPO's `logps/chosen` falls.

Command: `python experiments/brief_writer/paper_control.py fit --size full --method dpo-detector-ranked`, once the method exists. The step-875 stage ran through `paper_trainer.py`, a wrapper around Halo's `scripts/training/preference/dpo.py`, with its configuration hard-coded in `train_experiment.py` (sigmoid loss, 8e-6, one epoch, the hub snapshot as base). The new method needs a branch there that reads this recipe, starts from the merged parent and sizes the final-checkpoint check for two epochs, plus its name in `paper_collection.py`.

## Implementation

1. `detector_pairs.py` (new): builds pairs from a `draws.jsonl` and `texts.jsonl` by the rules above, writes the dataset and a digest with counts per rule. Tests: a pair never crosses briefs; the chosen margin is always lower by the gap; the word ratio holds; a brief contributes at most three pairs; a guard-failing draw is never chosen.
2. Upload round 1's dataset to the volume; fit; validate the epoch-1 and epoch-2 adapters with the [shared protocol](19-deep-detector-grpo.md#shared-protocol-for-every-direction).
3. Watch `rewards/accuracies`, `rewards/margins`, `logps/chosen` and `logps/rejected`. Both log-probabilities falling together is the stop signal for a round.
4. If round 1 passes its gate, export the adapter, generate round 2's draws, rebuild pairs, and train a fresh adapter on the merged round-1 writer.

## Gates

- **Round 1 pass:** the pooled-cut pass rate rises by at least 10 points over the parent with a positive lower bound. For scale, arm B reached 16.5% at step 256 from 1,024 draws and 39.8% at step 528 from 2,112.
- **Continue to round 2** only if round 1 passes and its gain per GPU-hour is at least half of direction A's at the same point.
- Stop and retention rules are the shared protocol's.

## Cost

Round 1: about 700 pairs of two 700-token answers over two epochs are 2 million tokens, an hour at the roughly 600 training tokens per second measured, with the reference pass and two validations on top: 2.2 GPU-hours, about $9. Round 2 generates 4,800 draws, about 3.4 million tokens. In-process generation ran at 138 tokens per second in plan 18, which would be 6.8 hours; vLLM serves batches faster, and its rate on Mini is to be measured in the first minutes before the round is committed. With training and validation a second round is $15 to $40.

## Contest fit

Halo's DPO trainer, a recipe in the repository, pairs built by a script from the writer's own outputs, and an adapter that serves in vLLM. The pairs dataset holds only generated text and public briefs, so it can be published whole. `generated_with` names the self-hosted writer.
