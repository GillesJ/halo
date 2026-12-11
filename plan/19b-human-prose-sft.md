# Direction B fine-tunes on human prose paired with generated briefs

Part of [iteration 19](19-deep-detector-grpo.md). The writer learns the likelihood of human-written text on the same task it performs at evaluation: a brief in, a finished piece out. No detector enters the loss. It runs on Halo's SFT trainer on one card, and the adapter serves in vLLM.

## Why try it

- The largest verified first-attempt drop on a strong commercial detector came from this method. Thirty GPT-4o models, each tuned on one author's excerpts paired with a generated content description, went from 97% flagged by Pangram to 3%, and expert readers' preference reversed in their favour ([Chakrabarty et al.](https://arxiv.org/abs/2510.13939) (arXiv 2025)). The limits are large: 30 samples, a closed model, a grammar pass after generation.
- Detector-ranked DPO was strongest after a human-text stage ([Rivera Soto et al.](https://arxiv.org/abs/2505.14608) (ICML 2026)), and in the 2026 task prompted register shifts beat the detector-trained entry ([UTS](https://ceur-ws.org/Vol-4283/paper102.pdf) (Galat and Rizoiu, CLEF 2026 Working Notes)) while continuations of human text drew more misses than the pooled entries, the detector-trained one among them, in an uncontrolled comparison ([PAN](https://ceur-ws.org/Vol-4283/paper386.pdf) (Bevendorff et al., CLEF 2026 Working Notes)).
- It is the only direction aimed at prose quality and at detectors we cannot train on. Over-used words look like a product of chat tuning, on indirect evidence ([Delve](https://arxiv.org/abs/2412.11385) (Juzek and Ward, COLING 2025)). Syntactic templates come from pre-training, and no source shows training removing them ([templates](https://arxiv.org/abs/2407.00211) (Shaib et al., EMNLP 2024)). Likelihood training on human text is the one signal with a detector measurement (de-slop synthesis).
- Human text mostly passes GPTTrace at the calibrated cut: 97.5% of WritingPrompts stories, 93% of LitBench stories, 87 to 93% of iteration 16's federal news releases and speeches, on which the cut was fitted ([human baseline](19-deep-detector-grpo.md#what-gpttrace-says-about-human-text)). A writer that moved most of the way to those distributions would pass more often than arm B does.

What is untested: a rank-32 attention LoRA on an open 26B MoE, mixed authors, and GPTTrace. The step-875 parent already moved toward human news text by DPO and still scores 12.19, so the gain may be small, and the direction is sized at $12 beside direction A.

## Data

Target: about 4,000 pairs, 2 million tokens, split by register. Every row keeps its source, revision, licence and author credit.

| Register | Share | Human source | Licence | Brief |
|---|---|---|---|---|
| Stories | 40% | WritingPrompts **train** stories, 250 to 700 words, one per premise | Forum posts; the release grants no right to republish them, so the public dataset carries identifiers in place of the story text ([Contest fit](#contest-fit)) | The story's own premise in the panel's wording: `Write an original short story from this premise.` plus the premise |
| Articles | 30% | English Wikinews 2006 to 2017, 250 to 700 words | CC BY 2.5 | Back-translated |
| Essays and plain-language copy | 30% | [GoHumanize](https://huggingface.co/datasets/gohumanize/gohumanize-open-humanizer-dataset/tree/cc066df21227f5fdb73b513c330181f946ce82ef) (Hugging Face dataset, CC BY 4.0) originals (629 passages left after the plan-14 split rules) and openly licensed modern prose from [Common Pile](https://proceedings.neurips.cc/paper_files/paper/2025/hash/52acc050138d6f40dad6f12f91a4ce22-Abstract-Datasets_and_Benchmarks_Track.html) (Kandpal et al., NeurIPS Datasets and Benchmarks 2025) | CC BY 4.0; per-source in Common Pile, to be read from each record | Back-translated |

Open human marketing copy with a release licence was not found. [Upworthy](https://www.nature.com/articles/s41597-021-00934-7) (Matias et al., Scientific Data 2021) is headlines only, below the 150-word floor. The copy register is therefore trained by transfer and measured on the copy panel.

Rules:

1. **Screens.** Every premise and passage passes `shade_pool.py`'s screens against the sealed panel, the validation briefs and the development and holdout suites. WritingPrompts validation and test rows are excluded by split. GoHumanize's test file stays untouched.
2. **Excerpts.** Whole pieces where they fit 250 to 700 words; otherwise a passage cut at paragraph boundaries. Formatting is normalized as in the detector's own normalizer, with typography folded.
3. **Back-translation.** The parent writer, served by vLLM, reads each article or essay and writes a two-to-four-sentence assignment that states the topic, the facts to cover and a target length, without quoting the text or describing its style. Chakrabarty et al. call this instruction back-translation. The generator is recorded for the manifest as `self-hosted vLLM: thinkingmachines/Inkling-2-Mini`.
4. **Detector reading of the targets.** Score every target locally with GPTTrace (free). Report the distribution per source and drop targets above 9.279: 2.5% of WritingPrompts stories on the measured sample, with Wikinews and the GoHumanize originals unmeasured. No other step of this direction reads a detector.
5. **Retention rows.** Add 400 rows (10%) of the parent's own answers to non-writing prompts from UltraChat's training split, so the adapter sees ordinary assistant turns. [SDFT](https://arxiv.org/abs/2402.13669) (Yang et al., arXiv 2024) found forgetting falls as more targets are in the model's own voice; rehearsal on unrelated prompts is our extension of it.
6. **Row format.** `{"messages": [{"role": "user", "content": brief}, {"role": "assistant", "content": text}], "effort": "low"}`, the convention of the step-875 rows, which `train_experiment.py` builds.

## Recipe

`experiments/brief_writer/recipes/inkling2-mini-sft-human-prose.yaml`, from `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`:

```yaml
model_name_or_path: /mnt/results/training-v1/full/dpo-pedrotti/merged
pad_token: "<|endoftext|>"
moe_balancing: none
use_peft: true
lora_r: 32
lora_alpha: 64
lora_dropout: 0.0
lora_target_modules: '.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear'
dataset: /mnt/results/iteration-19b/sft-dataset
conversation_field: messages
assistant_message_template: "<|message_model|>"
reasoning_effort_field: effort
test_size: 0.02
packing: false
max_length: 2048
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
gradient_checkpointing: true
learning_rate: 1.0e-04
lr_scheduler_type: cosine
warmup_steps: 16
num_train_epochs: 2.0
save_strategy: steps
save_steps: 50
eval_strategy: steps
eval_steps: 50
logging_steps: 1
seed: 17
data_seed: 17
bf16: true
report_to: none
output_dir: /mnt/results/iteration-19b/checkpoints
```

Command, in the Halo image on one RTX PRO 6000: `python scripts/training/sft.py experiments/brief_writer/recipes/inkling2-mini-sft-human-prose.yaml`. About 500 optimizer steps. Chakrabarty et al. trained three epochs, one for the four largest corpora, and reader preference did not depend on corpus size; the learning rate is Halo's Mini LoRA default.

## Implementation

1. `human_prose_pairs.py` (new, beside `published_pairs.py`): reads the three sources at pinned revisions, applies the screens and length rules, writes `targets.jsonl` and a digest file.
2. Score the targets locally with `human_baseline.py`'s scorer; write the per-source table.
3. `modal_shade_online.py`: a `back_translate` function on the vLLM image, one request per article or essay, temperature 0.3, 200 new tokens. About 2,400 requests.
4. Build the dataset, upload it to the volume, and run the recipe through `paper_control.py`'s fit path under a new method name `sft-human-prose`. That needs a new branch in both files: `paper_control.py --method` accepts only the DPO methods, and `train_experiment.py` launches `scripts/training/sft.py` only for its literal `sft` method with a hard-coded one-epoch configuration and the hub snapshot as base. The branch reads the recipe, starts from the merged parent and sizes its final-checkpoint check for two epochs.
5. Validate checkpoints at epochs 1 and 2 through the existing export and vLLM path, with the [shared protocol](19-deep-detector-grpo.md#shared-protocol-for-every-direction).
6. Tests: a screen test that a planted panel premise is refused; a row-format test against Mini's chat template; a digest test that the dataset on the volume matches the local build.

## Gates

- **Pass:** the pooled-cut pass rate rises by at least 10 points over the parent with a positive lower bound, the held-out detectors do not fall, and IFEval stays within two points. The bar is lower than direction A's because nothing here was optimized against GPTTrace.
- **Memorization:** the longest common substring between any validation answer and any training target stays under 50 words, and ROUGE-L against the nearest target under 0.5. A failure stops the direction.
- **Reasoning:** the mean reasoning-token count at validation stays above half the parent's. Answer-only targets could teach the writer to skip its reasoning block; the step-875 stage did not.
- **If it passes,** its merged writer becomes the start for direction A's reward (33 generation batches). If it fails on GPTTrace but improves the held-out detectors or the critic, it is reported as a separate finding and A continues from step 875.

## Cost

Back-translation about 20 minutes, training about 1.8 hours at the roughly 600 training tokens per second measured in plan 18 and the step-875 stage, two validations about 45 minutes: 2.9 GPU-hours, about $12.

## Contest fit

Trained with Halo's own SFT trainer and a recipe in the repository. The dataset is built from open sources by a script, so the full training set can go to Hugging Face with attribution. The WritingPrompts slice is the exception. The participant decided on December 7 that the public dataset carries identifiers for it and the build script restores the text:

- Each story row holds the split, the line number in the pinned archive (`transfer_holdout.ARCHIVE`, checked by its sha256), the sha256 of the story text after normalization, and its word count. The story text and the premise are left out.
- `human_prose_pairs.py rebuild` downloads the archive, fills in every story row and refuses a row whose hash differs, so a rebuilt set is byte-identical to the one trained on. A CPU test plants a changed story and expects the refusal.
- Every other row (articles, essays, retention rows, generated briefs) is published whole.

The risk is in the rules: the manifest's `finetune.dataset` asks where the full training dataset is, and the judges check training data against the eval for exact and near duplicates ([AGENTS.md → Post-training tracks](../AGENTS.md#post-training-tracks)). They would have to run the rebuild to check the story rows, and may read an identifier-only slice as incomplete. The dataset card and `SUBMISSION.md` state the slice's form and the rebuild command. If that reading is not acceptable, the slice is replaced by public-domain fiction from Common Pile, whose older register is the cost.
