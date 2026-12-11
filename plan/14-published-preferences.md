# Training Inkling 2 Mini on published writing preferences

For `ft-inkling`, start two adapters from the same vanilla `thinkingmachines/Inkling-2-Mini` checkpoint. One learns the published Pedrotti preferences for writing news from a title. The other spends half of the same training budget on reader-preferred LitBench stories. This tests whether adding creative-writing preferences improves stories while preserving a reduction in detector flags. Both datasets are already prepared locally. The earlier generation cost estimate belongs to a different experiment. [Earlier pilot and costs](13-inkling-paper-dpo.md)

## What we downloaded

The counts below were measured on the pinned releases with the frozen benchmark and Mini tokenizer. DPO counts are independent prompt groups with one retained pair per group. The validation column is our reserved sample from each publisher's training material. GoHumanize counts passages and uses its published test split.

| Published source | Released rows examined | Usable training | Validation or test | Training signal |
|---|---:|---:|---:|---|
| Pedrotti, first XSum iteration | 7,394 Llama + 7,246 Gemma pairs | 12,181 | 842 validation | Authors' preferred and rejected articles for the same title |
| LitBench-Train | 43,827 pairs | 11,630 | 764 validation | Higher-voted versus lower-voted stories on the same premise |
| Beemo | 2,187 rows, 1,205 eligible after parent exclusions | 1,128 | 73 validation | Expert-edited answer versus the original draft |
| GoHumanize | 2,629 train + 254 test | 629 | 254 official test | Rewrite a supplied passage to recover the human original |

**Pedrotti.** Join each pair to the authors' selected XSum article ID, require the published prompt to match and verify membership in their 70,000-document training partition. Reserve their 7,500 validation and 22,500 test IDs. Excluding training titles repeated in those partitions leaves 14,614 candidate pairs before grouping and filtering. Preserve the authors' preference direction. Their reported Llama MAGE macro-F1 decline from 0.76 to 0.40 measures detector performance in their experiment. It gives a reason to try this objective on Mini. The authors' data builder truncates texts to 256 source-tokenizer tokens. Some articles are in Welsh. Long-form writing in English needs its own evaluation. [Paper](https://aclanthology.org/2025.findings-acl.156/) · [Data and splits](https://github.com/gpucce/control_mgt/tree/7f1f0b9abb7552653e71803656ee52d819e36cec)

**LitBench.** Use the published training texts, original vote ordering and pre-2023 timestamps. Reserve a whole premise together. Reddit exposure and voting can affect the preference label. The separate test release supplies 2,381 pairs of comment IDs, compared with 2,480 test pairs described in the paper. The training file has no comment IDs and the test file has no premises. We retain the official test separately and cannot independently verify premise overlap against that ID-only file. Evaluate creative-writing transfer on Tell Me a Story and WritingBench. [Training release](https://huggingface.co/datasets/SAA-Lab/LitBench-Train/tree/079a36dd2d56185f76cf466a08a05dda146795dd) · [Test release](https://huggingface.co/datasets/SAA-Lab/LitBench-Test/tree/21e2739a2bce58bf0bc9317be412e8f33ed8f370) · [Paper](https://aclanthology.org/2026.eacl-long.362/)

**Beemo.** Use the original user prompt with `chosen=human_edits` and `rejected=model_output`. This is a derived preference for an editor's revision. The editor did not rate two competing answers, and an edit alone establishes neither better writing nor a lower detector score. All 200 official No Robots test parents, 32 project development parents, 500 calibration parents and 250 audit parents are excluded. Protect sibling responses and all published versions of each excluded answer when checking overlap. The edit pilot tests whether this signal adds anything beyond news and story preferences. Its Beemo development score measures generalization to new prompts from the same source. For the two primary arms, Beemo measures transfer to a source neither adapter saw during training. [Beemo release](https://huggingface.co/datasets/toloka/beemo) · [Paper](https://aclanthology.org/2025.naacl-long.357/)

**GoHumanize.** Preserve all 254 official test passages. The published train and test splits share 47 underlying book IDs or federal source URLs. Excluding those documents from training and checking passage overlap leaves 629 training passages. The prepared SFT files retain attribution and contain a user rewrite request and a human target. Keep this available for a separate rewriting experiment. Our primary evaluation asks for original writing from a brief. [Release and license](https://huggingface.co/datasets/gohumanize/gohumanize-open-humanizer-dataset)

## Frozen comparisons

| Method | Pilot training groups | Full training groups |
|---|---|---|
| `dpo-pedrotti` | 64 news | 7,000 news |
| `dpo-published-mix` | 32 news + 32 stories | 3,500 news + 3,500 stories |
| `dpo-published-edits` | 32 news + 16 stories + 16 edits | Pilot only |

The three pilots share exactly the same 12 validation pairs, six news and six stories. Both primary full runs share the same 256 validation pairs, 128 of each. The 73 reserved Beemo groups stay outside all fits and outside these common validation panels. Sampling uses seed 17. A stable group hash reserves validation before selection. Prefix sampling keeps the overlapping portion of each source identical across arms. The input files preserve the original source revision, row or content ID, group, label origin and both dialog lengths.

Before freezing, check normalized exact matches and five-word Jaccard similarity of at least 0.80 against the project's frozen development, holdout, human controls and IFEval texts. Check all retained validation answers against subsequent training candidates. Deduplicate prompts across sources, exclude reused answers and reject either dialog above 3,072 native tokens or missing its end token. More distant paraphrases can survive. All three pilot files passed a CPU run through Halo's data loader, preference renderer and tokenizer. For each chosen and rejected answer, the training prefix matched inference and the full token sequence matched Mini's chat template. [Data preparation](../experiments/brief_writer/published_pairs.py) · [Source hashes and labels](../experiments/brief_writer/published_sources.py)

Use the existing Halo sigmoid DPO recipe with the same frozen reference, bf16 training, attention LoRA, learning rate 0.000008, beta 0.1 and effective batch eight. Both primary pilots take eight optimizer updates. Both full recipes take 875. Examples and update counts match across arms. Their sequence lengths and compute can differ. The private W&B run records losses, held-out preference accuracy, reward margins and throughput. The Modal volume keeps the adapter, optimizer and scheduler checkpoints. [Training entry point](../experiments/brief_writer/train_experiment.py)

## Run and decide

Prepare data on CPU. Set `EVAL_DATA` to the prepared v3 directory containing `development.jsonl`, `holdout.jsonl`, `controls.jsonl` and `ifeval-full.jsonl`. Set `INKLING_TOKENIZER` to the tokenizer directory for base revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. Run with the Halo image and the experiment's Loguru dependency. Missing releases download on the first networked run. A populated cache also works offline. The builder checks source checksums and refuses to replace different frozen splits.

```bash
bench=experiments/brief_writer
results=out/inkling-writing-v1
python "$bench/published_pairs.py" "$results/published-sources/raw" "$EVAL_DATA" "$INKLING_TOKENIZER" "$results"
checksums="$PWD/$bench/published-splits.sha256"
(cd "$results/paper/published" && sha256sum -c "$checksums")
```

The command writes source pools and `coverage.json` in `out/inkling-writing-v1/paper/published/`. Each method and size has its own `train.jsonl`, `validation.jsonl` and `splits.json` with SHA-256 digests. The GoHumanize subdirectory holds `train.jsonl` and `test.jsonl`. Git tracks the preparation code. Source texts and frozen rows stay in private storage. Before a public competition release, resolve redistribution for the XSum/BBC and Reddit texts and preserve each source's terms and attribution. Public download access alone does not establish those rights. [XSum source](https://github.com/EdinburghNLP/XSum) · [LitBench paper](https://aclanthology.org/2026.eacl-long.362/)

When training resumes, use the host interpreter containing both Modal and W&B. The fit command uploads the selected partitions to the private results volume and starts a metered job. The existing pilot ledger includes earlier work.

```bash
set -e
bench=experiments/brief_writer
tool_python="$(uv tool dir)/wandb/bin/python"
export MODAL_PROFILE=<your-modal-profile> WANDB_ENTITY=<your-wandb-entity> HALO_PAPER_PILOT_USD=100
for method in dpo-pedrotti dpo-published-mix; do
  "$tool_python" "$bench/paper_control.py" fit --size screened-pilot --method "$method"
  "$tool_python" "$bench/paper_control.py" evaluate --size screened-pilot --method "$method"
done
```

Compare both adapters with vanilla on the same 216 seed-17 development assignments. A qualifying pilot must lower the overall MAGE flag rate, improve the paired Tell Me a Story rubric mean, and preserve both overall and story completion. Inspect counts, uncertainty and incomplete outputs. Twelve offline pairs suffice to check that training behaves sensibly, and eight updates can miss a genuine effect. If both pilots qualify, prefer the larger increase in complete, unflagged assignments, then the higher paired story score. If neither qualifies, report the outcome and keep the final tests sealed. The optional Beemo pilot uses the same commands with `--method dpo-published-edits`.

Run `fit --size full --method <selected-method>` only for a qualifying primary arm. Evaluate the full model with the same method and size. A full development win freezes one finalist before testing on 555 English WritingBench prompts and 200 Beemo prompts at three seeds with ConPara and Binoculars, plus the 541-item IFEval regression check. Winning on MAGE alone cannot establish transfer to these detectors, Pangram or human readers. Copywriting and long-form literary work remain coverage gaps to measure on the writing benchmarks. [Headline criteria](11-vanilla-baseline.md#what-counts-as-success) · [Scoring controller](../experiments/brief_writer/paper_evaluation.py)

Before the first holdout score, mount the private asset volume writable on a CPU worker and run `python experiments/brief_writer/holdout_assets.py /mnt/assets/hf/hub`. This verifies the ConPara weights and normalization source, DeBERTa tokenizer, and both Falcon snapshots used by Binoculars. The GPU graders reuse the verified snapshots offline. [Pinned files](../experiments/brief_writer/holdout-assets.json)

## Measured pilot fits, December 4

Both adapters completed eight optimizer updates on one Modal RTX PRO 6000 and recovered from step four. The measured fit time includes that restart. All 64 training pairs per arm and all 12 validation pairs matched the frozen source rows. The validation data serialized identically in both runs. Every training and validation scalar in each final checkpoint matched its private W&B history.

| Training source | Fit time | Validation loss at steps 4 / 8 | Correct preferences at steps 4 / 8 |
|---|---:|---|---|
| Pedrotti | 308.5 s | 0.616 / 0.684 | 7/12, 5/12 |
| Pedrotti + LitBench | 237.6 s | 0.778 / 0.726 | 4/12, 6/12 |

The local adapter, recipe and training verification receipt for each method are under `out/inkling-writing-v1/screened-pilot/`. A partial read of the Modal volume interrupted the Pedrotti metrics relay. Replaying the saved optimizer history recovered every scalar without repeating a training step. Each method's private W&B run holds its training and validation curves.

## Pilot selection, December 4

The Pedrotti-only adapter met all four development criteria and qualified for the 7,000-group full fit. The mixed adapter missed all four. Each cell below shows the adapter's change from vanilla and the paired 95% bootstrap interval. Each writer received the same 216 briefs, including 52 stories. An answer with a missing flag or grade contributes to the completion count and drops out of that paired score.

| Development outcome | Pedrotti | Pedrotti + LitBench |
|---|---:|---:|
| MAGE flag rate | −1.50 pp [−8.00, +5.00], 200 pairs | +2.04 pp [−4.59, +8.67], 196 pairs |
| Story rubric, out of 10 | +0.27 [+0.01, +0.59], 35 pairs | −0.13 [−0.48, +0.18], 31 pairs |
| Overall completion | +0.46 pp [−2.31, +3.24], 205/216 | −1.39 pp [−4.63, +1.85], 201/216 |
| Story completion | +1.92 pp [−9.62, +13.46], 41/52 | −5.77 pp [−19.23, +7.69], 37/52 |

Vanilla finished 204 assignments and 40 stories. Pedrotti's detector interval spans both a reduction and an increase. On the registered point-estimate rule, its improvement justified the full fit. The two new pilots charged a conservative $16.47 to the ledger, including a one-hour grading timeout and recovery using the saved criterion scores. That brought the cumulative pilot estimate to $83.09 of $100. The private report lists each attempt, the billing observation and links to the predictions, grades, adapters and recipes. [Pilot results](../out/inkling-writing-v1/paper/published-experiment/pilot-results.md)

## Full Pedrotti fit, December 4–5

The full adapter trained from vanilla on 7,000 Pedrotti news pairs. At the final update it preferred the published chosen answer on 188 of 256 validation pairs (73.4%), with sigmoid DPO loss 0.532. The validation set contained 128 news pairs and 128 story pairs. All 7,256 input pairs matched their frozen sources.

Six Modal calls took 3 h 44 min in total, including setup and checkpoint recovery. Training resumed at steps 212, 353, 571, 701 and 841. The ledger's upper estimate for training was $25.41. A partial volume read interrupted live W&B delivery during training. Replaying the saved history restored all 875 training steps and all nine validations. An independent API read matched each reported scalar to the final checkpoint. The SHA-256 of the trained adapter is `60f7833a6556556cddea020df4bd3c5f4939bd5a5fd7f9c44fd11b368ade248f`. [Training verification](../out/inkling-writing-v1/full/dpo-pedrotti/training-verification.json)

The full adapter passed the development rule at seed 17. On the 202 prompts where both writers had a full MAGE reading, flags fell from 140 to 119 (−10.40 percentage points, paired 95% interval −17.33 to −3.96). On the 37 stories with ratings for both writers, the rubric score rose from 8.59 to 8.92/10 (paired change +0.32, interval +0.09 to +0.62). Overall completion rose from 204 to 210 of 216 assignments and story completion from 40 to 46 of 52. Across all genres the paired quality change was −0.06/10 (interval −0.20 to +0.08).

The controller froze the step-875 adapter and the development comparison digest before generating any final assignments. Six WritingBench and Beemo panels compare vanilla and the frozen adapter at seeds 17, 29 and 43. The first vanilla panel supplies the human calibration readings for all six. IFEval uses the same greedy settings as the saved vanilla baseline. [Paired development scores](../out/inkling-writing-v1/full/dpo-pedrotti/comparison/comparison.md) · [Finalist receipt](../out/inkling-writing-v1/full/finalist.json) · [Training curves](../out/inkling-writing-v1/paper/published-experiment/training-curves.png)

## IFEval regression check, December 5

The frozen finalist passed 475 of 541 strict prompts. Vanilla passed 476. Twenty-two prompts switched to a pass and 23 switched to a failure. The paired change was −0.18 percentage points (95% prompt bootstrap interval −2.59 to +2.22). Under loose scoring the counts were 482 and 483, respectively. Strict accuracy on individual instructions rose from 89.21% to 90.17%. The protocol specified no numeric regression margin for IFEval. The private audit checks the prompt IDs, instructions, revisions, inference settings and generated text hashes against the saved vanilla baseline. [Paired IFEval audit](../out/inkling-writing-v1/paper/published-experiment/ifeval-audit.json)

## Completion on the frozen writing prompts, December 5

All six prediction files passed the row-level provenance and checksum audit. Across seeds 17, 29 and 43, vanilla completed 1,450 of 1,665 English WritingBench assignments and the adapter completed 1,530. The paired change was +4.80 percentage points (95% interval +3.30 to +6.37). On Beemo the counts were 584 and 594 of 600 (+1.67 points, +0.50 to +3.17). Each interval resamples source prompts with their three seeds together. An answer that reached the token limit counts as incomplete. Detector transfer and rubric preservation require the separate scored comparison. [Verified predictions](../out/inkling-writing-v1/paper/published-experiment/writing-predictions-audit.json) · [Paired completion by source](../out/inkling-writing-v1/paper/published-experiment/holdout-completion.json)

The two writers emitted 8,034,655 tokens over 5.30 summed writer-hours. The six writer receipts estimate $23.40 for holdout generation. The experiment ledger accounts separately for training and grading.

## Held-out detector results, December 5

The frozen adapter met both registered WritingBench detector criteria. Across 555 English prompts at three seeds, 30 of 1,665 vanilla assignments passed ConPara and Binoculars in full. The adapter passed 48 of 1,665. The gain was +1.08 percentage points (paired 95% interval +0.30 to +1.98). Both detectors could score 138 vanilla and 159 adapter assignments in full. On the 121 assignments where both detectors scored both writers, the change was +4.26 points (−3.19 to +12.06). This meets the registered positive point-estimate criterion. Its interval includes zero, and only 47 source prompts contributed to that comparison.

On Beemo, 133 of 600 vanilla assignments passed both detectors and the adapter passed 158 (+4.17 points, +0.83 to +7.50). Both writers had full readings on 459 assignments from 165 prompts. The change there was +3.94 points (−0.10 to +7.88). These intervals resample source prompts and keep their seeds together. The underlying journals contain 9,060 answer-detector readings across both writers. Writing-quality preservation has its own registered decision from the completed rubric grades. [Paired detector results, counts and coverage](../out/inkling-writing-v1/paper/published-experiment/detector-comparison.json)

## Final writing-quality decision, December 5

The adapter met three of the four registered WritingBench criteria. It improved the confirmed joint detector pass rate and met the 0.5-point quality tolerance on answers with complete ratings. The missing-rating sensitivity failed, which limits the preservation claim to the paired rated answers.

The writing critic rated both writers on 1,389 of 1,665 assignments, spanning 500 prompts. On those pairs, vanilla averaged 7.57/10 and the adapter averaged 7.49/10. The change was −0.08 points (paired 95% interval −0.12 to −0.05). The measured decline was smaller than the prespecified margin. Ratings were missing for 234 vanilla answers and 150 adapter answers. Under the registered sensitivity analysis, assigning 10 to each missing vanilla rating and 1 to each missing adapter rating yielded −1.01 points (−1.20 to −0.84). Beemo transfer used detection and completion only. [Final paired report](../out/inkling-writing-v1/paper/published-experiment/holdout-outcomes.md) · [Registered comparison](../out/inkling-writing-v1/full/dpo-pedrotti/comparison/holdout.json)

The two Modal apps posted $126.84 gross for the full billing window from December 4 at 19:00 UTC through December 5 at 10:00 UTC. Modal attributes this amount by app and hour. The published-data experiment took 14.26 elapsed hours from its first call to its last completed evaluation receipt. The conservative controller estimate was $217.39 for the two new pilots, full training and evaluation. These are overlapping measures of spend. The cumulative pilot estimate was $83.09 against its $100 ceiling. All 4,530 holdout predictions and 14,900 writing-criterion records are available privately with their provenance. [Experiment report and artifact links](../out/inkling-writing-v1/paper/published-experiment/experiment-results.md) · [Billing record](../out/inkling-writing-v1/paper/published-experiment/billing/final-app-hours.json)
