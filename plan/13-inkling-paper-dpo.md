# Inkling 2 Mini preference training with generated pairs

The [published-data experiment](14-published-preferences.md) supersedes this collection schedule and the proposed length-adjusted follow-up. This page preserves the original recipe, its cost estimates and its measured pilot results.

The `ft-inkling` experiment starts from the released `thinkingmachines/Inkling-2-Mini` at `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. Its target is a lower detector flag rate at equal or better writing quality. Pedrotti et al. trained with 7,394 Llama and 7,246 Gemma XSum preference pairs in their first iteration. The human judgments differed by model. Our four writing genres, Inkling checkpoint and pair selection change the experiment. Seven thousand pairs sets a comparable scale. Only the paired evaluations can establish transfer. [Study and appendix](https://aclanthology.org/2025.findings-acl.156.pdf)

## What goes into training

Start with each publisher's training split. Freeze the original prompt, source row, split, Hub revision and group ID before generating. Remove exact and near matches to existing training groups, evaluation prompts and human controls. The prepared files retain the visible answers, seeds, detector readings and editorial grades. The generation and grading journals make each batch recoverable.

| Independent briefs after screening on the host | Creative | Article | Copy | Explanation |
|---|---:|---:|---:|---:|
| SmolTalk, 409,537 original rows | 17,096 | 2,316 | 1,022 | 11,678 |
| Marketing Instruct and MarkeTeam, 364,352 original rows, article and copy intake | — | 201 | 2,891 | — |
| Project briefs built from ESCI product facts and archived English Wikinews reporting | — | 11,618 | 31,501 | — |
| UltraChat, 463,897 original rows, ordinary intake | 35,779 | 18,716 | 11,069 | 16,343 |
| UltraChat groups reserved before sampling, excluded from the ordinary intake | 64 | 64 | 64 | 64 |
| Additional UltraChat how/why and comparison questions, disjoint from all earlier pools | — | — | — | 11,743 |
| WritingPrompts premises and English Wikipedia leads after cross-source and held-out exclusions | 54,814 | 87,492 | — | 29,071 |
| Target accepted training pairs | 1,750 | 1,750 | 1,750 | 1,750 |
| Target accepted validation pairs | 64 | 64 | 64 | 64 |

The marketing intake uses the original prompt column from Marketing Instruct and the user input column from MarkeTeam. The counts above exclude duplicates across both sources and SmolTalk. A topic or genre match can still be advice about writing rather than a request for the finished piece. Audit the accepted examples when interpreting any genre claim. [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk/tree/5feaf2fd3ffca7c237fc38d1861bc30365d48ffa) · [Marketing Instruct](https://huggingface.co/datasets/suehuynh/marketing-instruct-4k/tree/7a46ef57d52954334f28df0a7b78f0d855bf6f14) · [MarkeTeam](https://huggingface.co/datasets/marketeam/marketing_user_prompts_unfiltered/tree/b47344e90049d869378732a48aeb64e077cf5edd)

Sample two visible answers from vanilla Mini at seeds 17 and 29. Both must finish, fall inside the length limits and pass the text checks. The preferred draft must score at least one logit lower on the development detector MAGE. The independent WritingBench critic grades each answer on prose and fulfillment with the detector scores hidden. The preferred answer must score at least 8/10 on both, win on fulfillment and match or win on prose. Randomize which side the critic sees first. Record the judge revision and per-answer grades. These are machine preferences. Keep earlier published human votes identifiable. [Writer and selection protocol](12-general-writing-experiment.md) · [WritingBench critic](https://huggingface.co/AQuarterMile/WritingBench-Critic-Model-Qwen-7B)

The third intake changes the source of the briefs. One US product from the first ESCI train shard supplies one set of product facts. One English Wikinews page from the publisher’s 2006–2017 annual partitions supplies one news brief. The year, page and revision stay on the row. The quarterly and monthly files repeat the annual material. Both candidates are new Inkling drafts. The common instructions and the narrow subject domains limit what these examples tell us about marketing and journalism in general. [ESCI source](https://github.com/amazon-science/esci-data) · [Product partitions](https://huggingface.co/datasets/milistu/amazon-esci-data/tree/385abcc98a42982605a5785943eacbb1b43c1cfa/products) · [Wikinews partitions](https://huggingface.co/datasets/malteos/wikinews/tree/b4c2ec3857fcac203c40b8d61586e934ed07c128/en)

Measure acceptance separately on 256 briefs per primary genre and calibrate each new source before extrapolating its contribution. In the first four ordinary pools (SmolTalk, marketing, ESCI/Wikinews and UltraChat), 1,814 accepted groups per genre would require 3.4% of creative briefs, 5.5% of article briefs, 3.9% of copy briefs and 6.5% of explanations. The stable validation assignment and native 3,072-token limit further affect usable counts. The earlier published and editorial screen produced 72 distinct pairs across four genres, four of them copywriting.

Each source group contributes at most one pair. Reserve validation from newly screened groups by a seeded hash before fitting. Previously used groups stay in training. Freeze both split files with their hashes and measure chosen-longer and chosen-shorter coverage. The complete fit needs 7,000 distinct training groups and 256 independent validation groups. Training reads the two frozen splits through Halo.

The first 256 copy briefs produced 14 accepted pairs, all previously assigned to training. For the training pilot, read the prompt and prompt ID from the published UltraChat `train_sft` and `train_gen` splits. Before generating either answer, take up to 64 already-reserved groups per genre from the decontaminated intake. Collect them in one mixed batch and exclude them from the general UltraChat inventory. This gives validation examples a chance to qualify under the same rules without changing a group's split. This targeted batch does not enter the estimate of acceptance on ordinary prompts. [UltraChat training files](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a/data)

The four original SmolTalk batches produced 2,048 drafts. The vLLM batches took 36 minutes and 31 seconds in total across the writers, excluding model loading, queue time and grading. The final column includes the 72 previously accepted training examples. The native tokenizer and the benchmark overlap checks retained all 138 screened groups. The counts measure data yield before fine-tuning.

| Genre (256 assignments each) | Both answers finished | Passed detector and text checks | Also passed both writing checks | Eligible train / validation |
|---|---:|---:|---:|---:|
| Creative | 255 | 143 | 20 | 49 / 2 |
| Article | 251 | 124 | 15 | 18 / 2 |
| Copy | 254 | 130 | 14 | 18 / 0 |
| Explanation | 254 | 141 | 17 | 47 / 2 |

Manual inspection of the training briefs found a VBA task in the article bucket and a C++ letter-counting exercise in copy. The full experiment now requires the opening instruction to ask for the assigned written form or a direct explanation. This additional check reads only the training prompt. It also excludes some genuine requests that state the assignment later. Applied to the original 256-brief samples, 8 creative, 2 article, 1 copy and 9 explanation pairs qualify for full training. The pilot table above records the original screen. Full collection packs eligible unseen briefs into batches of up to 256 before paying for generation. The original source groups, split hashes and editorial grades are retained.

The additional story pool uses premises from the first WritingPrompts training shard. It excludes exact and near matches to every prompt in the publisher's validation and test files and never reads the story column. The nonfiction pool uses titles and short background passages from the first English Wikipedia training shard. A fixed page hash assigns each topic to one genre. The 54,814 story premises and 116,563 nonfiction pages are available prompts. Measure the combined detector and writing preference yield on each sampled genre before counting its projected contribution. [WritingPrompts paper](https://aclanthology.org/P18-1082/) · [WritingPrompts splits](https://huggingface.co/datasets/euclaise/writingprompts/tree/35f0aa359452ba8147b34d925684fccee26679cc/data) · [Wikipedia snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en)

## Completed calibration and production estimate

On December 4 the critic and detector accepted 12 of 256 WritingPrompts premises, 9 of 256 Wikipedia article briefs, 17 of 256 Wikipedia explanations and 6 of 256 new UltraChat questions. The earlier product sample supplied 18 of 256 copywriting pairs. Applying the native token limit and overlap checks to all collected sources left the following independent groups. Each branch of the forecast uses the actual hash-based split membership of its remaining briefs.

The supplemental UltraChat copy calibration generated 512 drafts for 256 frozen briefs. MAGE and the text checks passed 77 pairs to the blinded critic, who accepted nine. Among the 171 direct copywriting requests, 48 reached the critic and six qualified. The native token and overlap checks kept all six. Their original group hashes put all six in training. Writer, detector and critic calls took 867, 515 and 144 seconds, respectively, including startup. The conservative ledger counted $3.16 with the yield refresh, bringing the additional pilot total to $66.62 of $100. The private Modal billing API reports charges by app and hour.

| Genre | Verified training | Verified validation | Estimated additional briefs | Estimated writer generation hours |
|---|---:|---:|---:|---:|
| Creative | 49 | 4 | 35,696 | 28.0 |
| Article | 21 | 3 | 57,536 | 43.7 |
| Copy | 23 | 4 | 29,900 | 17.7 |
| Explanation | 45 | 6 | 32,285 | 15.7 |

The source files hold 138 verified training pairs and 17 validation pairs across the four genres. The frozen target requires 7,000 and 256. UltraChat adds 7,066 remaining direct copywriting briefs to the earlier 31,295. In 50,000 simulations, the share that filled both copy quotas rose from 78.3% to 91.9%. At inventory exhaustion, the 5th, 50th and 95th percentiles are 1,655, 2,359 and 3,229 screened training pairs, before final overlap and token filters. This measures the supply of pairs under the sampled yields. The writer's performance requires a separate evaluation.

The registered source schedule now projects 155,417 further briefs, 310,834 drafts and 610 batches. Mixing in the lower-yield UltraChat copy source adds about 3.5 writer generation hours to the earlier forecast. The new estimate includes 105.07 writer generation hours and 212.29 combined writer and critic call hours including queues. In the private application's two completed billing intervals (12:00–14:00 UTC), total charges divided by client-observed GPU-call hours were $3.13 and $2.69 per hour. Applying those rates gives roughly $570–$665 for collection at a similar workload mix. The more conservative per-batch allowance, including extra startup time for each call, totals $2,128. These figures exclude fitting and benchmark evaluation. The host records the forecast in `paper/collection-forecast.json` and the measured counts in `paper/verified-coverage/coverage.json` under the private results directory. [Modal resource rates](https://modal.com/pricing)

Before the supplemental UltraChat copy calibration, I also sorted each genre's frozen batches by estimated writer seconds per accepted pair. For each source this is the measured generation seconds per assigned brief times the number of direct requests in its calibration divided by the number accepted. With that earlier inventory, this ordering projected 139,832 more briefs and 82.20 writer hours (about $279 for generation alone). It would concentrate training on the fastest sources. The production estimate above uses the registered mixed-source schedule.

## Rebuild the input inventories

Run the CPU builders in the Halo image with the source files mounted read-only and the results directory writable. The source links above identify each revision. Each loader checks its input file hashes. In the commands below, `src` contains directories named `smol-magpie-ultra`, `wikinews-en`, `ultrachat` and `writingprompts` with the original published filenames. The individual CSV and Parquet arguments can use local filenames. Set `benchmark` to the directory containing the frozen development, holdout, human controls and full IFEval assignment files. Set `results` to the private experiment directory containing the prior policy draws and human-preference intake. [Earlier data preparation](12-general-writing-experiment.md)

```bash
bench=experiments/brief_writer
python "$bench/paper_data.py" "$src/smol-magpie-ultra" "$benchmark" "$results" "$results/paper/intake"
python "$bench/paper_data.py" "$src" "$benchmark" "$results" "$results/paper/marketing" \
  --marketing-csv "$src/marketing-instruct.csv" "$src/marketeam.csv"
python "$bench/grounded_briefs.py" "$src/esci-products-train-0.parquet" "$src/wikinews-en" "$benchmark" "$results"
python "$bench/ultrachat_briefs.py" "$src/ultrachat" "$benchmark" "$results"
python "$bench/ultrachat_briefs.py" "$src/ultrachat" "$benchmark" "$results" --questions
python "$bench/topic_briefs.py" "$src/wikipedia-en-train-0.parquet" "$src/writingprompts" "$benchmark" "$results"
```

## Training, monitoring and recovery

Use Halo sigmoid DPO with a frozen reference, bf16 training, rank-16 attention LoRA, alpha 32, a learning rate of 0.000008, beta 0.1 and a cosine schedule. One pass with effective batch 8 yields 875 optimizer updates. Warm up for 27 steps, save every 50 and validate every 100 and at the final step. Keep the two newest checkpoints with optimizer and scheduler state. The pilot uses 16 training pairs and four validation pairs and restarts from optimizer step 2 before completing step 4.

Run the host tools outside the Halo CUDA environment. This avoids compiling causal-conv1d on the host. Both SDKs must be available to the same interpreter for live monitoring.

```bash
uv tool install --python 3.12 --with 'modal==1.7.0' 'wandb==0.25.1'
export MODAL_PROFILE=<your-modal-profile> WANDB_ENTITY=<your-wandb-entity> HALO_PAPER_PILOT_USD=100
tool_python="$(uv tool dir)/wandb/bin/python"
bench=experiments/brief_writer
export PYTHONPATH="$bench"
modal deploy -e main "$bench/modal_train.py"
modal deploy -e main "$bench/modal_paper.py"
for genre in creative article copy explanatory; do
  "$tool_python" "$bench/paper_control.py" collect --genre "$genre" || break
done
"$tool_python" "$bench/paper_control.py" collect --intake reserved --genre mixed
"$tool_python" "$bench/paper_control.py" yield-report
"$tool_python" "$bench/paper_control.py" freeze --size pilot
"$tool_python" "$bench/paper_control.py" fit --size pilot --method dpo-paper
```

The controller records the Modal call ID and reserves the worst-case cost on the host before dispatch. Rerunning the same stage reattaches or returns its saved receipt. Use `--retry` after correcting a confirmed terminal failure. A reservation covers queue and startup uncertainty and can exceed the invoice. The additional $100 applies to these pilots and their retries. Inspect the call receipts under `out/inkling-writing-v1/paper/calls/` and the workspace billing dashboard for actual charges.

The host verifies private W&B project access before the fit. It streams loss, held-out preference loss, reward margins, accuracy, gradient norm, learning rate and token throughput from the Modal volume. W&B gets scalar metrics. The API key stays on the host. Each interrupted attempt keeps its own trace and the checkpoint chart contains the restored optimizer history. The data, adapter, per-row predictions and grades stay in the private storage and download under `out/inkling-writing-v1/`. The W&B project is `halo-inkling-writing` and the deployed Modal app is `halo-inkling-paper-dpo`, both in the participant's private workspaces.

The private pilot finished all four updates on December 4. The ESCI calibration supplied 18 accepted copy pairs, four assigned to validation, before the mixed batch finished. The frozen pilot used four training groups and one validation group per genre. The worker restored the optimizer from step 2 and completed training in 203.9 seconds including that restart. Validation loss was 0.7145 at step 2 and 0.6024 at step 4. Final preference accuracy was 3/4. The local adapter SHA-256 is `4a59ff3a7e67fe38cd9f891132332fc8b348b7a72f25d43aaacbc9b79dc16e12`. All four training losses and both validation losses match the hosted chart. This pilot measured training and recovery on 20 groups. The private W&B run logged these losses, the accuracy and the restored optimizer history.

Only three of the original 16 training prompts and two of its four validation prompts passed the later genre check. A second pilot uses the full experiment's eligibility rules and 16 training groups and three validation groups per genre. Within each genre's training pool, reserve the first preferred-longer and first preferred-shorter examples in seeded order, then fill the balance in that same order. Validation uses the original group hash. The eight updates use effective batch eight and the full recipe's learning rate and beta. Validate and checkpoint at steps four and eight. Compare the resulting adapter on all 216 seed-17 development assignments. The pilot allowance covers training, export, generation and grading. Only the full experiment can open the final holdout.

```bash
"$tool_python" "$bench/paper_control.py" freeze --size screened-pilot
"$tool_python" "$bench/paper_control.py" fit --size screened-pilot --method dpo-paper
"$tool_python" "$bench/paper_control.py" evaluate --size screened-pilot --method dpo-paper
```

The second pilot finished on December 4. All 76 source groups passed the overlap and token checks. For every group, Halo's training prompt matched the generation prefix token for token, and the 152 complete candidate dialogs matched the release template with one end token each. Of the 64 training pairs, 51 came from the blinded critic, ten from the earlier editorial screen and three from published human votes. All 12 validation pairs came from the blinded critic.

Training on one RTX PRO 6000 took 309.5 seconds including the restart from step four. Preference validation loss fell from 0.6909 to 0.6496, with 6/12 correct pair preferences at step four and 8/12 at step eight. All eight training losses and both validation losses matched the saved optimizer history on W&B. The first throughput value after restart is missing from this pilot's chart because the trainer reset its token counter. The callback now handles that reset. The adapter SHA-256 is `0ae1f2cb2332f778112fdd3197c27d131bbe3a2f131fd93ac8fa6dacc1f46b0c`.

The longer tokenized answer was preferred in 48/64 training pairs, with one tie. Selecting the longer answer would get 10/12 validation pairs right. The 16 preferred training stories contained 198–529 words. On development, 32 stories finished under both writers. Eight stories that vanilla finished hit the limit with the adapter, and three that hit vanilla's limit finished with the adapter. On those eight newly truncated stories, the median visible word count rose from 1,105 to 1,929 while median reasoning tokens fell from 1,094.5 to 831. These comparisons describe one seed and a small sample.

The first 14 source calibration batches show how the writing checks change the length distribution. I counted only direct writing requests assigned to training. Of the 1,001 pairs sent to the critic, the draft with the lower MAGE score had more visible words in 416 pairs, fewer in 573 and the same count in 12. The writing checks accepted 76/416 (18.3%), 20/573 (3.5%) and 1/12, respectively. All four genres showed higher acceptance for the longer draft. The content also differed between drafts, so this comparison cannot isolate a critic preference for length alone.

A controlled follow-up could keep the 64 pairs, split hashes, eight updates and inference settings fixed and change only `ld_alpha` to 0.5. Halo supports this form of length-desensitized DPO on our single-GPU layout. It discounts the extra tokens on the longer side of a pair. Liu et al. found that the best weight varied by model. Their Llama 3 8B Instruct experiment supplies this starting value. Compare against vanilla and the screened DPO pilot on development. The final partitions stay sealed during method selection. [LD-DPO results and hyperparameter study](https://arxiv.org/html/2409.06411v2) · [Halo DPO implementation](../agent-docs/training-methods/preference/dpo.md)

The comparison uses `fit --size screened-pilot --method dpo-paper-ld` and `evaluate --size screened-pilot --method dpo-paper-ld` with the same controller. The fit checks the original training request, including the row, validation and split hashes and optimizer settings. An offline run through data preparation with the pinned Inkling tokenizer reproduced both serialized datasets byte for byte. The method has its own adapter directory and W&B run. The two paired development reports compare the new adapter with vanilla and with the original DPO adapter. The decision to spend on this follow-up is pending.

### Development results for the screened pilot

| Seed 17, same prompts and decoding | Vanilla | DPO pilot | Paired change (95% prompt bootstrap interval) |
|---|---:|---:|---:|
| MAGE flagged among 196 pairs with two full scores | 134/196 | 136/196 | +1.02 pp [−5.10, +7.14] |
| Complete and unflagged among all 216 assignments | 62/216 | 61/216 | −0.46 pp [−6.02, +5.09] |
| Complete among all 216 assignments | 204/216 | 199/216 | −2.31 pp [−5.56, +0.46] |
| Complete on Tell Me a Story | 40/52 | 35/52 | −9.62 pp [−23.08, +1.92] |
| Tell Me a Story rubric mean on 31 paired ratings, out of 10 | 8.66 | 8.61 | −0.05 [−0.29, +0.16] |
| Overall rubric mean on 194 paired ratings, out of 10 | 7.92 | 7.98 | +0.06 [−0.06, +0.17] |

The pilot missed the development criteria for detector flags, story quality and completion. The independent final detectors and WritingBench holdout remain sealed. The private local bundle under `out/inkling-writing-v1/screened-pilot/dpo-paper/` contains the adapter, predictions, 216 instance records, grades and paired report. The prediction file SHA-256 is `fe0edea07f7d7d12cf8190f70fd764d218a4746e1694e36d30d02611d06088e7`. The scoring report SHA-256 matches the Modal receipt at `ebb3d3e392b8150cd67fb1ce9b66f6b39ee396d58e8ef3f754164d3a79da6b35`.

The conservative compute ledger charged $6.23 for this pilot, including freezing the splits, fitting, export, generating 216 predictions and grading. Generation took 499 seconds after loading. MAGE took 136 seconds and the critic took 1,499 seconds for 398 criterion readings. The additional $100 ledger totaled $63.46 at completion with no calls pending. Modal's hourly billing rows aggregate multiple calls.

## Evaluation

After the pilot verifies recovery and the source calibrations project enough pairs in every genre, collect the remaining groups. Up to four genre streams share the two writer containers. Each stream stops when it has enough training and validation groups. The exact leak and token checks run before freezing. If they remove examples, the controller collects additional groups only in the affected genres.

Collection shares four slots across the genres. A genre can use a spare slot if accepting every in-flight brief still leaves a training or validation shortfall. For source scheduling, estimate the cost per usable pair from the calibration bill allowance and the fraction of assignments asking for that written form. Sources with lower estimated costs contribute batches more frequently. The final split records the actual source and group for every pair.

Run the local estimate after refreshing the calibration. It applies the observed acceptance rate for direct requests to the actual training and validation assignments in each remaining batch. The forecast lists the additional drafts' writer time, elapsed time per stage and a collection allowance in USD, including the pilot's queue and startup allowances. The invoice can differ. The exact freeze can exclude more pairs. Full collection checks that the projected supply covers each quota separately before dispatch.

The estimate also reports how often the remaining inventory can fill both quotas if a calibration batch understates or overstates its source's yield. For each genre it simulates 50,000 draws. A source with `k` qualifying pairs from `n` direct requests gets a Beta(`k + 0.5`, `n - k + 0.5`) posterior. Each draw uses the same source rate for its two frozen splits, samples binomial counts for their remaining groups and adds the observed counts. The JSON reports the 5th, 50th and 95th percentiles and how many draws filled both quotas. This calculation assumes comparable future briefs within each source and excludes further losses at the final token and overlap checks.

```bash
"$tool_python" "$bench/paper_control.py" estimate --size full
"$tool_python" "$bench/paper_control.py" bulk --size full
"$tool_python" "$bench/paper_control.py" fit --size full --method dpo-paper
"$tool_python" "$bench/paper_control.py" evaluate --size full --method dpo-paper
```

Compare all 216 seed-17 development answers with the saved vanilla run. Advance only if the MAGE flag rate falls, the paired Tell Me a Story rubric mean rises, and overall and story completion hold steady or improve. Freeze the adapter hash before opening the final 555 English WritingBench prompts and 200 Beemo transfer prompts at seeds 17, 29 and 43. Score the same answers with ConPara, Binoculars and the writing rubrics. Report paired uncertainty, full-text scoring coverage and missing grades. Run the official 541-item IFEval with the vanilla greedy settings. The held-out two-detector and writing-quality criteria are fixed in the baseline plan. [Success criteria](11-vanilla-baseline.md#what-counts-as-success)

The pilot critic took 1,499 seconds for 398 criterion ratings. At that rate, grading all five WritingBench criteria for 555 completed answers would take about 2.9 hours per writer and seed, before Beemo and the detectors. Each of the six final runs allows two hours for generation and eight hours for scoring. The controller reserves against those limits. Finished generation batches and individual scores survive retries. The vanilla run at seed 17 scores the 500 Beemo human calibration passages and 250 audit passages once. The other five runs verify their IDs, texts, provenance, detector settings and checksum before reusing them. Both detectors still score each writer's answers independently. [Modal per-call configuration](https://modal.com/docs/guide/dynamic-function-config)
