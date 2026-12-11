# Writing evaluation v3: development protocol

This protocol guided development and the vanilla baseline. The submitted result comes from a later, smaller evaluation: [Writing evaluation](../competition/WRITING_EVAL.md).

The aim of the Inkling post-training entry is to bypass open AI-text detection more often than vanilla Inkling 2 Mini while preserving the quality of its writing. Generate once per prompt and seed. Report each detector's AI flags over scored English answers and the share of all English assignments that pass **both** held-out detectors in full. Grade those same WritingBench answers on their five original criteria.

## Prompts

| Source | Smoke | Development | Final | Publisher partition |
|---|---:|---:|---:|---|
| WritingBench | 0 | 0 | 1,000 | Complete bilingual evaluation file, 555 English and 445 Chinese, in release order. Each brief has five original criteria. [WritingBench release](https://github.com/X-PLUG/WritingBench/blob/ae2d5176449b7b769815482641d35926f26793eb/README.md) |
| Tell Me a Story | 8 | 52 | 0 | Complete official `validation` split of fiction briefs. The writer receives only the brief. [DeepMind release and loader](https://github.com/google-deepmind/tell_me_a_story/tree/e4910ea1d2bae82efcaf8ba9fde50ab3a419320e) |
| RAID | 8 | 132 | 0 | Selected original prompts from `train` with adversarial variants disabled, across eight domains. The blind test distributes existing passages and IDs for evaluating detectors. [Official loader](https://github.com/liamdugan/raid/blob/6f99a2193cd3fe9668a851be45a3a811bae7ce1d/raid/utils.py) |
| Beemo | 8 | 32 | 200 | Beemo ships one `train` file. Its original No Robots prompt IDs recover the publisher's train and test partitions. All 200 test IDs present in Beemo go to final evaluation. [Beemo release](https://huggingface.co/datasets/toloka/beemo/blob/9c014107fe9b85c4c784c1ce3a43b0b7b0a6d162/README.md) · [No Robots splits](https://huggingface.co/datasets/HuggingFaceH4/no_robots/blob/e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b/README.md) |
| Writing total | 24 | 216 | 1,200 | Smoke is included in development. The final set has 755 English detector assignments. |
| IFEval | 0 | 0 | 541 | Complete Google evaluation file, scored separately. [Reference command](https://github.com/google-research/google-research/blob/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/run.sh) |

Protocol `halo-writing-eval-v3` checks source and split SHA-256 digests. Each row keeps its original ID, revision, publisher split and project role. Beemo also keeps the parent dataset, revision, split and prompt ID. Each of Beemo and RAID supplies 500 human calibration passages and 250 separate audit passages from training sources. The final scorer loads controls only for sources represented in that run. [Frozen datasets](../experiments/brief_writer/prepare.py) · [Project selections](../experiments/brief_writer/prompt-selection.json)

Use fresh data and output directories for v3. Older plumbing tests used synthetic answers on some public evaluation prompts. The local artifacts checked contain no Inkling checkpoint comparison on those prompts. We checked all 163,080 pairs of development and English final writing prompts for normalized exact matches and five-word Jaccard similarity of at least 0.80. None matched, with or without digit masking. Screen training data separately before fitting a writer.

Use the 555 English WritingBench answers for the primary paired comparison of detection and writing quality. The full 1,000 measure bilingual writing quality. The 200 Beemo prompts test detector transfer on new Inkling answers. The original Beemo paper evaluates detector AUROC on previously collected texts. Our open WritingBench critic and decoding settings produce a local score on the published assignments. A direct leaderboard comparison also needs the authors' judge and settings. [Beemo paper](https://aclanthology.org/2025.naacl-long.357/) · [WritingBench paper and supplement](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4aedf0cba303537fcb6cf948bb41b2df-Abstract-Datasets_and_Benchmarks_Track.html)

## Private Modal pilot

The pilot runs vanilla `thinkingmachines/Inkling-2-Mini` on eight Tell Me a Story validation prompts with seed 17. MAGE scores each visible answer and the open WritingBench critic grades that same text on fulfillment of the brief and quality of prose. The pilot has a $3 gross compute allowance. Review completion, detector coverage, critic coverage and elapsed time before authorizing any more work. Eight stories can establish cost and expose errors. They cannot establish a detection or quality improvement.

On the host, use the Python interpreter in the same uv tool installation as the Modal CLI. With the grant verified in the selected workspace, deploy the batch functions and submit the pilot once.

```bash
bench=experiments/brief_writer
modal_python="$(uv tool dir)/modal/bin/python"
export MODAL_PROFILE=<your-modal-profile>
modal deploy --env main "$bench/modal_baseline.py"
"$modal_python" "$bench/modal_baseline.py" pilot
"$modal_python" "$bench/modal_baseline.py" status pilot
"$modal_python" "$bench/modal_baseline.py" report pilot
```

The CPU worker downloads the pinned writer, MAGE and critic in their released formats to a private Modal Volume. Their weights total 35.35 GB. The worker verifies the downloads, shard indexes, configs, tokenizers, grading assets and frozen dataset files and saves a receipt. It prepares the pinned MAGE cleaner dependencies in the same volume. [Cache inventory](../experiments/brief_writer/assets.py)

The RTX PRO 6000 mounts the volume read-only and loads the models in sequence with Hugging Face offline. The image carries the benchmark code. Subsequent runs reuse the cached weights. The verifier hashes small files and any large file whose size or timestamp differs from the CPU receipt. For a full audit, run `python "$bench/assets.py" verify --root /mnt/assets --full-hash`. Modal bills persistent volume storage separately from compute. [Modal model storage](https://modal.com/docs/guide/model-weights) · [Modal pricing](https://modal.com/pricing)

Results live on the private `halo-inkling-writing-v3-results` Volume. Running `pilot` again reconnects to an active call or retries a confirmed failure within its original reservation. Status gives the call IDs and deadlines. Download the run to a fresh local directory to inspect an interruption, including the IDs and criteria still missing. Reading status and fetching results use the Volume API on the host.

```bash
pilot_copy="$(mktemp -d)"
modal volume get --env main halo-inkling-writing-v3-results /pilot "$pilot_copy"
python3 "$bench/run_state.py" "$pilot_copy/pilot"
```

After review, `"$modal_python" "$bench/modal_baseline.py" development --approve-development` requests the 24-prompt smoke set followed by the 216-prompt development set. The combined allowance is $20 gross compute, including the pilot and retry time. With matching settings, the second stage needs 16 new answers and the third needs 192. Status estimates the cost from model load time, newly computed items and critic coverage. The runner adds a 25% time margin and checks the remaining reservation before each expansion. The provider billing ledger supplies the actual charge. The holdout has its own commands and budget.

## Batched generation

The vLLM writer loads the pinned Thinking Machines Inkling 2 Mini release in its published NVFP4/MXFP8 precision on one RTX PRO 6000. The vanilla run uses the matching tokenizer and chat template, the original checkpoint bytes, and the engine's default KV cache precision. It commits each chunk of predictions to the private Volume before starting the next. [Thinking Machines release](https://thinkingmachines.ai/news/inkling-2-mini/)

```bash
bench=experiments/brief_writer
modal_python="$(uv tool dir)/modal/bin/python"
"$modal_python" "$bench/modal_vllm.py" --help
"$modal_python" "$bench/modal_vllm.py" status smoke
```

The `pilot` stage runs two batches of eight prompts at concurrency eight. It alternates sources from the frozen smoke split, reuses the already mounted checkpoint, and shares a single $3 compute reservation across both batches and any retry. Its status includes separate setup, warmup, generation, and persistence timings. Per-stage costs use the conservative compute rate from the reservation. Use Modal's billing ledger for the metered amount.

Once authorized, deploy the private `modal_vllm.py` app to the `main` environment of the participant's Modal workspace and request its `smoke` stage. That stage shares one $3 compute reservation across concurrency 1, 8, and 16. The development command requires a profile and explicit approval. Choose 8 unless 16 improves warm throughput by at least 10% and produces valid, repeatable output. The cost gate requires at least 100 warm output tokens per second. Inspect complete answers, length stops, and the compute ledger before requesting development.

The private baseline runs the 216 writing development prompts and all 541 official IFEval prompts with seed 17 and low reasoning effort (`0.2`). The release template defaults to high (`0.9`). Writing uses temperature 0.7, top-p 0.8, top-k 20 and a 4,096-token cap. IFEval uses greedy decoding and a 2,048-token cap. Both caps include reasoning tokens, and both suites record length stops. Use the same image, precision, and generation settings for the tuned checkpoint. Reserve the writing holdout for the finalist.

Run the writing scorer once the writing writer reports `complete`. It reads the saved predictions in the stock Halo image, applies MAGE to the visible text and runs the open WritingBench critic on the two development rubrics. Run the CPU IFEval scorer once the IFEval writer reports `complete`. Repeating a failed stage uses the saved journal and the original reservation.

```bash
export MODAL_PROFILE=<your-modal-profile> MODAL_ENVIRONMENT=main
"$modal_python" "$bench/modal_vllm.py" ifeval
"$modal_python" "$bench/modal_vllm.py" development --profile 8 --approve-development
"$modal_python" "$bench/modal_vllm.py" status ifeval
"$modal_python" "$bench/modal_vllm.py" status development
"$modal_python" "$bench/modal_baseline.py" vllm-ifeval-grade
"$modal_python" "$bench/modal_baseline.py" vllm-scoring
"$modal_python" "$bench/modal_baseline.py" status vllm-ifeval-grade
"$modal_python" "$bench/modal_baseline.py" status vllm-scoring
```

When both scorers finish, download the private results outside the checkout. The writing scorer directory includes the prompts, answers, scores, journal and completion manifest. The IFEval writer directory includes every answer, its original prompt and constraint arguments, the journal and the score report. The combined report validates the frozen assignments, row joins, counts, and file hashes.

```bash
umask 077
bundle="$HOME/.local/share/halo-writing-eval/baseline-v3"
results=halo-inkling-writing-v3-results
mkdir -p "$bundle/writer" "$bundle/ifeval"
modal volume get "$results" /vllm-development-scored "$bundle"
modal volume get "$results" /vllm-development/profile-8 "$bundle/writer"
modal volume get "$results" /vllm-ifeval/profile-8 "$bundle/ifeval"
python3 "$bench/baseline_report.py" --writing "$bundle/vllm-development-scored" \
    --ifeval "$bundle/ifeval/profile-8" --out "$bundle/summary" \
    --writing-metrics "$bundle/writer/profile-8/writer-metrics.json"
```

For a tuned attention-only adapter, run `python experiments/brief_writer/export_vllm.py --base PINNED_SNAPSHOT --adapter PEFT_DIR --out MERGED_DIR` in Halo. Pass `--model-path MERGED_DIR --base-path PINNED_SNAPSHOT --adapter PEFT_DIR` to `generate_vllm.py` in the same pinned serving image. Validate the served checkpoint on development before scoring a holdout.

## Running directly in Halo

Run the following inside Halo's training image with this checkout mounted. Choose a persistent scratch volume outside the checkout. Preparation downloads about 836 MB on a cold cache and verifies the source bytes and assignments. The evaluator also prepares them when the directory supplied to `--data` does not yet exist.

```bash
bench=experiments/brief_writer
data=/scratch/writing-eval/data-v3
cache=/scratch/writing-eval/sources
python "$bench/prepare.py" --cache "$cache" --out "$data"
```

The development detector uses the MAGE authors' text cleaner. Prepare its Python environment once on the same image. It inherits the installed PyTorch and Transformers. The locked detectors run in stock Halo.

```bash
uv venv --system-site-packages --python "$(command -v python)" /scratch/writing-eval/mage-env
scorer=/scratch/writing-eval/mage-env/bin/python
uv pip install --python "$scorer" clean-text==0.6.0 Unidecode==1.4.0 ftfy==6.3.1 emoji==1.7.0

"$scorer" "$bench/evaluate.py" --data "$data" --cache "$cache" \
    --suite smoke --source tellmeastory --seed 17 --out /scratch/writing-eval/base-smoke-v3
```

This command saves eight vanilla stories, runs MAGE, then grades the same texts with the open 7B critic. For development our two editorial criteria assess fulfillment of the brief and quality of prose on a 1–10 scale. These are local diagnostics. The Tell Me a Story authors compare two stories on plot, creativity, development and language. On WritingBench the critic uses each prompt's five native rubrics, the authors' grading prompt and sampling settings. Invalid ratings get up to two seeded retries. [Story evaluation protocol](https://arxiv.org/html/2410.02603v2#A4.SS1) · [Open critic](https://huggingface.co/AQuarterMile/WritingBench-Critic-Model-Qwen-7B/tree/fb5f30a944174bd28042a4f19a1c1de86606a6cd) · [WritingBench grading code](https://github.com/X-PLUG/WritingBench/blob/ae2d5176449b7b769815482641d35926f26793eb/evaluate_benchmark.py)

Use `--suite development --source all` for 216 prompts, or `--source tellmeastory` for the complete 52-prompt fiction validation set. With `--quality reader`, blind readers supply writing grades. Inspect length stops in the pilot before freezing the generation cap. The default 2,048 new tokens include reasoning. A private local Halo attention adapter uses `--adapter PATH`. A merged Mini uses `--model PATH` or `--model HUB_ID --revision COMMIT`. The Mini writer uses eager attention and bf16 for every arm.

## Saved answers and human ratings

`answers.jsonl` contains the exact visible text, text hash, stop reason, output token IDs, model settings and row provenance for the native writer. `instances.jsonl` joins each assignment to its measurements. `report.md` gives rates and counts. `report.json` includes the cutoffs, score coverage, intervals, missingness bounds and human-audit denominators.

Repeat the original `evaluate.py` command with `--resume` and the same output directory after an interruption. The journal saves each generated answer, detector reading and critic criterion as it finishes. Resuming verifies the saved work and preserves the blinded ballot IDs. A complete run has a `complete.json` with hashes of its artifacts and journal. `timing.json` records model load and phase wall times, counts of new and reused items, and peak device memory allocated by PyTorch. Elapsed time in an interrupted phase is a lower bound. Native answer token counts include reasoning.

Use a fresh `--out` and `--reuse-from PREVIOUS_RUN` when expanding the suite or changing a setting. A different token cap invalidates the writer records. Identical visible answers and scoring inputs can still reuse verified grades. To score a previously exported `answers.jsonl`, pass `--answers PATH` with its original source, suite and seed.

To import answers already generated with WritingBench's own tools, pass `--writingbench-responses PATH --source writingbench --model NAME --revision REVISION` and the actual seed. The publisher format has one `index` and `response` per item. The importer requires every assigned ID and accepts full-release files containing other indices. It applies the publisher's reasoning delimiter. These files supply no sampling configuration or finish reason.

For a blind human assessment give the reader only `ballots.jsonl`. Enter one integer from 1 to 10 for each ordered criterion. The importer checks that the assignment, answer and rubric still match. Use the same rater name to add another batch to that reader's report.

```bash
python "$bench/report.py" --run /scratch/writing-eval/base-smoke-v3 \
    --ratings /scratch/writing-eval/completed-ballots.jsonl --rater reader-01 \
    --out /scratch/writing-eval/base-smoke-human
```

## Held-out detector rates

Freeze the finalist before scoring the holdout. Apply DeBERTa-ConPara and the original Falcon Binoculars to saved base and finalist answers under identical settings. For each detector the report gives AI flags divided by scored answers. It reports full-text decisions and decisions at the detector's token limit separately. An unfinished generation cannot earn a full-answer pass. Its visible fragment can receive a diagnostic score. The joint result counts how many assigned answers both detectors saw in full and left unflagged. [ConPara](https://github.com/SES-Lab-OTH/deberta-conpara/tree/b6388ca8b95b75c057f5e6dfa3ee5b7c3f92eced) · [Binoculars](https://github.com/ahans30/Binoculars/tree/c8ae2f90d50ee696418bc71d8d9e5020e5f9d7b8)

```bash
python "$bench/evaluate.py" --data "$data" --cache "$cache" --suite holdout --source all \
    --seed 17 --calibrate --out /scratch/writing-eval/base-final-17
python "$bench/evaluate.py" --data "$data" --cache "$cache" --suite holdout --source all \
    --seed 17 --adapter /scratch/checkpoints/final-adapter \
    --controls-from /scratch/writing-eval/base-final-17 --out /scratch/writing-eval/tuned-final-17
```

These commands cover all 1,200 final prompts. The English detector results use 555 WritingBench and 200 Beemo prompts. Chinese WritingBench answers receive writing grades. For a smaller final run, add `--english-only` to both commands. This preserves the complete English detection and quality comparison. Repeat on seeds 29 and 43 using the same scope and verified control scores.

Each detector uses its published cutoff for the native flag rate. The optional 5% calibration needs at least 400 eligible human calibration groups and 200 separate eligible audit groups from the same supplemental source. WritingBench uses the detector's published operating point. With 555 independent, fully scored English prompts, a single flag rate near 50% has a 95% Wilson half-width of 4.1 percentage points. At 200 prompts it is 6.9 points. Missing answers and dependence reduce precision.

Compare all three matched runs after grading both writers. The command checks assignments, generation settings, detectors, judge and control scores. It reports finalist-minus-base differences and paired 95% intervals, keeping each prompt's seeds together. For WritingBench, require a positive lower bound on the share of all assignments passing both detectors. Check how that share changes on assignments fully scored for both writers to distinguish better coverage from fewer flags. Our proposed writing-quality margin is half a point on the 1–10 rubric. Freeze it before model selection and require the lower paired bound to exceed −0.5. The quality sensitivity gives each missing finalist grade a 1 and each missing vanilla grade a 10.

```bash
run=/scratch/writing-eval
python "$bench/compare.py" --base "$run/base-final-17" "$run/base-final-29" "$run/base-final-43" \
    --candidate "$run/tuned-final-17" "$run/tuned-final-29" "$run/tuned-final-43" \
    --out "$run/paired-comparison.json"
```

## Instruction following

Run IFEval on all 541 prompts with greedy decoding for vanilla and again for the frozen finalist. Google's Hugging Face loader labels the sole partition `train`. Its GitHub scorer reads `data/input_data.jsonl`. Those releases have the same keys but phrase prompt 2785 differently. We pin the GitHub file used by the scorer, including its original constraint arguments. Preparation also verifies the grader and sentence-tokenizer assets. [Google dataset](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) · [Google evaluation command](https://github.com/google-research/google-research/blob/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/run.sh)

```bash
python "$bench/ifeval.py" prepare --cache "$cache/ifeval" --out "$data"
python "$bench/generate.py" --greedy --seed 17 --prompts "$data/ifeval-full.jsonl" \
    --out /scratch/writing-eval/base-ifeval-full.jsonl
uv run --python 3.12 --script "$bench/ifeval.py" grade --cache "$cache/ifeval" \
    --suite full --answers /scratch/writing-eval/base-ifeval-full.jsonl \
    --out /scratch/writing-eval/base-ifeval-full.json
```

Use the same generation settings for the finalist. The report gives strict and loose accuracy at the prompt and instruction levels across 541 prompts and 834 instructions. It also gives completion-adjusted strict prompt accuracy and both verdicts for each original constraint. [Official IFEval scorer](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval)
