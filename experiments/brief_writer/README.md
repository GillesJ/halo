# Unsloppable Copywriter

This folder holds the code that trained, scored and published the Unsloppable Copywriter: Inkling-2-Mini
fine-tuned with Halo so that AI-text detectors flag its writing less often while it writes as well as before. The
writeup, with results, method and references, is on the
[public page](https://huggingface.co/spaces/GillesJacobs/unsloppable-copywriter) and is generated from
`writeup.py`. The competition entry is [`competition/SUBMISSION.md`](../../competition/SUBMISSION.md).

| Release | Hub repository | Role |
|---|---|---|
| Stage 1, DPO | `GillesJacobs/Unsloppable-Copywriter` | the judged checkpoint |
| Stage 2, GRPO on top of stage 1 | `GillesJacobs/Unsloppable-Copywriter-GRPO` | wrote the demo's answers |
| Training rows | `datasets/GillesJacobs/Unsloppable-Copywriter-training-data` | DPO pairs and GRPO briefs |

## Running it

Two scripts cover everything. Each documents its phases, environment variables and credentials at the top.

```bash
# Score a released writer at one seed on the sealed 300-premise panel: Docker and one 96 GB GPU.
bash experiments/brief_writer/score_writer.sh 17 /scratch/uc-17 GillesJacobs/Unsloppable-Copywriter

# Rebuild the writer phase by phase on Modal; --dry-run prints each command and checks only local inputs.
MODAL_PROFILE=<profile> METERED_CAP_USD=<cap> bash experiments/brief_writer/pipeline.sh --dry-run all
```

The pipeline's phases are `data`, `stage1`, `stage2`, `export` and `score`; `all` runs them in that order.
`stage2-measure` re-measures stage 2's frozen calibration and is not part of `all`. Paid phases refuse to start once
the Modal workspace's month-to-date metered spend reaches `METERED_CAP_USD`.

A clean checkout cannot rerun every phase. The pinned Inkling-2-Mini snapshot, the IFEval and source data and the
GPTTrace weights live on two Modal volumes that earlier iterations staged; `pipeline.sh` lists what each phase needs
and refuses with the missing path.

## Layout

The modules sit in one flat folder, as the Modal images mount it, and import each other by bare name. Run them from
the repository root with this folder on `PYTHONPATH`, as `pipeline.sh` does.

### Shared evaluation

| Module | What it owns |
|---|---|
| `writer_release.py` | the pinned Inkling-2-Mini release both runtimes load |
| `generate.py`, `generate_vllm.py` | one seeded answer per assignment, in resumable vLLM batches; their digest is the generator id every score carries |
| `detectors.py` | ConPara, Binoculars and MAGE passage scores (digest sealed in the scoring protocol) |
| `transfer_scoring.py` | full-document detector calibration and scoring (digest sealed in the scoring protocol) |
| `critic.py`, `quality.py` | the WritingBench critic and blind ratings bound to the exact answer |
| `ifeval.py` | IFEval preparation and Google's strict and loose grading |
| `evaluate.py`, `compare.py`, `report.py` | generate once, score, and compare two writers on the same assignments |
| `records.py`, `splits.py`, `run_state.py`, `journal.py` | JSONL records, frozen assignments, resumable run state |
| `budget.py`, `training_control.py` | reserving a Modal stage's cost before it starts, in a ledger that survives restarts |

### Stage 1, DPO on human versus model text

| Module | What it owns |
|---|---|
| `published_sources.py`, `published_pairs.py` | reading the Pedrotti `control_mgt` release and freezing its pairs |
| `paper_data.py`, `paper_collection.py`, `paper_bulk.py` | building and freezing briefs and screened DPO splits |
| `paper_control.py`, `modal_paper.py` | the Modal stages of stage 1: pilot, gate, fit and evaluation |
| `train_experiment.py`, `paper_trainer.py`, `modal_train.py` | one Halo DPO run inside the image, with its scalar history |
| `paper_evaluation.py`, `paper_metrics.py`, `pull_training.py` | development scoring, W&B relay and pulling results back |
| `export_vllm.py` | folding an attention LoRA into the packed NVFP4/MXFP8 release and verifying the export |
| `recipes/inkling2-mini-dpo-pedrotti.yaml` | the Halo DPO recipe |

### Stage 2, capped-reward GRPO

| Module | What it owns |
|---|---|
| `shade_pool.py` | freezing the training and validation briefs before any writer samples them |
| `shade_online.py`, `shade_online_protocol.py`, `shade_online_run.py`, `modal_shade_online.py` | the GRPO run: TRL's sampler in-process, GPTTrace rewards, the protocol in force (`SHADE_PROTOCOL`) and its Modal driver |
| `shade_reward.py`, `shade_scoring.py`, `shade_detector.py` | the capped GPTTrace reward and batched detector readings |
| `shade_online_eval.py` | the held-out GPTTrace check of every checkpoint against the parent |
| `shade_probes.py`, `shade_forgetting.py` | the forgetting probes and repetition-collapse detector |
| `shade_rollout.py`, `shade_update.py`, `shade_grpo.py`, `shade_trajectories.py`, `shade_schedule.py`, `shade_run.py`, `modal_shade.py` | the offline-GRPO loop of iteration 17, which stage 2's export and final scoring reuse |
| `final_panel.py`, `shade_final.py`, `score_writer.sh`, `score_demo_writer.py` | the sealed 300-premise panel, its scorer and the paired comparison of writers |

### Release and demo

| Module | What it owns |
|---|---|
| `writeup.py` | the one text behind the model cards, the public page and `SUBMISSION.md`, with the results chart |
| `deploy_demo.py`, `modal_demo.py` | uploading both writers, building the Spaces, renaming and publishing |
| `release_dataset.py` | the training rows on the Hub, and restoring the text the public copy withholds |
| `demo_page.py`, `demo_brief.py`, `demo_budget.py`, `answer_stream.py`, `sample_search.py` | what both pages show, the brief templates, the GPU Space's monthly spend guard and the sample-brief search |
| `lite_space/` | the public CPU page: writeup, recorded answers, side by side |
| `demo_space/` | the GPU Space that writes live answers; it bills by the hour and pauses itself at its monthly budget |

### Frozen inputs

The JSON and `.sha256` files at the top level are registered inputs, written before the run they govern and read by
digest. `capped-reward-protocol.json` is stage 2's protocol, `shade-protocol.json` is iteration 17's,
`final-thresholds/` holds the panel's 5% detector cuts, and `shade-baselines-final.json` and `run-a-final.json` hold the scored panel results the
writeup reports. `demo-*.json` hold the demo's recorded answers and picks.

### Earlier experiments

Modules that no release phase reaches come from iterations whose results the writeup cites or rules out: the vanilla
baseline (`modal_baseline.py`, `baseline_report.py`, `assets.py`, `holdout_assets.py`), detector transfer
(`transfer*.py`, `modal_transfer*.py`), human-preference screens (`human_preferences.py`, `ordinal_preferences.py`,
`writing_trees.py`, `training_agreement.py`), brief builders that were not used (`topic_briefs.py`,
`grounded_briefs.py`, `ultrachat_briefs.py`) and stage 2 side studies (`detector_credit.py`, `human_baseline.py`,
`modal_shade_bench.py`, `shade_controls.py`, `shade_grader.py`, `shade_import.py`, `shade_reference_audit.py`,
`shade_report.py`, `shade_wandb.py`, `modal_vllm.py`). Each iteration's registered protocol and outcome are in
[`plan/`](../../plan/overview.md).

## Tests

Each `test_*.py` sits beside the module it tests and runs on CPU, except `test_shade_grpo_gpu.py`. Run them in the
Halo image, which carries torch, transformers and TRL:

```bash
docker run --rm -v "$PWD":/workspace -w /workspace/experiments/brief_writer public.ecr.aws/whitecircle/halo:blackwell-1.3.1 \
    bash -lc 'pip install -q loguru==0.7.3 gradio && python -m pytest -q --ignore=test_shade_grpo_gpu.py'
```
