# Writing evaluation

The submitted result comes from `experiments/brief_writer/score_writer.sh`. It scores one Inkling 2 Mini writer at one seed on 300 sealed WritingPrompts premises. It reports the share of answers that pass two held-out AI-text detectors, DeBERTa-ConPara and Falcon Binoculars, at their 5% human false-positive cuts. It also grades every answer with an open writing critic. The earlier development protocol, with its WritingBench, Beemo and RAID panels and the MAGE detector, is kept in [plan/11a](../plan/11a-writing-eval-v3.md).

## Command

```bash
bash experiments/brief_writer/score_writer.sh SEED OUT [WRITER]
```

- `SEED` is 17, 29 or 43. The submission runs all three seeds for each writer.
- `OUT` is an empty directory outside the checkout, on a disk with about 200 GB free.
- `WRITER` is a local folder or a Hugging Face model repository holding `merged/`, the packed checkpoint that `export_vllm.py` writes, and `adapter/`, the PEFT adapter folded into it. Leave it out to score vanilla `thinkingmachines/Inkling-2-Mini` at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`.

The script prints the path of `OUT/summary.json` when it finishes. Generation, grading and detection keep journals under `OUT`, so running the same command again after an interruption reuses the finished work.

## Hardware and images

The run needs Docker with the NVIDIA runtime and one GPU with at least 96 GB of memory; it was measured on an RTX PRO 6000 Blackwell. Every download is public and needs no token. Two pinned images run the stages: the Halo image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (set `HALO_IMAGE` to override it) and `vllm/vllm-openai` at digest `sha256:eaa63fd6ee3aac77f3158e80ed79ec425db3a53f7cd666bf1954e96abfaf19a7`. The checkout is mounted read-only, and model caches and outputs go under `OUT`.

## Stages

1. Panel, in the Halo image. `final_panel.py` downloads the public WritingPrompts archive and rebuilds the 300 test-split premises whose group IDs `final-panel.json` lists. It stops unless the archive and the rebuilt `prompts.jsonl` match their sealed SHA-256 digests. The base model is then downloaded at its pinned revision.
2. Generation, in the vLLM image. For a trained writer, `generate_vllm.py` first checks that the merged checkpoint matches its adapter. It writes one answer per premise at temperature 0.7, top-p 0.8 and top-k 20, with reasoning effort 0.2 and a 4,096-token cap that includes reasoning tokens. Each premise draws from its own seed, derived from `SEED` and the premise ID. There is one attempt per premise, and an answer that reaches the cap counts as unfinished.
3. Quality, in the Halo image. `evaluate.py --suite final --answers` grades each saved answer with the open WritingBench critic, `AQuarterMile/WritingBench-Critic-Model-Qwen-7B` at a pinned revision. It scores two editorial criteria, fulfilling the brief and quality of the prose, each from 1 to 10. On this suite `evaluate.py` runs no detector.
4. Detection, in the Halo image. `transfer_scoring.score` reads every answer with ConPara and then Binoculars. It splits the text into consecutive windows of up to 512 tokens and takes the token-weighted mean of the window scores, so a long answer is read to its end. ConPara leaves answers under 25 words unscored.
5. Summary, in the Halo image. `shade_final.py writer` joins answers, grades and readings. It stops if any row carries the wrong text hash, seed, adapter or detector protocol. It writes `OUT/rows.jsonl` and `OUT/summary.json`.

## Frozen detector cuts

[`final-thresholds/conpara.json`](../experiments/brief_writer/final-thresholds/conpara.json) and [`final-thresholds/binoculars.json`](../experiments/brief_writer/final-thresholds/binoculars.json) hold each detector's cuts at 5% and 1% human false-positive rate. The cuts were set once on 1,000 human calibration passages from RAID and Beemo and checked on 500 separate human audit passages. The script reads them and does not recalibrate. At the 5% cut, ConPara flagged 20 of the 457 audit passages it could score and Binoculars flagged 26 of 500. Each file records a digest of the detector revision and the scoring code, and stage 5 rejects a reading made under any other digest.

## Outputs

| Path | Contents |
|---|---|
| `OUT/data/` | The rebuilt panel: `prompts.jsonl`, `manifest.json` and the downloaded archive |
| `OUT/seed-SEED/answers.jsonl` | Each answer's visible text and hash, finish status, output token IDs and generation settings |
| `OUT/seed-SEED/conpara/`, `OUT/seed-SEED/binoculars/` | `readings.jsonl`: each answer's score, status and window scores |
| `OUT/seed-SEED-scored/` | The critic's grades in `instances.jsonl`, with the grading journal and report |
| `OUT/rows.jsonl` | One joined row per premise |
| `OUT/summary.json` | The result |

In `summary.json`, `joint_pass_rate_5pct` is the share of the 300 premises whose answer finished inside the cap, was scored by both detectors and stayed at or below both 5% cuts. An unfinished or unscored answer counts as a failure. `joint_pass_rate_1pct` applies the 1% cuts. `counts` gives the finished and scored answers, each detector's flags, the mean critic grade, the quartiles of answer length in words and the number of answers that collapsed into repetition. `human_false_positives` repeats the audit counts from the frozen cuts.

The paired differences and intervals in the submission come from `shade_final.py report`, which reads the same files for vanilla and the trained writer at all three seeds and keeps each premise's seeds together. To pair two writers from this script's own output folders, run `python shade_final.py aggregate --base BASE_OUT... --candidate CANDIDATE_OUT...` from `experiments/brief_writer` in the Halo image, with one folder per seed for each writer.
