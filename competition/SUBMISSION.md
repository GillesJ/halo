# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold.
Rendered by experiments/brief_writer/writeup.py submission. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @GillesJ
- Branch of the public fork that holds the final code: `unsloppable-copywriter`
- Writeup: https://huggingface.co/spaces/GillesJacobs/unsloppable-copywriter
- Live demo, stage 2 on a GPU: https://huggingface.co/spaces/GillesJacobs/inkling-2-mini-unsloppable-copywriter

## What changed and why

Unsloppable Copywriter is thinkingmachines/Inkling-2-Mini with an attention LoRA trained by Halo's sigmoid DPO, folded into the release's NVFP4/MXFP8 weights so vLLM serves it as it serves the base. It trained for 875 steps on 7,000 news pairs from Pedrotti et al. (2025), the human article chosen over a model's article for the same title, so the writer learns what separates human prose from its own. That is stage 1, the judged checkpoint. Stage 2 tested whether a state-of-the-art detector in the objective would raise the pass rate further: GRPO for 512 steps, one brief per step from a pool of 528 story, RAID and copywriting briefs, rewarded by a capped log-sigmoid of the GPTTrace detector's length-adjusted margin with length, repetition and vocabulary guards. It failed: it learned typography that passes GPTTrace and lost 7.1 points on the held-out detectors. It is released separately as an experiment and runs the live demo; we will keep testing detectors in the fine-tuning objective. The code lives in `experiments/brief_writer/`; nothing under `halo/` changes.

## Result

On 300 unseen WritingPrompts premises at seeds 17, 29 and 43, one RTX PRO 6000, an answer passes when it finished and neither DeBERTa-ConPara nor Binoculars flags it at its 5% human false-positive cut. Neither detector was used in training. Stage 1 raised the pass rate by +16.9 points (95% interval +13.8 to +19.9), clustered by premise. On the sealed panel, stage 2 lowered the held-out pass rate by 7.1 points against stage 1 (95% interval 4.8 to 9.6), and Binoculars flagged 87 of its answers against 25 for stage 1. GPTTrace itself passes 186 of stage 2's 900 answers against 21 of Inkling-2-Mini's, but with curly quotes, dashes and markdown folded to plain ASCII only 8 pass: stage 2 learned typography that fools its own detector, and lost ground on the two it never saw.

| Writer | Passes both detectors | ConPara flags | Binoculars flags | Critic, 1-10 | Finished | Median words |
|---|---:|---:|---:|---:|---:|---:|
| Inkling-2-Mini | 718 of 900 (79.8%) | 37 | 165 | 9.28 | 890 | 574 |
| Stage 1, DPO (judged) | 870 of 900 (96.7%) | 2 | 25 | 9.27 | 898 | 531 |
| Stage 2, GRPO (experiment) | 806 of 900 (89.6%) | 10 | 87 | 9.29 | 896 | 525 |

IFEval strict prompt accuracy, greedy, is 476 of 541 for Inkling-2-Mini, 475 after stage 1 and 478 after stage 2.

## How to reproduce

Score Inkling-2-Mini and the judged writer at one seed on the sealed panel, with Docker and one GPU of at least 96 GB.
Every download is public, so no token is needed.

```bash
bash experiments/brief_writer/score_writer.sh 17 /scratch/vanilla-17
bash experiments/brief_writer/score_writer.sh 17 /scratch/stage1-17 GillesJacobs/Unsloppable-Copywriter
```

`OUT/summary.json` holds the share passing both detectors after about 20 minutes on one RTX PRO 6000, downloads
included; `SCORE_QUALITY=critic` adds the critic's grades, 37 minutes more for the judged writer. Training runs on
Modal through
`experiments/brief_writer/pipeline.sh`, one phase per command (`data`, `stage1`, `stage2`, `export`, `score`);
`--dry-run all` prints every command, and the script's header lists its settings and the Modal volumes it reads.

## What it builds on

Inkling-2-Mini for base model; Pedrotti et al. for stage 1 pairs; WritingPrompts for stage 2 briefs, panel; RAID for stage 2 briefs, cuts; Marketing Instruct 4k and MarkeTeam prompts for stage 2 copy briefs; Beemo for detector cuts; GPTTrace v8s for stage 2 reward; DeBERTa-ConPara and Binoculars for held-out detector; WritingBench critic for quality; IFEval for general ability; SHADE for stage 2 design. The manifest's `builds_on` and the writeup pin each version and licence.

## Limits

- The held-out detectors' cuts come from RAID and Beemo human texts, so 5% is not a measured false-positive rate on
  stories.
- Quality comes from one open 7B critic on two criteria. No human reader rated the answers.
- Stage 1's pairs are news, and the sealed panel is stories. Copywriting was measured only with GPTTrace, where the
  gain is small.
- Stage 2 did not help: its GPTTrace gain depends on typography and missed the run's own 20-point bar, and it
  passed the held-out detectors less often than stage 1.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @GillesJ (acknowledgment recorded 2026-12-03)
