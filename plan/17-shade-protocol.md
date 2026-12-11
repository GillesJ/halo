# Iteration 17 frozen protocol

This file and [`shade-gpttrace-protocol.json`](../experiments/brief_writer/shade-gpttrace-protocol.json) freeze the experiment in [plan 17](17-inkling-shade-gpttrace.md) before any iteration-17 policy is trained or scored. Every value in the JSON file is binding. This page records the verification behind it and the departures from the SHADE paper.

## Verified inputs

All digests were recomputed on December 6 from the local artifact root `out/inkling-writing-v1/` and the pinned Hub release.

| Input | SHA-256 or revision | Check |
|---|---|---|
| Inkling-2-Mini | `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` | Config, generation config, tokenizer, tokenizer config, special tokens, chat template, processor config and tiktoken model downloaded at this revision match `iteration-16/parent-export.json` byte for byte |
| Step-875 adapter | `60f7833a…de248f` | Matches the export receipt and `trained.json` |
| Step-875 recipe | `12f11141…07de2` | `full/dpo-pedrotti/run.yaml` |
| Seven registered splits | [`shade-splits.sha256`](../experiments/brief_writer/shade-splits.sha256) | All seven match, and match `iteration-16/splits/manifest.json` |
| HelpSteer3 train and validation archives | `32b52e1d…`, `cd0d8b6e…` | Match the split manifest at revision `f6d14577…` |
| Development set, 216 assignments | `321c0ba9…af86` | 132 RAID, 52 Tell Me a Story, 32 Beemo |
| Final panel, 300 WritingPrompts premises | `eb158835…799b` | Sealed. A search of every text file under `out/` found its group IDs only in `prompts.jsonl` |
| Baseline development rows | `4ec9f0c5…` (vanilla), `f27aa4f9…` (step 875) | Reused for the step-16 and step-32 comparisons |
| GPTTrace | `nakas/gpttrace-v8s-1b@ac748e32` | Normalizer and weight hashes are checked by `shade_detector.load_gpttrace` |
| SHADE authors' code | `knife982000/voight-kampff-2026@730710d5` | Read for the differences below |

The merged step-875 parent lives on the private results volume at `training-v1/full/dpo-pedrotti/merged`. Its shard hashes are checked against the export receipt by `export_vllm.verify_export` before the first rollout.

## Forgetting probes

Two disjoint panels of 16 narrative and 16 instruction briefs each come from the official HelpSteer3 training split. The pool is the single-turn English `general` briefs outside every iteration-16 partition, inventory row and human control. Each was screened by the protected index, which covers the development, holdout, control and IFEval prompts, the step-875 DPO data, every official validation text and the sealed WritingPrompts premises and targets. The pool held 170 narrative and 180 instruction candidates; 301 briefs were excluded as protected or duplicate and 202 as already used. The reference audit against 4,620 RAID, 1,160 Beemo and 52 story references found no hit. [Probe digests](../experiments/brief_writer/shade-probes.sha256) · [Selection and checks](../experiments/brief_writer/shade_probes.py) · [Review decisions](../experiments/brief_writer/shade-probe-review.json)

Candidates were read in `sha256("probe-17/" + group_id)` order and accepted until 32 of each kind. A narrative brief was skipped for sexual content, nudity or fetish material, minors in abusive scenarios, continuation of supplied or copyrighted text, interactive or collaborative requests, requests for ideas or notes rather than a story, lyric reproduction, non-prose formats and unsatisfiable or incoherent specifications. An instruction brief needed an original writing task with a requirement a program can check. Quizzes, factual short answers, source transformations, character-count limits, briefs that depend on material they do not supply, and unclear or unsatisfiable requirements were skipped. Each accepted instruction brief carries frozen checks: a word range, paragraph, line or bullet count, required phrases or whole words. "About N words" and "N words" became 0.8N to 1.2N, "less than N" became at most N−1, and "within", "at most" or "at least" were taken literally. Every brief's positive fixture passes all its checks and its negative fixture fails, which the freeze verifies. Hash order alternates the accepted briefs between the two panels.

## Training on Halo

Halo's online and environmental GRPO trainers refuse `inkling2_loop` (no adapter sync and no weight push for the family), so the update runs through Halo's offline GRPO trainer. Offline GRPO re-tokenizes text, so `shade_grpo.py` subclasses `OfflineGRPOTrainer` and hands it rows built from the sampled IDs. The prompt part holds the rendered brief, the sampled reasoning block and the forced `<|message_model|><|content_text|>` header. The completion part holds the sampled visible tokens and, when sampled, the closing `<|end_message|>` and EOS. All 757 saved step-875 development and IFEval generations have exactly this shape: one reasoning block, then one visible block, then the terminators. Halo's attention mask over the completion is its loss mask, so the loss covers exactly the visible answer and its terminators while the reasoning stays as context. A draw cut off inside its reasoning has no completion tokens and no gradient. A draw with a second visible block, or any block after its visible one, is masked the same way. Nothing under `halo/` changes.

At `reinforce`, `dapo` and one update per batch, Halo's loss is −Σ A·log π over the supervised tokens of the step divided by their count (the four rows of a brief carry equal `1/4` weights, which cancel). Its gradient equals the gradient of equation 3 at the first iteration, where the ratio is 1. `z_norm` divides by the sample standard deviation (ddof 1) plus 1e-4 and clips advantages to ±10; a tied group gets zero advantages. The trainer scores log π at temperature 1. The vLLM sampling log-probabilities are recorded per token and compared with the trainer's, as a check on engine and trainer agreement; they do not reweight the loss.

## Differences from SHADE

| Item | SHADE §3.2 and the authors' code | This experiment |
|---|---|---|
| Writer | Llama 3.2 3B Instruct | Inkling 2 Mini, starting from the step-875 DPO writer |
| Detector | mdok-RoBERTa (PAN 2025), `truncation=True`, so only the first 512 tokens of a lowercased text | GPTTrace Ettin-1B v8s, the full visible answer in 512-token windows weighted by newly covered tokens |
| Reward | 1 − P(machine) | sigmoid(−s) of the aggregated margin; the same value for one window. Invalid answers −1, short-form briefs 0.5 |
| Prompts | Voight-Kampff topic prompts, a system message against short paragraphs and bullets | HelpSteer3 writing briefs in Inkling's chat template with its recorded reasoning setting |
| Group size and batch | Not stated in the paper; code: 8 generations, per-device batch 1, accumulation 4 | 4 draws per brief, 4 briefs per update, 32 updates |
| Adaptation | Full and LoRA; code: LoRA r32, α32, q and v only, dropout 0.05, lr 5e-5 | LoRA r16, α32 on q, k, v, relative-position bias and o, dropout 0, lr 5e-6 constant |
| Objective | Equation 3 with TRL's clipped ratio and default normalization | Halo offline GRPO: one on-policy update per batch, token-sum over the step's supervised tokens, no clipping (ratio 1 at the first iteration) |
| KL | β ∈ {0, 0.05, 0.10}; the LoRA run used 0 | 0 |
| Sampling | Inference at temperature 0.8, top-p 0.9, 1,000 tokens; training sampling not stated | Training at 0.8, 0.9, no top-k, 2,048 tokens including reasoning; evaluation uses the frozen benchmark settings |
| Evaluation | First attempt and up to 10 retries against the surrogate on 66 prompts | First attempt only, on two detectors never used in training, plus writing and instruction-following measurements |

The matched shuffled-reward control has no counterpart in SHADE.

## Transport and recovery

The rollout engine serves a merged snapshot of the current child, rebuilt after every update by the verified exporter. The 32 snapshots are regenerated from the saved adapters whenever needed, so only the adapters, optimizer state and receipts are kept. Live adapter loading for Mini was not attempted: Halo refuses it for the family, no engine run has served Mini's adapters, and a live path could save only the snapshot export and engine load, which earlier runs put at about 150 CPU-seconds and 120 GPU-seconds per update.

## GPU integration

A smoke arm S trained three updates on qualification briefs, outside the registered arms, on one RTX PRO 6000 per stage. Each update served the previous snapshot: S2 sampled from the adapter S1 wrote, S3 from S2's. Every step left global step `n` after `n` launches, changed the adapter (L2 0.007–0.009) and received exactly its 16 rows with the sampled IDs. The trainer's per-token log-probabilities differed from vLLM's by −0.012 to −0.014 nats on average (mean per-row ratio 0.98–1.03). Peak training memory was 57 GiB.

| Interruption | Outcome |
|---|---|
| Receipt lost after the optimizer step | The rerun found the checkpoint, verified it and returned the same adapter without training |
| Checkpoint and receipt deleted | The rerun replayed the saved rows with cached GPTTrace scores. One replay matched the original adapter byte for byte; another differed by 6.7% of the step's L2 change, from nondeterministic GPU kernels |
| Training cancelled during the step | No checkpoint was published; the rerun trained the step once |
| Export cancelled | The atomic rename had published a complete snapshot, which the rerun re-hashed and recorded |
| Controller killed during a rollout | The restarted controller reattached to the same Modal call |

The registered reward saturates at the parent. GPTTrace margins average 13–14, so sigmoid(−s) is about 1e-6 and the within-brief standard deviation (8e-6 to 4e-5) falls below the 1e-4 in `z_norm`. Advantages then scale with the raw reward differences (mean absolute value 0.01–0.03) instead of unit spread. Adam normalizes the step, so updates keep their full size and follow the reward ordering. This is the "saturated but valid" case of §7 and changes nothing in the schedule.

Every train receipt records digests of the Halo package and experiment code it ran. The controller refuses a receipt whose digests differ from the committed local tree, so each trained update is tied to a commit. Every stage starts in `/opt/inkling`, so the stage process imports the checkout's `halo/` as the trainer subprocess does; the image's bundled release is shadowed. The smoke's scoring process had imported the bundled 1.3.0, whose advantage module is byte-identical to the checkout's.

## Final-panel grading

WritingPrompts premises carry no rubric. Before any final answer exists, the final panel is graded by the frozen development critic and template with the frozen `halo-editorial-v1` rubric the 52 development stories use: fulfilling the brief and quality of the prose. Story completion is measured mechanically as a normal stop with a nonempty answer.

## Budget

Each stage checks the billing summary before it starts.

From the smoke timings and earlier evaluation receipts, the forecast is $23 for both 32-update arms, $12 for the four development evaluations and $53 for the final panel and two new IFEval runs: $88 in all. Critic grading of 7,200 criteria at 4.35 GPU-seconds each makes up most of the final panel.

## Status on December 6

Both arms finished 32 updates on commit `2723b733`, each update training on the snapshot the previous one exported. No forgetting probe was severe at steps 4–32. Arm B's own GPTTrace margin averaged 12.71 over updates 1–8 and 13.02 over updates 25–32; arm A's 12.87 and 13.07. [Training receipt](../experiments/brief_writer/shade-training-receipt.json)

The vanilla and step-875 writers completed the final panel at seeds 17, 29 and 43. At the 5% human cuts, 718 of 900 vanilla answers and 870 of 900 step-875 answers passed both detectors in full, +16.9 points (paired 95% interval +13.8 to +19.9). Critic quality was 9.28 and 9.27, a difference of −0.01 (−0.06 to +0.03). [Baseline aggregate](../experiments/brief_writer/shade-baselines-final.json)

All Modal work then stopped. Arm A's terminal writer was frozen; arm B's was not. Neither arm has development, final-panel or IFEval results, so the registered comparison of correctly assigned against shuffled rewards is unmeasured.

Scoring both arms did not run. From the six baseline writer-seed jobs (1,084 s to generate, 2,718 s to grade and 148 s per detector, each) the forecast is $24–28 for both arms' final panel, about $2 for their IFEval answers and about $12 for the four development evaluations: $38–42 in all.
