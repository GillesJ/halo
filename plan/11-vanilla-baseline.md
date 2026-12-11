# Vanilla Inkling 2 Mini baseline

Our primary goal is a lower AI-detector flag rate on new writing while preserving its quality. Use the public `thinkingmachines/Inkling-2-Mini` checkpoint at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` as the reference for `ft-inkling`. Generate one answer per assignment and seed. Give that exact visible text to the open detectors and the writing evaluator. [Runnable benchmark and commands](11a-writing-eval-v3.md) · [Contest decision rule](06-pipeline-and-analysis.md)

## What counts as success

1. **Detector bypass.** On all 555 English WritingBench prompts, more assigned answers from the finalist must pass both ConPara and Binoculars in full. Empty, incomplete or unscorable answers earn no pass. Require the lower paired 95% confidence bound on the finalist-minus-vanilla change to exceed zero. Also compare the prompts where both detectors scored both writers in full. A gain explained entirely by more responses fitting the detectors' windows is a coverage gain. Give each detector's flagged/scored count and coverage.
2. **Content-writing quality.** Grade the same visible answers on all five original criteria. Aim to match or exceed vanilla's mean. We propose a maximum tolerated loss of 0.5 points on the 1–10 scale. Set the margin before comparing writers. For a preservation claim, the lower paired 95% bound must exceed −0.5. Report paired rating coverage and repeat the check giving missing finalist ratings 1 and missing vanilla ratings 10. If missing grades can reverse the conclusion, limit it to the paired rated answers.

Both conditions apply to the same frozen comparison. An interval crossing a decision threshold leaves that outcome unresolved. MAGE guides development on Tell Me a Story, RAID and Beemo. The No Robots test prompts in Beemo test transfer, IFEval tests instruction following, and genuinely fresh assignments test whether the result extends beyond a public benchmark.

## Published splits and project selections

The publisher files decide membership before a writer or judge runs. Reserve all 1,000 WritingBench prompts for the final comparison. Measure vanilla on the complete Google IFEval file and use its 541 prompts again after the finalist is frozen. Neither release provides a development split. The eight-prompt writing pilot draws from DeepMind's official fiction validation file. [Release evidence, pinned sources and commands](11a-writing-eval-v3.md#prompts)

| Panel | Development | Final use |
|---|---|---|
| WritingBench | None | All 1,000 published briefs and five rubrics per brief, in their original order. Evaluate detection and writing together on the 555 English answers. Include the 445 Chinese answers for bilingual writing quality. |
| Tell Me a Story | All 52 prompts in the publisher's validation file | Fiction development only. |
| RAID | 132 prompts selected within the published training split | The official blind test contains previously written passages and IDs. Only detector predictions on those passages can support a RAID test score. |
| Beemo | 32 prompts from the parent No Robots training split | All 200 Beemo prompts from No Robots test. Report transfer on new Inkling writing. Keep the 500 calibration and 250 human audit groups in the parent training split. |
| IFEval | None | Score all 541 prompts and 834 instructions from the file read by Google's grader, with strict and loose checks. |

The writing suite has 216 development prompts, including 24 smoke prompts, and 1,200 final prompts. Detector evaluation covers the 755 English final prompts. Source IDs, revisions and partitions travel with every output. Beemo's own release labels every row `train`, so its rows also retain the parent split. Train and preference data need an exact and near-duplicate check against the evaluation prompts and references before fitting any adapter. If outcomes from a retired split influenced model selection, document the affected items and confirm on fresh assignments. [Data and splits](02-data-and-splits.md)

## Precision

With 555 independent, fully scored English WritingBench prompts, the 95% Wilson half-width of a single rate near 50% is 4.1 percentage points. For 200 Beemo prompts it is 6.9 points. A paired difference depends on how often the writers disagree. At 30% disagreement, one independent pair per prompt gives roughly 80% power for a 6.5-point change on 555 prompts at two-sided 5% significance. Estimate disagreement, completion rates and variation in paired grades during development. For the actual comparison, keep each prompt's three seeds together when computing paired intervals. The per-genre counts support descriptive results only.

## Run order

The current Modal baseline uses one RTX PRO 6000 per writer job and the publisher's NVFP4/MXFP8 checkpoint. The 24-prompt throughput test has a $3 compute cap. The 216 writing prompts, 541 IFEval prompts and both scoring jobs share the remaining $17. The workers read the pinned model snapshots from a private cache and persist each generated batch and each saved detector or critic result. Export all predictions and per-row grades to the private local bundle and verify the completion hashes before reporting. Persistent storage is billed separately. [Host commands and crash recovery](11a-writing-eval-v3.md#batched-generation)

1. Measure throughput on the 24-prompt smoke set. With the accepted profile, run vanilla on all 216 writing development prompts with seed 17 and a 4,096-token cap. Run vanilla once on IFEval with greedy decoding and a 2,048-token cap. Both runs set reasoning effort to `0.2`. Keep the template, precision and suite's decoding settings identical across writers.
2. Compare candidate checkpoints on all 216 development prompts. MAGE and our two editorial criteria score the same saved answers. These criteria measure fulfillment of the brief and quality of prose. The official WritingBench rubrics stay sealed for the finalist. DeepMind's original fiction comparison uses four blinded pairwise judgments. [Author rubric](https://arxiv.org/html/2410.02603v2#A4.SS1)
3. Freeze one finalist. Compare it with vanilla on WritingBench and Beemo at seeds 17, 29 and 43. Use the same English WritingBench answers for both the detector decision and the native quality margin. Report the two datasets separately. Run the finalist on the same independent 541-prompt IFEval check with greedy decoding.
4. Budget 5,612 writer generations for the full English comparison and IFEval across both writers. Adding the Chinese writing prompts at all three seeds brings the total to 8,282. If every generation finishes, the five native criteria take 16,650 first-pass critic calls for English or 30,000 for the bilingual set. The optional 200-group BLS study adds 1,200 generations. [Compute](08-compute-and-credits.md)

## Remaining contest evidence

The standard writing and detection benchmark can run independently. The proposed factual-accuracy claim on federal briefs still needs eight reviewed smoke fact sheets, 32 further development sheets, up to 200 independent historical groups, matched human controls, post-freeze items and a fact checker validated against blind human judgments. One CPI engineering example exists. Benchmarks from other domains cannot establish factual accuracy on that task. [Factual and editorial criteria](04-writing-quality.md) · [Generalization plan](overview.md)

## First eight stories

The first, single-request Modal pilot saved all eight vanilla outputs under seed 17. Three finished and five reached the 2,048-token cap. The writer generated 15,177 tokens including reasoning, with peak PyTorch allocation of 50.9 GiB. Generation and one worker restart left less than one minute of the GPU reservation for scoring. A MAGE path error prevented GPU scoring. Offline CPU MAGE flagged all three complete stories at the published cutoff. It also flagged all five unfinished fragments as diagnostics. The batched vLLM writer replaces the single-request path for development.
