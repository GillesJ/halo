# Inkling 2 Mini baseline verification

The step-875 writer passed both ConPara and original Falcon Binoculars on 144 of 216 development briefs (66.67%). Vanilla passed on 107 (49.54%). The paired difference was +17.13 percentage points, with a 95% prompt-clustered bootstrap interval of +10.19 to +24.54. The two row files contain the same 216 prompt IDs, source IDs and groups. Every assignment counted once, including responses with a missing detector score.

| Development measurement | Vanilla | Step 875 |
|---|---:|---:|
| Both detectors returned scores | 210/216 | 214/216 |
| Completed responses | 204/216 | 210/216 |
| Completed stories | 40/52 | 46/52 |
| Missing writing grades | 14/216 | 8/216 |

On the 198 briefs with both writing grades, the mean grade changed by −0.06 points (95% interval −0.20 to +0.07). On the 37 stories with both grades, the mean rose by 0.32 points (+0.09 to +0.62). Fifteen stories lacked at least one grade. Assigning the best possible missing grade to vanilla and the worst to step 875 changes the story estimate to −0.89. The available grades alone cannot establish a quality gain across all 52 stories.

At the nominal 5% threshold, ConPara flagged 20 of 457 scored human documents and Binoculars flagged 26 of 500. Either detector flagged 34 of the 457 documents both could score.

Regrading the saved greedy IFEval answers with the pinned Google scorer reproduced both earlier reports, including all 834 instruction checks per writer. Vanilla passed 476/541 prompts under strict scoring and step 875 passed 475/541. Step 875 gained 22 prompts and lost 23, a difference of −0.18 percentage points (paired 95% bootstrap interval −2.59 to +2.22). The local report at `iteration-17/ifeval-audit/paired.json` records the answer hashes and the interval from 10,000 prompt resamples at seed 17.

## Files and provenance

The audit used the local artifact root `out/inkling-writing-v1/`. The base revision in `iteration-16/parent-export.json` is `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`.

| Verified artifact under the local root | SHA-256 |
|---|---|
| `full/dpo-pedrotti/checkpoints/checkpoint-875/adapter_model.safetensors` | `60f7833a6556556cddea020df4bd3c5f4939bd5a5fd7f9c44fd11b368ade248f` |
| `full/dpo-pedrotti/run.yaml` | `12f11141a44104033160ec5c8a31abce03e599f223a5f08436a90ec300f07de2` |
| `iteration-15/vanilla/development-rows.jsonl` | `4ec9f0c548a0c1720700da363645e39e2d4b1f3791de881fbc0ca8f9cbaec916` |
| `iteration-15/parent/development-rows.jsonl` | `f27aa4f999643fc835b7a7d6deee14353eca8b1b55cf1ae3352447eda36de156` |
| `iteration-15/development-results.json` | `63e909fde0f9f9544be39629ed273ba692447143f0612d2633798e51527b4e3a` |
| `iteration-15/holdout/prompts.jsonl` (sealed, 300 assignments) | `eb158835c087b16511061fc3d576d3eb17f3942e2c6a7ae4406be0800385799b` |

All seven files in [the split checksum list](../experiments/brief_writer/shade-splits.sha256) matched. The frozen data contains 160 groups from the official HelpSteer3 training split (38,459 rows) and 19 from official validation (2,017 rows). All 179 group IDs were distinct. Each source row matched its frozen prompt, preferred and rejected texts, individual votes and preference direction. The two compressed source archives matched the hashes in `iteration-16/splits/manifest.json`. The previous leakage audit in `iteration-16/splits/reference-audit.json` recorded zero matches for 837 training-side texts against 5,832 reference texts.

This verification used local files only. It ran no Modal compute and produced no iteration-17 checkpoint or final-panel predictions. The existing model's training history, 875 training steps and nine validations, was logged to a private W&B run.
