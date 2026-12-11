# Track, reproduction and release

Selected entry: `ft-inkling` · `thinkingmachines/Inkling-2-Mini`. [Project overview](overview.md)

The selected Inkling 2 Mini revision is `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. The Halo compatibility matrix lists `inkling2_loop_text`, and the checkout ships the one-GPU supervised recipe for this exact checkpoint. A writer that produces factually sound, readable briefs and holds up under independent detector testing gives the judges a capability they can measure on fresh sources. [Inkling checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) · [Halo recipe](../examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml) · [Official track definitions](https://github.com/whitecircle/halo/blob/37fee13fca39a47b7ee4d3b357ec468f66b514ff/README.md#tracks)

Use vanilla `thinkingmachines/Inkling-2-Mini` as the official baseline. The tuned writer uses the same pinned revision, prompt, hardware, precision, reasoning settings and evaluation seeds. [Model compatibility matrix](../agent-docs/models/README.md#compatibility-matrix)

## What the organizers rerun

The binding Terms dated November 26 distinguish optimization measurements from post-training judging. White Circle and the partner judge the latter and White Circle reruns leading recipes. Section 2 of the manifest gives the ordinary rerun 30 minutes on one node and explicitly exempts retraining and evaluating a model. Section 5 requires a command that scores the original and trained models across three seeds. Record measured cold and warm times. The exception permits a full evaluation and does not promise a particular GPU allocation. [Competition Terms, sections 2, 4, 5 and 7](https://whitecircle.com/halo/competition/terms.md) · [Manifest, sections 2, 3 and 5](https://github.com/whitecircle/halo/blob/37fee13fca39a47b7ee4d3b357ec468f66b514ff/competition/submission.yaml)

The fair-play rule applies to the actual writing task. Use the development detector only on the training and selection side. Freeze the writer before opening either final detector's writer scores, and generate answers on every assigned source. Disclose declines on either detector, failed factual checks and any general regression. The organizers also test fresh items and can run hidden evaluations. [Competition Terms, sections 5 and 7](https://whitecircle.com/halo/competition/terms.md) · [Official post-training requirements](https://github.com/whitecircle/halo/blob/37fee13fca39a47b7ee4d3b357ec468f66b514ff/AGENTS.md#post-training-tracks)

The December 3 check found the public competition branch at `2e91de0e3aab1387d608845ecc3ec119c7924775`. This checkout starts from `2ffbfc15639dc288163214618e17a2e76d63c1fa`. The organizer still specifies three seeds for post-training evaluation. The new two-repeat allowance applies to named optimization benchmarks. A December 2 change trains on Inkling assistant thinking and tool-call spans when present. Our benchmark scores the visible answer. The pinned Hopper image is `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Record the digest actually used and check the rules again before hand-in. [Post-training manifest](https://github.com/whitecircle/halo/blob/2e91de0e3aab1387d608845ecc3ec119c7924775/competition/submission.yaml) · [Organizer updates](https://github.com/whitecircle/halo/blob/competition/README.md#changes-since-dec-1)

## Commands and immutable inputs

The writing evaluator accepts one model and one seed. Use `--suite development` with MAGE for checkpoint selection, then `--suite holdout` with the two locked detectors after freezing the finalist. Build the public assignments once and set `EVAL_DATA` to that directory. Supply the immutable model revision and a fresh output directory on mounted scratch. [Preparation and paired commands](11a-writing-eval-v3.md)

```bash
python experiments/brief_writer/evaluate.py --model "$MODEL" --revision "$REVISION" \
    --data "$EVAL_DATA" --suite holdout --seed 17 --out "$OUT"
```

| Manifest field | What to implement and verify |
|---|---|
| `finetune.command`, `recipe`, `dataset`, `dataset_code` | Give the exact Halo training invocation, config, full public training data and generation code. When the checkpoint requires supervised tuning followed by preferences, publish both stages and their fixed inputs. Put the actual training seed in `result.seed`. |
| `finetune.eval_command`, `eval_data` | Use the single-model interface above on the original Inkling and the released candidate. Pair the source order, prompt, parameters, hardware and seeds **17, 29 and 43**. Retain every attempted output and per-seed result. |
| `run.command` | Provide one common invocation that runs from an unmodified base checkout and from the submitted checkout. Have it run the two locked checkpoint IDs and the three seeds on the same node, using the same evaluator. Measure both revisions before hand-in. |
| `result`, `artifacts` | Enter the actual aggregate and unit, repeats per side, conditions and points. Link run logs, immutable input hashes, generated outputs and exclusions, including regressions. Store the per-evaluation seeds alongside the results. |

The base commit predates `experiments/brief_writer/evaluate.py`. A section 2 command that only names that new path will fail there. The manifest also says to use scripts present at base. It gives no explicit convention for supplying a new post-training evaluation harness to both revisions. Ask the organizer early whether judges mount the published harness alongside both checkouts or accept the same revision-pinned external evaluator for each. The science and section 5 can proceed with one frozen evaluator against both writer checkpoints.

If the published rules or organizer confirm an external evaluator for section 2, one implementation is a small Python zip application built from the evaluator sources in the public fork. A single interpreter invocation can download it into scratch, verify its digest and run it using libraries already in the image. The template below shows that specific packaging option. Its URL and digest must come from the actual release. If a judge supplies a common harness mount instead, use the same mounted path on both checkouts and test that exact command. A local bootstrap establishes technical compatibility. The organizer determines which packaging is accepted.

```bash
python -c '
from hashlib import sha256
from pathlib import Path
from subprocess import run
from sys import executable
from tempfile import mkdtemp
from urllib.request import urlopen
root = Path(mkdtemp(prefix="halo-briefs-"))
with urlopen("PINNED_PUBLIC_RUNNER_URL") as response:
    payload = response.read()
if sha256(payload).hexdigest() != "EXPECTED_SHA256":
    raise SystemExit("evaluator digest mismatch")
runner = root / "evaluate.pyz"
runner.write_bytes(payload)
run([executable, str(runner), "--suite", "final", "--paired", "--out", str(root / "results")], check=True)
'
```

Set the temporary directory to persistent mounted scratch. The paired driver calls the single-model evaluator for each model and seed and prints the output location. Both clean revisions need only the image's Python and the published inputs. The release rehearsal must confirm that both can execute the literal command and obtain the same paired results within documented hardware variability. Use separate experiment files for the reproduction code. [Organizer instructions for the reproduce command](https://github.com/whitecircle/halo/blob/37fee13fca39a47b7ee4d3b357ec468f66b514ff/AGENTS.md#the-reproduce-command)

Pin the generator, tokenizer, candidate, detector weights and tokenizers, data tables, split manifest, thresholds, prompt and evaluator. Record full revision IDs, file SHA-256 values, code revision and image digest. Make every required download work without a token, sign-in or license-click gate. Keep a public, directly loadable checkpoint or publish the adapter with its exact base and tested load instructions. Disable uploads and service logging, including `--report_to=none` for training. Run from the competition checkout on an x86_64 GPU host. The stock Modal and Hugging Face Jobs examples execute Halo 1.3.0 in the image. Verify the job mounts or supplies the experiment's actual recipe and evaluator. [Pinned run instructions](https://github.com/whitecircle/halo/blob/37fee13fca39a47b7ee4d3b357ec468f66b514ff/README.md#run-halo)

The release rehearsal begins in a fresh clone with an empty cache and credentials absent. Report the fraction passing both detectors alongside the headline rate passing the factual gate and both detectors. If calibration or scorer verification fails, label the writing comparison a pilot and leave the primary outcome unresolved. Check the image and input digests before inference, regenerate every output, then validate assigned counts and paired identities before aggregating. A missing scorer, unsupported text length or hash mismatch must appear in the evidence. Keep blind reader ballots tied to the exact output digests they evaluated. A rerun that generates a different passage needs fresh reader judgments for that passage. The automatic score can be recomputed immediately.

## Calendar and public hand-in

| Proposed working date | Deliverable |
|---|---|
| December 1–3 | The participant already acknowledged the rules in conversation. The competition files record the acknowledgment and selected track. Register the question and splits, review source rights and run the first paired development test. |
| December 4–7 | Finish training and development selection. Record the freeze time for candidate, checkpoints, data, thresholds and scoring. Admit later releases to the prospective set only under the frozen rules. |
| December 8–9 | Run the three paired evaluation seeds, complete blinded review, prepare the release bundle and measure the clean-checkout reproduction. Retain failed or underpowered comparisons. |
| December 10 | Aim for 18:00 UTC for participant-authorized publication, leaving time to check anonymous access and correct missing artifacts before the official **22:59 UTC / 23:59 CET** cutoff. |
| December 11–18 | The published schedule gives December 11–17 for judging and December 18 for results. Leave the submitted GitHub and Hugging Face revisions fixed after cutoff. |

The participant decides when to publish. For hand-in, use the direct public fork of `whitecircle/halo` and the named branch in the one-page `competition/SUBMISSION.md`. Install the competition App on the private copy and public fork under the participant's selected repositories. The App copies pushed branches about every 30 minutes. Commit time provides no receipt. The final public commit on that branch at the cutoff is the one judged in the track. Read manifest section 7 with the participant before setting `final_review`. [Submission procedure](https://github.com/whitecircle/halo/blob/37fee13fca39a47b7ee4d3b357ec468f66b514ff/competition/submission.yaml) · [Official dates](https://whitecircle.com/halo/competition)

Publish training, data-generation and evaluation code, configs and license notices in the fork. Publish the model and full training and evaluation datasets on Hugging Face, with cards identifying the White Circle Halo Competition. Link the public writeup on a Hugging Face Space or Lovable and the required X post in `finetune.post`. Identify the team lead, versions, reused work in `builds_on`, measured limitations and actual coding agents. Include redacted, compressed trajectories for any award that judges agent use. Validate the manifest against the template keys and types, then check the public branch against the private submission. Each added file stays under 10 MB and all changed files across history stay under 100 MB. Cite the papers from the research library and check redistribution rights before including any third-party full text. [Competition instructions](https://github.com/whitecircle/halo/blob/37fee13fca39a47b7ee4d3b357ec468f66b514ff/AGENTS.md#before-the-final-submission)

Best-use awards require actual platform work. The accepted IDs are `modal`, `baseten`, `nebius`, `openrouter`, `firecrawl`, `lovable` and `white-circle`. Record what ran where, how much, why and its public evidence in `partner_tracks`, section 6 and the writeup's `Platforms used` section. For example, record measured GPU-hours if Modal hosts training. White Circle's partner award specifically requires optimizing an agent with White Circle scoring RL trajectories. AWS selects a cross-track award and has no partner ID in the manifest. For publication, license separable entrant code and recipes under Apache 2.0, Halo derivatives under Halo's license, and preserve third-party terms and the base-model license on the trained model. [Official award descriptions](https://whitecircle.com/halo/competition#tracks) · [Competition Terms, sections 4–6](https://whitecircle.com/halo/competition/terms.md)
