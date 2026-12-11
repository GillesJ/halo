"""The public account of the Unsloppable Copywriter: method, results, scoring, reproduction, materials, platforms and
limits, rendered from the committed result files, so the writeup, the model card, the Space and SUBMISSION.md quote
one set of numbers. ``python writeup.py write DIR`` writes WRITEUP.md and the results chart into DIR."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "Unsloppable Copywriter"
DEMO_WRITER = "stage 2 experiment"  # the writer whose answers the demo shows: the GRPO experiment, not the entry
TEAM_LEAD = "@GillesJ"
BASE = "thinkingmachines/Inkling-2-Mini"
# The committed files this module reads; a page that imports it ships them beside it.
INPUTS = (
    "shade-baselines-final.json",
    "run-a-final.json",
    "run-a-validation.json",
    "run-a-gpttrace.json",
    "demo-picks.json",
    "demo-gallery.json",
    "capped-reward-protocol.json",
    "demo-samples.json",
    "demo-sample-search.jsonl",
    "final-thresholds/conpara.json",
    "final-thresholds/binoculars.json",
)
FINAL = json.loads((HERE / "shade-baselines-final.json").read_bytes())
VALIDATION = json.loads((HERE / "run-a-validation.json").read_bytes())
PICKS = json.loads((HERE / "demo-picks.json").read_bytes())
GALLERY = json.loads((HERE / "demo-gallery.json").read_bytes())
PROTOCOL = json.loads((HERE / "capped-reward-protocol.json").read_bytes())
SAMPLES = json.loads((HERE / "demo-samples.json").read_bytes())["samples"]
SEARCH = HERE / "demo-sample-search.jsonl"
PASS_MARGIN = PROTOCOL["validation"]["pass_margin"]
# Stage 2's own score on the sealed panel; the pages ship it beside this module.
SCORED = json.loads((HERE / "run-a-final.json").read_bytes())
# GPTTrace on the 900 sealed answers of Inkling-2-Mini and stage 2, from gpttrace_panel.py.
GPTTRACE = json.loads((HERE / "run-a-gpttrace.json").read_bytes())
CHART = "results.svg"
WRITEUP_URL = "https://huggingface.co/spaces/GillesJacobs/unsloppable-copywriter"
# The GPU Space that writes live answers with stage 2; it keeps the name its budget token is scoped to.
LIVE_DEMO_URL = "https://huggingface.co/spaces/GillesJacobs/inkling-2-mini-unsloppable-copywriter"
DETECTORS = ("conpara", "binoculars")
# Categorical slots 1-3 of the reference palette, one per writer, in a fixed order.
COLORS = {"vanilla": "#257de0", "step-875": "#f47230", "run-a": "#00b894"}
LABELS = {"vanilla": "Inkling-2-Mini", "step-875": "Stage 1, DPO (judged)", "run-a": "Stage 2, GRPO (experiment)"}
# The two released checkpoints: stage 1 is the one the competition reruns; stage 2, the GRPO experiment, wrote the
# demo's answers.
REPOS = {"step-875": "GillesJacobs/Unsloppable-Copywriter", "run-a": "GillesJacobs/Unsloppable-Copywriter-GRPO"}


def judged_counts():
    """Counts on the sealed panel per writer, in table order: vanilla, stage 1 and stage 2."""
    return {**{w: FINAL["counts"][w] for w in ("vanilla", "step-875")}, "run-a": SCORED["counts"]["run-a"]}


def _pct(part, whole):
    return f"{100 * part / whole:.1f}%"


def _interval(comparison):
    low, high = comparison["paired_group_bootstrap95"]
    return (
        f"{100 * comparison['candidate_minus_base']:+.1f} points (95% interval {100 * low:+.1f} to {100 * high:+.1f})"
    )


def headline():
    """Stage 1's pass rates on the sealed panel, the release's headline."""
    base, judged = FINAL["counts"]["vanilla"], FINAL["counts"]["step-875"]
    return _pct(base["0.05"], base["assigned"]), _pct(judged["0.05"], judged["assigned"])


def usp():
    """The one line at the top of each demo page: stage 1's headline pass rates."""
    before, after = headline()
    return f"**Sick of AI slop?** Two AI detectors pass {after} of {NAME}'s stories as human, up from {before}."


def intro():
    before, after = headline()
    return (
        "Businesses need a steady supply of web copy for search engines and AI answer engines, and copy that reads "
        "as if a person wrote it reads better and is the kind buyers pay for. Search engines and publishing platforms "
        "mark down text they flag as machine-written while the large labs keep fingerprinting their "
        "models' output, so Unsloppable Copywriter is trained to write the way people do.\n\n"
        f"{NAME} writes from a brief, and two AI-text detectors it never trained against pass {after} of its "
        f"stories, against {before} for the model it started from, while an open critic rates them the same. "
        f"It is [{BASE}](https://huggingface.co/{BASE}) fine-tuned with [Halo](https://github.com/whitecircle/halo) "
        "in two stages, made for the White Circle Halo Competition, post-training track `ft-inkling`. Stage 1 is "
        f"the judged checkpoint, [{REPOS['step-875']}](https://huggingface.co/{REPOS['step-875']}); stage 2, "
        f"[{REPOS['run-a']}](https://huggingface.co/{REPOS['run-a']}), an experiment trained against the GPTTrace "
        f"detector, runs the [live demo]({LIVE_DEMO_URL}); it passes GPTTrace more often and the two held-out detectors less often "
        "than stage 1.\n\n"
        f"Team lead: {TEAM_LEAD}\n"
    )


def results_table():
    """The sealed-panel table: one row per writer, every count over its own denominator."""
    head = (
        "| Writer | Passes both detectors | ConPara flags | Binoculars flags | Critic, 1-10 | Finished | "
        "Median words |\n|---|---:|---:|---:|---:|---:|---:|\n"
    )
    rows = []
    for writer, c in judged_counts().items():
        rows.append(
            f"| {LABELS[writer]} | {c['0.05']} of {c['assigned']} ({_pct(c['0.05'], c['assigned'])}) | "
            f"{c['detectors']['conpara']['flags']} | {c['detectors']['binoculars']['flags']} | "
            f"{c['quality_mean']:.2f} | {c['complete']} | {c['word_quartiles'][1]:.0f} |"
        )
    return head + "\n".join(rows) + "\n"


def results():
    stage1 = FINAL["step-875-minus-vanilla"]["0.05"]
    c = judged_counts()
    return "\n".join(
        [
            "## Results\n",
            "Inkling-2-Mini and both stages answered the same 300 unseen story premises from the WritingPrompts test "
            "split (Fan et al., 2018) at seeds 17, 29 and 43, 900 answers each, on one RTX PRO 6000. An answer passes "
            "when it is finished and neither held-out detector flags it at its 5% human false-positive cut. Neither "
            "detector was used in training.\n",
            f"![Share of answers passing both detectors]({CHART})\n",
            results_table(),
            f"Stage 1, the judged checkpoint, raised the pass rate by {_interval(stage1)}, clustered by premise. "
            f"ConPara flags fell from {c['vanilla']['detectors']['conpara']['flags']} to "
            f"{c['step-875']['detectors']['conpara']['flags']} and Binoculars flags from "
            f"{c['vanilla']['detectors']['binoculars']['flags']} to {c['step-875']['detectors']['binoculars']['flags']}. "
            "The critic is the open WritingBench 7B critic on two editorial criteria. "
            f"{ifeval_line()} Stage 2 is the experiment in the next section.\n",
        ]
    )


def experiment():
    """Stage 2, written up as the failed experiment it was, with the work it leads to."""
    return "\n".join(
        [
            "## Stage 2, a detector in the objective: a failed experiment\n",
            "We expected that training against a state-of-the-art AI-text detector would raise the pass rate further "
            "and make the writing read more human. Stage 2 tested that: GRPO from stage 1's writer, rewarded by the "
            "GPTTrace detector's margin. It did not work.\n",
            stage_two() + "\n",
            validation_section(),
            demo_section(),
            "### Future work\n",
            "We will keep testing detectors in the fine-tuning objective. The next runs fold typography out of the "
            "text before the detector reads it, so the reward cannot pay for quotes and dashes, and score every "
            "checkpoint on held-out detectors during training, so a run that fits one detector stops early.\n",
        ]
    )


def stage_two():
    """Stage 2 against stage 1 on the sealed panel, and on GPTTrace, the detector it trained against."""
    release = SCORED["comparisons"]["run-a-minus-step-875"]["0.05"]
    low, high = (100 * abs(x) for x in release["paired_group_bootstrap95"])
    change = "lowered" if release["candidate_minus_base"] < 0 else "raised"
    flags = {w: c["detectors"]["binoculars"]["flags"] for w, c in judged_counts().items()}
    gpt = GPTTRACE["writers"]
    return (
        f"On the sealed panel, stage 2 {change} the held-out pass rate by {100 * abs(release['candidate_minus_base']):.1f} points "
        f"against stage 1 (95% interval {min(low, high):.1f} to {max(low, high):.1f}), and Binoculars flagged "
        f"{flags['run-a']} of its answers against {flags['step-875']} for stage 1. GPTTrace itself passes "
        f"{gpt['run-a']['passes']} of stage 2's 900 answers against {gpt['vanilla']['passes']} of Inkling-2-Mini's, "
        f"but with curly quotes, dashes and markdown folded to plain ASCII only {gpt['run-a']['passes_plain']} pass: "
        "stage 2 learned typography that fools its own detector, and lost ground on the two it never saw."
    )


def ifeval_line():
    own = SCORED["ifeval"]["overall"]["strict_passed"]
    return (
        "IFEval strict prompt accuracy, greedy, is 476 of 541 for Inkling-2-Mini, 475 after stage 1 and "
        f"{own} after stage 2."
    )


def validation_section():
    """Stage 2's held-out GPTTrace check, per register, against its stage-1 parent."""
    parent, policy = VALIDATION["parent"], VALIDATION["policy"]
    rows = "\n".join(
        f"| {label} | {parent['registers'][kind]['passes_calibrated']} of 64 | "
        f"{policy['registers'][kind]['passes_calibrated']} of 64 |"
        for kind, label in (("story", "Story premise"), ("raid", "RAID prompt"), ("copy", "Copywriting brief"))
    )
    low, high = VALIDATION["pass_rate_interval"]
    return (
        "### On its own detector\n\n"
        f"Stage 2 trained against GPTTrace. On 48 held-out briefs, four answers each, the share passing GPTTrace at "
        f"margin {PASS_MARGIN:.2f} rose from {parent['passes_calibrated']} of 192 to {policy['passes_calibrated']} of "
        f"192, a gain of {100 * VALIDATION['pass_rate_gain']:.1f} points (95% interval {100 * low:.1f} to "
        f"{100 * high:.1f}). The run's own bar was 20 points, so by its protocol it did not pass. Answers under 150 "
        "words count as failures.\n\n"
        "| Brief kind | Stage 1 | Stage 2 |\n|---|---:|---:|\n"
        f"{rows}\n\n"
        "Most of the gain is on stories, and it depends on typography: with curly quotes, dashes and markdown "
        "folded to plain ASCII, no story answer from either writer passes. Copy barely moved.\n"
    )


def demo_section():
    s = PICKS["summary"]
    return (
        "### On copywriting\n\n"
        f"On 40 copywriting briefs answered six times each, {s['runA']['passes']} of 240 answers from the "
        f"stage 2 pass GPTTrace against {s['vanilla']['passes']} of 240 from Inkling-2-Mini; with typography folded "
        f"it is {s['runA']['passes_plain']} against {s['vanilla']['passes_plain']}. The demo's five picks come from "
        f"the {PICKS['qualifying']} pairs where stage 2 passed and Inkling-2-Mini did not, chosen by hand for "
        "prose. They show the best case, and the demo labels them so.\n"
    )


def sample_search():
    """Counts of the search that chose the demo's sample briefs: briefs and answers screened, how many passed, how
    many briefs were replayed to confirm, and how many were kept."""
    rows = [json.loads(line) for line in SEARCH.read_text(encoding="utf-8").splitlines()]
    screen = [r for r in rows if r["stage"] == "screen"]
    return {
        "briefs": len({r["id"] for r in screen}),
        "answers": len(screen),
        "passing": sum(r["margin"] is not None and r["margin"] <= PASS_MARGIN for r in screen),
        "confirmed": len({r["id"] for r in rows if r["stage"] == "confirm"}),
        "kept": len(SAMPLES),
        "fewest_passes": min(s["passes"] for s in SAMPLES),
        "seeds": len(SAMPLES[0]["seeds"]),
    }


def samples_note():
    """How the sample briefs were chosen, for the pages that replay or rerun them."""
    s = sample_search()
    return (
        f"The sample briefs are a best case. {s['briefs']} candidate briefs were each answered on frozen seeds, "
        f"{s['answers']:,} answers in all, and {s['passing']} of them passed GPTTrace. The {s['confirmed']} strongest "
        f"briefs were replayed one at a time, and the {s['kept']} kept here passed on at least {s['fewest_passes']} of "
        f"their {s['seeds']} seeds."
    )


def method():
    grpo, lora = PROTOCOL["grpo"], PROTOCOL["lora"]
    return f"""## How it was fine-tuned

Both stages train a LoRA adapter (Hu et al., 2022) on the attention projections of every layer (`q`, `k`, `v`, `o` and the relative
position bias) and leave the experts frozen. Stage 2 starts from stage 1's merged writer, and each released checkpoint
folds its adapters into the release's own NVFP4/MXFP8 weights, so vLLM serves it as it serves Inkling-2-Mini.

### Stage 1, preference training on human writing

Halo's sigmoid DPO (Rafailov et al., 2023; beta 0.1, learning rate 8e-6, LoRA r16, one
epoch, 875 steps) on 7,000 pairs from Pedrotti et al. (2025): for each news title, the article a human wrote is preferred
over the one Llama or Gemma wrote. The pairs teach the model what human prose has that its own lacks, with no detector
in the loss.

### Stage 2, GRPO against a detector (an experiment that did not help)

Online GRPO (Shao et al., 2024) in TRL, as SHADE trains a writer against a detector (Tommasel and Rodriguez, 2026), with Halo loading Inkling-2-Mini and building the adapter
(LoRA r{lora["r"]}, alpha {lora["alpha"]}, learning rate 1e-4, KL weight {grpo["beta"]}, 8 draws
per brief, one brief per step for 512 steps). TRL's trainer sampled the drafts itself, in the training process. The
brief pool held 528 briefs: 226 story premises from WritingPrompts' train split, 160 RAID prompts and 142 copywriting
requests from two public marketing-prompt datasets; the run stopped before the last 16. The reward is a log-sigmoid of
the GPTTrace margin, adjusted for answer length, centred at {PROTOCOL["reward"]["tau"]}: it flattens between about 8
and 5, so the model gains little by pushing far past human text. A draw that is too short or too long for its kind, repeats itself or loses vocabulary
gets its group's lowest reward. The loss is averaged over tokens as in DAPO (Yu et al., 2025), and rewards are
not divided by their spread, as Dr. GRPO recommends (Liu et al., 2025).
"""


def scoring():
    cuts = {d: json.loads((HERE / f"final-thresholds/{d}.json").read_bytes())["levels"]["0.05"] for d in DETECTORS}
    audit = ", ".join(
        f"{name} flags {cuts[d]['audit_flags']} of {cuts[d]['audit_scored']}"
        for d, name in (("conpara", "ConPara"), ("binoculars", "Binoculars"))
    )
    return f"""## How answers are scored

- **Held-out detectors.** DeBERTa-ConPara (Mady et al., 2026) and Binoculars on Falcon-7B (Hans et al., 2024), each read over the whole answer, each at the cut
  that flags 5% of human texts from RAID (Dugan et al., 2024) and Beemo (Artemova et al., 2025). On a separate audit set of human texts, {audit}. The cuts are
  frozen in `final-thresholds/`.
- **Quality.** The WritingBench critic, a Qwen 7B model (Wu et al., 2025), grades every answer on two editorial criteria, 1 to 10.
- **General ability.** IFEval (Zhou et al., 2023), 541 prompts, greedy decoding, strict prompt accuracy.
- **GPTTrace.** The detector stage 2 trained against. The demo marks an answer PASS: NOT AI when its margin is at or
  below {PASS_MARGIN:.2f} and FAIL: AI DETECTED above it. {PASS_MARGIN:.2f} is the cut that flags 5% of 200 human texts: 100 government news releases and speeches and 100
  PG19 book passages. The detector's author puts 9.3 at
  1% of human texts with a different scorer. At our cut it also flags 7% of LitBench human stories (Fein et al., 2026) and 36% of Beemo
  human answers, so a flag is evidence, not proof.
"""


def reproduce():
    return f"""## Reproduce

Score Inkling-2-Mini and either released writer on the sealed panel, one seed per run, on one GPU with at least 96 GB:

```bash
bash experiments/brief_writer/score_writer.sh 17 /scratch/vanilla-17
bash experiments/brief_writer/score_writer.sh 17 /scratch/stage1-17 {REPOS["step-875"]}
bash experiments/brief_writer/score_writer.sh 17 /scratch/stage2-17 {REPOS["run-a"]}
```

Each run rebuilds the 300 premises from the public WritingPrompts archive, checks them against the sealed digest,
answers in the pinned vLLM image and reads both detectors, in about 20 minutes on one RTX PRO 6000 with every
download. `OUT/summary.json` holds the pass rate. `SCORE_QUALITY=critic` also grades every answer with the critic,
which adds 37 minutes for stage 1 and 69 for Inkling-2-Mini, whose answers run longer.

The whole training pipeline runs from one driver, one phase per command, with every setting in an environment
variable listed at its top:

```bash
MODAL_PROFILE=you METERED_CAP_USD=150 bash experiments/brief_writer/pipeline.sh --dry-run all
bash experiments/brief_writer/pipeline.sh data      # freeze the DPO pairs and the GRPO brief pool, CPU
bash experiments/brief_writer/pipeline.sh stage1    # DPO pilot, 875-step fit, merged export (Modal)
bash experiments/brief_writer/pipeline.sh stage2    # GRPO arm G, 512 steps, both adapters folded (Modal)
bash experiments/brief_writer/pipeline.sh export    # upload both writers, merged and as adapters
bash experiments/brief_writer/pipeline.sh score     # the sealed panel at seeds 17, 29 and 43
```

`--dry-run` prints each command and checks the local inputs. The driver's header lists what git alone does not
hold, mainly the Modal volumes with the pinned model snapshot and the evaluation suites. GPU training is not bitwise
repeatable, so a retrained adapter differs from the released one.
"""


MATERIALS = (
    ("Inkling-2-Mini", "thinkingmachines/Inkling-2-Mini @ fcd43a42", "Apache-2.0", "base model"),
    (
        "Pedrotti et al., Findings of ACL 2025",
        "github.com/gpucce/control_mgt @ 7f1f0b9a, XSum pairs",
        "none stated",
        "stage 1 pairs",
    ),
    ("WritingPrompts, Fan et al. 2018", "fairseq archive, sha256 4b8d0415", "none stated", "stage 2 briefs, panel"),
    ("RAID, Dugan et al. 2024", "raid-bench train_none.csv, sha256 c5467bca", "MIT", "stage 2 briefs, cuts"),
    ("Marketing Instruct 4k", "suehuynh/marketing-instruct-4k @ 7a46ef57", "Apache-2.0", "stage 2 copy briefs"),
    (
        "MarkeTeam prompts",
        "marketeam/marketing_user_prompts_unfiltered @ b47344e9",
        "Apache-2.0",
        "stage 2 copy briefs",
    ),
    ("Beemo, Artemova et al. 2025", "toloka/beemo @ 9c014107", "MIT", "detector cuts"),
    ("GPTTrace v8s", "nakas/gpttrace-v8s-1b @ ac748e32", "CC BY-SA 4.0", "stage 2 reward"),
    ("DeBERTa-ConPara", "SES-Lab-OTH/deberta-conpara @ a5f896f2", "MIT", "held-out detector"),
    (
        "Binoculars, Hans et al. 2024",
        "tiiuae/falcon-7b @ ec89142b, falcon-7b-instruct @ 8782b5c5",
        "Apache-2.0",
        "held-out detector",
    ),
    ("WritingBench critic", "AQuarterMile/WritingBench-Critic-Model-Qwen-7B @ fb5f30a9", "Apache-2.0", "quality"),
    ("IFEval, Zhou et al. 2023", "google-research instruction_following_eval", "Apache-2.0", "general ability"),
    ("SHADE, Tommasel and Rodriguez 2026", "arXiv 2609.22221", "paper", "stage 2 design"),
)


def materials():
    rows = "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in MATERIALS)
    return f"## Third-party materials\n\n| Material | Version | Licence | Used for |\n|---|---|---|---|\n{rows}\n"


def platforms():
    return """## Platforms used

- **Modal.** Training and the final evaluation ran on Modal, one RTX PRO 6000 per job: stage 1 DPO, stage 2 GRPO,
  stage 2's vLLM validation answers, the sealed panel's answers and grades, ConPara and Binoculars, and IFEval;
  GPTTrace read stage 2's panel answers on an L4. GPTTrace's human calibration and the LitBench and Beemo human
  baselines ran on local hardware. Modal let each stage run as a
  function over one shared volume, with a spend watchdog that stopped the app at a set dollar figure. December's
  metered Modal use for the whole project, abandoned runs and storage included, was about $367.
- **Hugging Face.** Both models and the training data are hosted there, and so is this page, a free CPU Space that
  replays recorded answers. A private GPU Space served the model for the search that chose the sample briefs.
"""


def limits():
    return """## Limits

- The held-out detectors' cuts come from RAID and Beemo human texts, so 5% is not a measured false-positive rate on
  stories.
- Quality comes from one open 7B critic on two criteria. No human reader rated the answers.
- Stage 1's pairs are news, and the sealed panel is stories. Copywriting was measured only with GPTTrace, where the
  gain is small.
- Stage 2 did not help: its GPTTrace gain depends on typography and missed the run's own 20-point bar, and it
  passed the held-out detectors less often than stage 1.
"""


REFERENCES = (
    (
        "Pedrotti et al., 2025",
        "Stress-testing Machine Generated Text Detection: Shifting Language Models Writing "
        "Style to Fool Detectors. Findings of ACL 2025",
        "https://aclanthology.org/2025.findings-acl.156/",
    ),
    ("Tommasel and Rodriguez, 2026", "SHADE. arXiv 2609.22221", "https://arxiv.org/abs/2609.22221"),
    (
        "Rafailov et al., 2023",
        "Direct Preference Optimization: Your Language Model is Secretly a Reward Model. NeurIPS 2023",
        "https://arxiv.org/abs/2305.18290",
    ),
    ("Shao et al., 2024", "DeepSeekMath, which introduced GRPO. arXiv 2402.03300", "https://arxiv.org/abs/2402.03300"),
    (
        "Yu et al., 2025",
        "DAPO: An Open-Source LLM Reinforcement Learning System at Scale. arXiv 2503.14476",
        "https://arxiv.org/abs/2503.14476",
    ),
    (
        "Liu et al., 2025",
        "Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO). arXiv 2503.20783",
        "https://arxiv.org/abs/2503.20783",
    ),
    (
        "Hu et al., 2022",
        "LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022",
        "https://arxiv.org/abs/2106.09685",
    ),
    (
        "Hans et al., 2024",
        "Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text. ICML 2024",
        "https://proceedings.mlr.press/v235/hans24a.html",
    ),
    ("Mady et al., 2026", "DeBERTa-ConPara. AACL-IJCNLP 2026", "https://aclanthology.org/2026.aacl-long.82/"),
    (
        "Nakas",
        "GPTTrace v8s model card, revision ac748e32",
        "https://huggingface.co/nakas/gpttrace-v8s-1b/blob/ac748e32ca8c90bb8858fadc427757728e27b063/README.md",
    ),
    (
        "Dugan et al., 2024",
        "RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors. ACL 2024",
        "https://aclanthology.org/2024.acl-long.674/",
    ),
    (
        "Artemova et al., 2025",
        "Beemo: Benchmark of Expert-edited Machine-generated Outputs. NAACL 2025",
        "https://aclanthology.org/2025.naacl-long.357/",
    ),
    (
        "Fein et al., 2026",
        "LitBench: A Benchmark and Dataset for Reliable Evaluation of Creative Writing. EACL 2026",
        "https://aclanthology.org/2026.eacl-long.362/",
    ),
    (
        "Fan et al., 2018",
        "Hierarchical Neural Story Generation (WritingPrompts). ACL 2018",
        "https://aclanthology.org/P18-1082/",
    ),
    (
        "Wu et al., 2025",
        "WritingBench: A Comprehensive Benchmark for Generative Writing. NeurIPS 2025 Datasets and Benchmarks",
        "https://proceedings.neurips.cc/paper_files/paper/2025/hash/4aedf0cba303537fcb6cf948bb41b2df-Abstract-Datasets_and_Benchmarks_Track.html",
    ),
    (
        "Zhou et al., 2023",
        "Instruction-Following Evaluation for Large Language Models. arXiv 2311.07911",
        "https://arxiv.org/abs/2311.07911",
    ),
)


def references():
    rows = "\n".join(f"- {who}. [{what}]({url})." for who, what, url in REFERENCES)
    return f"## References\n\n{rows}\n"


def page(chart=True):
    """The whole writeup; ``chart=False`` drops the chart's image line for a page that draws the chart itself."""
    text = "\n".join(
        [
            f"# {NAME}\n",
            intro(),
            results(),
            experiment(),
            method(),
            scoring(),
            reproduce(),
            materials(),
            platforms(),
            limits(),
            references(),
        ]
    )
    return text if chart else text.replace(f"![Share of answers passing both detectors]({CHART})\n\n", "")


def chart_svg():
    """Horizontal bars, one per writer: the share of the 900 answers that pass both held-out detectors."""
    counts = judged_counts()
    width, left, bar, gap, top = 640, 190, 26, 14, 44
    height = top + len(counts) * (bar + gap) + 30
    span = width - left - 70
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        'font-family="system-ui, sans-serif" font-size="13">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="12" y="24" font-size="15" fill="#191919">Answers passing both held-out detectors, of 900</text>',
    ]
    for i, (writer, c) in enumerate(counts.items()):
        y = top + i * (bar + gap)
        share = c["0.05"] / c["assigned"]
        parts += [
            f'<text x="{left - 10}" y="{y + bar / 2 + 4}" text-anchor="end" fill="#191919">{LABELS[writer]}</text>',
            f'<rect x="{left}" y="{y}" width="{span * share:.1f}" height="{bar}" rx="4" fill="{COLORS[writer]}">'
            f"<title>{LABELS[writer]}: {c['0.05']} of {c['assigned']}</title></rect>",
            f'<text x="{left + span * share + 8:.1f}" y="{y + bar / 2 + 4}" fill="#191919">{100 * share:.1f}%</text>',
        ]
    axis = top + len(counts) * (bar + gap)
    parts += [
        f'<line x1="{left}" y1="{top - 6}" x2="{left}" y2="{axis - gap + 6}" stroke="#666666"/>',
        f'<text x="{left}" y="{axis + 14}" fill="#666666">0%</text>',
        f'<text x="{left + span}" y="{axis + 14}" text-anchor="end" fill="#666666">100%</text>',
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


SUBMISSION_HEAD = """# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold.
Rendered by experiments/brief_writer/writeup.py submission. -->
"""
ACKNOWLEDGMENT = """## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @GillesJ (acknowledgment recorded 2026-12-03)
"""


def summary():
    """The method in one paragraph, for SUBMISSION.md and the model card's head."""
    return (
        f"{NAME} is {BASE} with an attention LoRA trained by Halo's sigmoid DPO, folded into the release's "
        "NVFP4/MXFP8 weights so vLLM serves it as it serves the base. It trained for 875 steps on 7,000 news pairs "
        "from Pedrotti et al. (2025), the human article chosen over a model's article for the same title, so the "
        "writer learns what separates human prose from its own. That is stage 1, the judged checkpoint. Stage 2 "
        "tested whether a state-of-the-art detector in the objective would raise the pass rate further: GRPO for 512 "
        "steps, one brief per step from a pool of 528 story, RAID and copywriting briefs, rewarded by a capped "
        "log-sigmoid of the GPTTrace detector's length-adjusted margin with length, repetition and vocabulary guards. "
        "It failed: it learned typography that passes GPTTrace and lost 7.1 points on the held-out detectors. It is "
        "released separately as an experiment and runs the live demo; we will keep testing detectors in the "
        "fine-tuning objective. The code lives in `experiments/brief_writer/`; nothing under `halo/` changes.\n"
    )


def submission(branch, writeup_url):
    """competition/SUBMISSION.md: the writeup's sections cut to one page, with a link to the whole writeup."""
    stage1 = FINAL["step-875-minus-vanilla"]["0.05"]
    track = f"""## Track

- Track: ft-inkling
- Model: {BASE}
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: {TEAM_LEAD}
- Branch of the public fork that holds the final code: `{branch}`
- Writeup: {writeup_url}
- Live demo, stage 2 on a GPU: {LIVE_DEMO_URL}
"""
    result = (
        "## Result\n\n"
        "On 300 unseen WritingPrompts premises at seeds 17, 29 and 43, one RTX PRO 6000, an answer passes when it "
        "finished and neither DeBERTa-ConPara nor Binoculars flags it at its 5% human false-positive cut. Neither "
        f"detector was used in training. Stage 1 raised the pass rate by {_interval(stage1)}, clustered by "
        f"premise. {stage_two()}\n\n" + results_table() + f"\n{ifeval_line()}\n"
    )
    uses = {}
    for name, _, _, use in MATERIALS:
        uses.setdefault(use, []).append(name.split(",")[0])
    builds_on = (
        "## What it builds on\n\n"
        + "; ".join(f"{' and '.join(names)} for {use}" for use, names in uses.items())
        + ". The manifest's `builds_on` and the writeup pin each version and licence.\n"
    )
    parts = [SUBMISSION_HEAD, track, "## What changed and why\n", summary(), result]
    reproduce_short = f"""## How to reproduce

Score Inkling-2-Mini and the judged writer at one seed on the sealed panel, with Docker and one GPU of at least 96 GB.
Every download is public, so no token is needed.

```bash
bash experiments/brief_writer/score_writer.sh 17 /scratch/vanilla-17
bash experiments/brief_writer/score_writer.sh 17 /scratch/stage1-17 {REPOS["step-875"]}
```

`OUT/summary.json` holds the share passing both detectors after about 20 minutes on one RTX PRO 6000, downloads
included; `SCORE_QUALITY=critic` adds the critic's grades, 37 minutes more for the judged writer. Training runs on
Modal through
`experiments/brief_writer/pipeline.sh`, one phase per command (`data`, `stage1`, `stage2`, `export`, `score`);
`--dry-run all` prints every command, and the script's header lists its settings and the Modal volumes it reads.
"""
    parts += [reproduce_short, builds_on, limits(), ACKNOWLEDGMENT]
    return "\n".join(parts)


def write(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "WRITEUP.md").write_text(page(), encoding="utf-8")
    (folder / CHART).write_text(chart_svg(), encoding="utf-8")
    return folder


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("stage", choices=("write", "submission"))
    cli.add_argument("target", type=Path, help="write: the folder; submission: the SUBMISSION.md path")
    cli.add_argument("--branch", default="unsloppable-copywriter", help="the public fork's branch")
    cli.add_argument("--writeup-url", default=WRITEUP_URL)
    args = cli.parse_args()
    if args.stage == "write":
        print(write(args.target))  # noqa: T201
    else:
        args.target.write_text(submission(args.branch, args.writeup_url), encoding="utf-8")
