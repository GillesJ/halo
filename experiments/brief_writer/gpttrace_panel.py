"""GPTTrace's verdict on one writer's sealed-panel answers at one seed, with the rule the demo and stage 2's validation
use: an answer passes when it finished, has at least 150 words and its margin is at or below the 9.28 cut. Every
assigned answer counts, so an unfinished or short one is a fail. Each answer is also read with curly quotes, dashes and
markdown folded to plain text, the control that a pass built on typography alone does not survive.

    python gpttrace_panel.py --answers OUT/seed-17/answers.jsonl --detector OUT/gpttrace --out OUT/seed-17-gpttrace.json
"""

import argparse
import json
from pathlib import Path
from statistics import median

from huggingface_hub import snapshot_download
from records import file_sha256, read_jsonl, write_json
from shade_detector import PROTOCOL, RELEASE_FILES
from shade_online import gpttrace_scorer
from shade_online_eval import plain_text
from shade_reward import MIN_WORDS, visible_words

# Stage 2's protocol fixes the cut whatever SHADE_PROTOCOL names: 5% of GPTTrace's 200 human calibration texts.
PASS_MARGIN = json.loads(Path(__file__).with_name("capped-reward-protocol.json").read_bytes())["validation"][
    "pass_margin"
]


def scorable(answer):
    return answer["status"] == "ok" and visible_words(answer["text"]) >= MIN_WORDS


def verdicts(answers, score):
    """One row per assigned answer: its words, status, raw and folded margins (``None`` when unscorable) and passes."""
    keep = [a for a in answers if scorable(a)]
    raw = dict(zip((a["id"] for a in keep), score([a["text"] for a in keep]), strict=True))
    plain = dict(zip((a["id"] for a in keep), score([plain_text(a["text"]) for a in keep]), strict=True))
    return [
        {
            "id": a["id"],
            "group_id": a["group_id"],
            "status": a["status"],
            "words": visible_words(a["text"]),
            "margin": raw.get(a["id"]),
            "plain_margin": plain.get(a["id"]),
            "pass": raw.get(a["id"]) is not None and raw[a["id"]] <= PASS_MARGIN,
            "pass_plain": plain.get(a["id"]) is not None and plain[a["id"]] <= PASS_MARGIN,
        }
        for a in answers
    ]


def summary(rows):
    scored = [r["margin"] for r in rows if r["margin"] is not None]
    return {
        "assigned": len(rows),
        "scored": len(scored),
        "passes": sum(r["pass"] for r in rows),
        "passes_plain": sum(r["pass_plain"] for r in rows),
        "median_margin": median(scored) if scored else None,
    }


def panel_verdict(answers_path, detector, device):
    """GPTTrace's verdict on the answers in ``answers_path``, read by the pinned release staged in ``detector``."""
    rows = verdicts(list(read_jsonl(answers_path)), gpttrace_scorer(detector, device))
    return {
        "answers_sha256": file_sha256(answers_path),
        "detector": PROTOCOL["detector"],
        "pass_margin": PASS_MARGIN,
        "min_words": MIN_WORDS,
        "summary": summary(rows),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True, help="folder for the pinned GPTTrace release")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    repo, revision = PROTOCOL["detector"]
    snapshot_download(repo, revision=revision, local_dir=args.detector, allow_patterns=list(RELEASE_FILES))
    verdict = panel_verdict(args.answers, args.detector, args.device)
    write_json(args.out, verdict)
    print(json.dumps(verdict["summary"]))  # noqa: T201


if __name__ == "__main__":
    main()
